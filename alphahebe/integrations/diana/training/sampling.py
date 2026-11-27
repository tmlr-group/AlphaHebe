"""One-shot Diana worker binding a real trainer-owned token client to its harness."""

import asyncio
import hashlib
import importlib
import json
import threading
from dataclasses import asdict
from pathlib import Path

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import AgentRegistry

from alphahebe.integrations.diana._internal.native_tokens import prompt_token_ids
from alphahebe.integrations.diana.runtime.worker import run_request
from alphahebe.optimization.lifecycle.contracts.sampling import TokenTurn


def sample_with_diana(
    client,
    tokenizer,
    plan,
    prompt_length,
    publication,
    request,
    harness=None,
    replay_rollout_routes=False,
    capture_rewardflow=False,
    training_task_ids=None,
):
    worker_options = (
        {"training_task_ids": training_task_ids} if training_task_ids is not None else {}
    )
    # Load benchmark/scorer plugins before registering the bound harness. The Ray
    # caller uses max_calls=1, so this registry cannot leak into a different round.
    for module in request["imports"]:
        importlib.import_module(module)

    if harness is not None:
        if harness.name in {"hebe_pi", "hebe_deepseek"}:
            _register_live_native(
                client,
                tokenizer,
                plan,
                prompt_length,
                publication,
                request,
                harness,
                replay_rollout_routes,
            )
            return run_request(request, **worker_options)
        if harness.name != "hebe_opencode":
            if not capture_rewardflow:
                raise ValueError("unsupported live-token training harness")
            plugin = AgentRegistry.get(harness.name)
            bind = getattr(plugin, "bind_live_rewardflow", None)
            if not callable(bind):
                raise ValueError("Diana plugin lacks the live RewardFlow capture contract")
            bound = bind(
                client=client,
                tokenizer=tokenizer,
                plan=plan,
                prompt_length=prompt_length,
                publication=publication,
                config=dict(harness.config),
            )
            if (
                not isinstance(bound, type)
                or not issubclass(bound, Agent)
                or bound.name != "hebe_training_client"
                or bound.version != "1"
            ):
                raise TypeError("live RewardFlow binding must return the bound Diana Agent class")
            AgentRegistry.register(bound.name, bound)
            return run_request(request, **worker_options)

        from alphahebe.integrations.diana.models.opencode_worker import record_worker
        from alphahebe.integrations.diana.training.rollout import register_live_opencode

        record_worker(Path(request["output_dir"]).parent)
        register_live_opencode(
            client,
            tokenizer,
            plan,
            prompt_length,
            publication,
            harness,
            Path(request["output_dir"]).parent,
        )
        return run_request(request, **worker_options)

    class BoundTokenHarness(Agent):
        name = "hebe_training_client"
        version = "1"

        def setup(self, config):
            if config != {"sampling_plan": asdict(plan)}:
                raise ValueError("Diana harness received an unexpected sampling plan")

        def solve(self, task, sandbox=None):
            if task.ground_truth is not None or task.attachments or sandbox is not None:
                raise PermissionError("training harness requires public, text-only tasks")
            index = task.metadata.get("sample_index")
            if (
                type(index) is not int
                or not 0 <= index < plan.group_size
                or task.task_id not in plan.task_ids
            ):
                raise ValueError("Diana dispatched an unauthorized task/sample identity")
            messages = [{"role": "user", "content": task.problem}]
            ids = prompt_token_ids(
                tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            )
            if not ids or len(ids) > prompt_length:
                raise ValueError("native prompt is empty or exceeds the configured limit")
            identity = json.dumps([plan.round_id, task.task_id, index, plan.seed]).encode()
            seed = int.from_bytes(hashlib.sha256(identity).digest()[:4], "big")
            native = asyncio.run(
                client.generate(
                    request_id=f"{plan.round_id}:{task.task_id}:{index}",
                    prompt_ids=ids,
                    sampling_params={
                        "temperature": plan.temperature,
                        "top_p": 1.0,
                        "top_k": -1,
                        "max_tokens": plan.max_new_tokens,
                        "seed": seed,
                        "logprobs": True,
                    },
                )
            )
            if (
                native.log_probs is None
                or native.stop_reason != "completed"
                or not native.token_ids
                or (
                    native.token_ids[-1] != tokenizer.eos_token_id
                    and len(native.token_ids) != plan.max_new_tokens
                )
            ):
                # Single-call tasks may terminate at their explicit token budget.
                # A shorter non-EOS output has no attested termination condition.
                raise ValueError("token server did not return a complete native likelihood trace")
            turn = TokenTurn(
                tuple(ids),
                tuple(native.token_ids),
                (1,) * len(native.token_ids),
                tuple(native.log_probs),
            )
            answer = tokenizer.decode(turn.response_token_ids, skip_special_tokens=True)
            rewardflow = {}
            if capture_rewardflow:
                from alphahebe.integrations.diana.training.rewardflow import identity_capture

                rewardflow["hebe_rewardflow"] = identity_capture(turn, answer)
            return AgentResponse(
                answer=answer,
                raw_output=answer,
                request_messages=messages,
                token_usage={"prompt_tokens": len(ids), "completion_tokens": len(native.token_ids)},
                metadata={
                    **rewardflow,
                    "hebe_training": {
                        "tokens_native": True,
                        "trajectory_complete": True,
                        "termination_reason": "eos"
                        if native.token_ids[-1] == tokenizer.eos_token_id
                        else "token_budget",
                        "round_id": plan.round_id,
                        "policy": asdict(plan.policy),
                        "sampling_plan": asdict(plan),
                        "turns": [asdict(turn)],
                        "policy_publication": publication,
                    },
                },
            )

    AgentRegistry.register(BoundTokenHarness.name, BoundTokenHarness)
    return run_request(request, **worker_options)


def _register_live_native(
    client,
    tokenizer,
    plan,
    prompt_length,
    publication,
    request,
    harness,
    replay_rollout_routes=False,
):
    """Bind the synchronized token client; Diana still owns the native episode."""
    from alphahebe.integrations.diana._internal.native_config import checkpoint_settings
    from alphahebe.integrations.diana._internal.native_training import (
        run_episode,
        validate_task,
    )
    from alphahebe.integrations.diana.training.rollout import LiveChatBackend

    settings = checkpoint_settings(harness.config)
    if settings["max_model_len"] < prompt_length + plan.max_new_tokens:
        raise ValueError("Native context limit is smaller than the training sequence bound")
    traces = Path(request["output_dir"]).parent / "native-calls"
    traces.mkdir(mode=0o700, exist_ok=False)
    backend = LiveChatBackend(
        client,
        tokenizer,
        plan,
        prompt_length,
        publication,
        traces,
        timeout=settings["timeout"],
        tool_call_parser=settings.get("tool_call_parser", "hermes"),
        vllm_version=settings.get("vllm_version", "0.12.0"),
        replay_rollout_routes=replay_rollout_routes,
    )
    lock = threading.Lock()

    class LiveNative(Agent):
        name = "hebe_training_client"
        version = "1"

        def setup(self, config):
            if config != {"sampling_plan": asdict(plan)}:
                raise ValueError("Diana live harness sampling configuration changed")

        def solve(self, task, sandbox=None):
            validate_task(task, plan, sandbox)
            with lock:
                backend.route_identity = {
                    "task_id": task.task_id,
                    "sample_index": task.metadata["sample_index"],
                }
                backend.route_turn_index = 0
                return run_episode(
                    task,
                    plan,
                    settings,
                    backend,
                    native_name={"hebe_pi": "pi", "hebe_deepseek": "deepseek_harness"}[
                        harness.name
                    ],
                    execution_id=request["execution_id"],
                    complete=backend.complete,
                    publication=publication,
                )

    AgentRegistry.register(LiveNative.name, LiveNative)

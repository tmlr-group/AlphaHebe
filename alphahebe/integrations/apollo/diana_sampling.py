"""One-shot Diana worker binding a real trainer-owned token client to its harness."""

import asyncio
import hashlib
import importlib
import json
from dataclasses import asdict

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import AgentRegistry

from alphahebe.integrations.diana.worker import run_request
from alphahebe.search.model.sampling import TokenTurn


def sample_with_diana(client, tokenizer, plan, prompt_length, publication, request, harness=None):
    # Load benchmark/scorer plugins before registering the bound harness. The Ray
    # caller uses max_calls=1, so this registry cannot leak into a different round.
    for module in request["imports"]:
        importlib.import_module(module)

    if harness is not None:
        from pathlib import Path

        from alphahebe.integrations.apollo.opencode_rollout import register_live_opencode
        from alphahebe.integrations.diana.opencode_worker import record_worker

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
        return run_request(request)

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
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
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
            return AgentResponse(
                answer=answer,
                raw_output=answer,
                request_messages=messages,
                token_usage={"prompt_tokens": len(ids), "completion_tokens": len(native.token_ids)},
                metadata={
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
                    }
                },
            )

    AgentRegistry.register(BoundTokenHarness.name, BoundTokenHarness)
    return run_request(request)

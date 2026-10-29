"""Diana/OpenCode transport over the trainer's synchronized native token client.

No agent loop or weight loader lives here. The explicitly selected vLLM parser
projects native model output into OpenAI tool calls for Diana's existing CLI.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
from pathlib import Path

from alphadiana.harness.base import Agent
from alphadiana.harness.registry import AgentRegistry

from alphahebe.integrations.diana._internal.native_config import vllm_api_modules
from alphahebe.integrations.diana.opencode_training import run_episode, validate_task
from alphahebe.search.model.sampling import TokenTurn


def capture_runtime_types(vllm_version, tool_call_parser):
    """Resolve the actual capture API before allocating any trainer/model workers."""
    protocol_module, parser_module = vllm_api_modules(vllm_version, tool_call_parser)
    actual_version = version("vllm")
    if actual_version != vllm_version:
        raise ValueError(
            f"live token capture requested vLLM {vllm_version}, found {actual_version}"
        )
    request_type = import_module(protocol_module).ChatCompletionRequest
    try:
        parser_type = import_module(parser_module).ToolParserManager.get_tool_parser(
            tool_call_parser
        )
    except KeyError as error:
        raise ValueError(f"unknown vLLM tool_call_parser: {tool_call_parser}") from error
    return request_type, parser_type


class LiveChatBackend:
    def __init__(
        self,
        client,
        tokenizer,
        plan,
        prompt_length,
        publication,
        trace_directory=None,
        timeout=300,
        *,
        tool_call_parser="hermes",
        vllm_version="0.12.0",
        replay_rollout_routes=False,
    ):
        self.request_type, self.parser_type = capture_runtime_types(vllm_version, tool_call_parser)
        self.tool_call_parser = tool_call_parser
        self.client, self.tokenizer, self.plan = client, tokenizer, plan
        self.prompt_length = prompt_length
        self.model_name = "hebe-" + plan.policy.weights_digest
        self.publication = publication
        self.trace_directory = trace_directory
        self.timeout = timeout
        self.replay_rollout_routes = replay_rollout_routes
        self.route_identity = None
        self.route_turn_index = 0

    def complete(self, request):
        if request["model"] != self.model_name or request.get("tool_choice", "auto") != "auto":
            raise ValueError("live rollout requires the bound model and automatic tool selection")
        messages = copy.deepcopy(request["messages"])
        # vLLM normalizes OpenAI argument strings before applying the HF template.
        for message in messages:
            for call in message.get("tool_calls") or []:
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        ids = _prompt_token_ids(
            self.tokenizer.apply_chat_template(
                messages,
                tools=request.get("tools"),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        if len(ids) > self.prompt_length:
            raise ValueError("native multi-turn prompt exceeds the configured bound")
        call_id = "chatcmpl-" + uuid.uuid4().hex
        try:
            native = asyncio.run(
                asyncio.wait_for(
                    self.client.generate(
                        request_id=f"{self.publication}:{call_id}",
                        prompt_ids=ids,
                        sampling_params={
                            "temperature": self.plan.temperature,
                            "top_p": 1.0,
                            "top_k": -1,
                            "max_tokens": self.plan.max_new_tokens,
                            "seed": request["seed"],
                            "logprobs": True,
                        },
                    ),
                    timeout=self.timeout,
                )
            )
        except asyncio.TimeoutError as error:
            raise TimeoutError("native model call exceeded the episode timeout") from error
        if native.stop_reason != "completed" or native.log_probs is None:
            raise ValueError("live token server returned incomplete likelihood evidence")
        turn = TokenTurn(ids, native.token_ids, [1] * len(native.token_ids), native.log_probs)
        if self.replay_rollout_routes:
            from alphahebe.integrations.apollo._internal.route_evidence import save_routes

            if self.trace_directory is None or self.route_identity is None:
                raise ValueError("route capture requires an explicit Diana episode identity")
            save_routes(
                self.trace_directory,
                call_id,
                native,
                turn,
                self.publication,
                {**self.route_identity, "turn_index": self.route_turn_index},
            )
            self.route_turn_index += 1
        if self.trace_directory is not None:
            # Preserve actual native output before parser/eligibility validation,
            # including failed calls; only this private worker directory receives it.
            with (self.trace_directory / f"{call_id}.json").open("x") as target:
                json.dump(
                    {
                        "publication": self.publication,
                        "request": request,
                        "turn": asdict(turn),
                        "stop_reason": native.stop_reason,
                    },
                    target,
                )
        # Pinned verl folds both vLLM 'stop' and 'length' into 'completed'. Require
        # the actual EOS token; a merely well-formed truncated answer is not complete.
        if (
            len(turn.response_token_ids) > self.plan.max_new_tokens
            or turn.response_token_ids[-1] != self.tokenizer.eos_token_id
        ):
            raise ValueError("live completion lacks a native EOS or exceeds the output budget")
        text = self.tokenizer.decode(turn.response_token_ids, skip_special_tokens=True)
        parsed = self.parser_type(self.tokenizer).extract_tool_calls(
            text,
            self.request_type(
                model=self.model_name, messages=request["messages"], tools=request.get("tools")
            ),
        )
        # The upstream parser deliberately falls back to text on malformed tool JSON;
        # that fallback must not become a trainable final answer here.
        if "<tool_call>" in text and not parsed.tools_called:
            raise ValueError("model emitted an unparseable tool action")
        # Qwen's parser can discard individual malformed XML functions. Such a
        # projection would train tokens for actions the harness never executed.
        if self.tool_call_parser == "qwen3_coder" and text.count("<function=") != len(
            parsed.tool_calls
        ):
            raise ValueError("model emitted an unparseable or partially parsed tool action")
        message = {"role": "assistant", "content": parsed.content}
        if parsed.tools_called:
            message["tool_calls"] = [call.model_dump() for call in parsed.tool_calls]
        return {
            "id": call_id,
            "created": int(time.time()),
            "model": self.model_name,
            "prompt_token_ids": list(turn.prompt_token_ids),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "token_ids": list(turn.response_token_ids),
                    "native_log_probs": list(turn.behavior_log_probs),
                    "finish_reason": "tool_calls" if parsed.tools_called else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": len(native.token_ids),
                "total_tokens": len(ids) + len(native.token_ids),
            },
        }


def _prompt_token_ids(value):
    """Unwrap exactly one native token sequence, without decoding/re-tokenizing."""
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(type(token) is not int or token < 0 for token in value)
    ):
        raise ValueError("chat template must return exactly one nonempty native token-ID sequence")
    return list(value)


def register_live_opencode(client, tokenizer, plan, prompt_length, publication, harness, directory):
    """Register only inside the one-shot Diana worker; it cannot outlive the round."""
    from alphahebe.integrations.diana.opencode_training import checkpoint_settings

    settings = checkpoint_settings(harness.config)
    if settings["max_model_len"] < prompt_length + plan.max_new_tokens:
        raise ValueError("harness context limit is smaller than the training sequence bound")
    traces = Path(directory) / "native-calls"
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
    )
    lock = threading.Lock()

    class LiveOpenCode(Agent):
        name = "hebe_training_client"
        version = "1"

        def setup(self, config):
            if config != {"sampling_plan": asdict(plan)}:
                raise ValueError("Diana live harness sampling configuration changed")
            # Diana may recreate agent instances; they share one live backend.
            self.lock = lock

        def solve(self, task, sandbox=None):
            validate_task(task, plan, sandbox)
            with self.lock:
                return run_episode(
                    task,
                    plan,
                    settings,
                    backend,
                    complete=backend.complete,
                    publication=publication,
                )

    AgentRegistry.register(LiveOpenCode.name, LiveOpenCode)

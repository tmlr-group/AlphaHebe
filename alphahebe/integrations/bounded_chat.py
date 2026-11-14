"""Explicit tokenizer-bounded, non-thinking chat sessions over native token APIs.

This optional integration owns conversation transport, not search or promotion.
The caller owns one stable state path and scope for all controller segments.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from alphacore.execution.owned_process import run_process_group
from alphacore.storage import FileLease

from alphahebe._internal.json_file import canonical, digest, write_json
from alphahebe.optimizer.contracts import OptimizerSessionInterrupted, OptimizerSessionResult


class ChatSessionError(RuntimeError):
    """An invalid request, response or saved runtime binding; no success implied."""


@dataclass(frozen=True)
class ChatOptimizerConfig:
    model: str
    base_url: str
    tokenizer_path: Path
    context_window: int
    runtime: str = "bounded-chat"
    api_key_env: str | None = None
    max_tokens: int = 1024
    min_output_tokens: int = 128
    max_requests: int = 48
    max_tool_calls: int = 64
    timeout_seconds: float = 600
    request_timeout_seconds: float = 120
    temperature: float = 0
    top_p: float = 1
    generation_seed: int = 0
    max_request_bytes: int = 8 * 1024 * 1024
    max_response_bytes: int = 8 * 1024 * 1024

    def __post_init__(self):
        if self.runtime != "bounded-chat":
            raise ValueError("runtime must be bounded-chat")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be nonempty text")
        if not isinstance(self.base_url, str):
            raise ValueError("base_url must be an explicit HTTP(S) endpoint")
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("base_url requires HTTP(S), without credentials, query or fragment")
        if not isinstance(self.tokenizer_path, str | Path) or not str(self.tokenizer_path):
            raise ValueError("tokenizer_path must name a local tokenizer snapshot")
        object.__setattr__(self, "tokenizer_path", Path(self.tokenizer_path).absolute())
        if self.api_key_env is not None and (
            not isinstance(self.api_key_env, str) or not self.api_key_env.isidentifier()
        ):
            raise ValueError("api_key_env must be an environment variable name or null")
        for name in (
            "context_window",
            "max_tokens",
            "min_output_tokens",
            "max_requests",
            "max_tool_calls",
            "max_request_bytes",
            "max_response_bytes",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not self.min_output_tokens <= self.max_tokens < self.context_window:
            raise ValueError("Require min_output_tokens <= max_tokens < context_window")
        for name in ("timeout_seconds", "request_timeout_seconds", "temperature", "top_p"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite numeric data")
        if self.timeout_seconds <= 0 or self.request_timeout_seconds <= 0:
            raise ValueError("Timeouts must be positive")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Require temperature >= 0 and 0 < top_p <= 1")
        if type(self.generation_seed) is not int:
            raise ValueError("generation_seed must be an integer")


class ChatOptimizerSession:
    """One durable scope with global budgets and a controller-owned effect journal.

    The private state file counts a request before network dispatch, even if its
    response is lost. Conversation checkpoints precede tool dispatch/result ACK.
    Restoring a pending tool requires the caller's independent effect reconciler.
    Ambient proxies, tokenizer downloads, compaction and automatic retries are off.
    The enclosing owned worker supplies the hard process/wall-time boundary.
    """

    def __init__(
        self, config: ChatOptimizerConfig, *, state_path: Path, scope: str, resume: bool = False
    ):
        if not isinstance(config, ChatOptimizerConfig):
            raise TypeError("config must be ChatOptimizerConfig")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must identify the same owned run across segments/restarts")
        if type(resume) is not bool:
            raise ValueError("resume must be boolean")
        self.config, self.path, self.scope = config, Path(state_path), scope
        self.resume, self._budget_seen = resume, False
        self._tokenizer = None
        self._tokenizer_files = None

    def preflight(self):
        """Resolve only local tokenizer resources; no server call or model loading."""
        resources = self.identity["tokenizer_files"]
        if self._tokenizer_files is not None and resources != self._tokenizer_files:
            raise ChatSessionError("Local tokenizer resources changed after loading")
        if self._tokenizer is None:
            try:
                import jinja2  # noqa: F401
                from jsonschema import Draft202012Validator  # noqa: F401
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ChatSessionError(
                    "Install alphahebe[bounded-chat] in this environment"
                ) from exc
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.tokenizer_path, local_files_only=True, trust_remote_code=False
            )
            if self.identity["tokenizer_files"] != resources:
                self._tokenizer = None
                raise ChatSessionError("Local tokenizer resources changed during loading")
            self._tokenizer_files = resources
        if self._tokenizer.eos_token_id is None:
            raise ChatSessionError("Tokenizer must identify the native end-of-turn token")
        return self.identity

    @property
    def identity(self):
        names = {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
        }
        root = self.config.tokenizer_path
        resources = {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*"))
            if p.is_file() and (p.name in names or p.suffix == ".jinja")
        }
        if not resources or "tokenizer_config.json" not in resources:
            raise ChatSessionError(
                "Local tokenizer_config.json and tokenizer resources are required"
            )
        config = asdict(self.config)
        config["tokenizer_path"] = str(config["tokenizer_path"])
        versions = {}
        for name in ("transformers", "tokenizers", "jsonschema", "jinja2"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        return {
            "backend": "bounded-chat.v1",
            "config": config,
            "scope": self.scope,
            "tokenizer_files": resources,
            "distributions": versions,
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "automatic_retries": 0,
            "thinking": False,
            "context_truncation": False,
        }

    def _credential(self):
        name = self.config.api_key_env
        if name is None:
            return ""
        value = os.environ.get(name, "")
        if not value:
            raise ChatSessionError(f"Missing credential environment: {name}")
        return value

    def _request(self, request, timeout, credential):
        body = canonical(request)
        if len(body) > self.config.max_request_bytes:
            raise ChatSessionError("Request exceeds max_request_bytes")
        deadline = time.monotonic() + timeout
        with tempfile.TemporaryFile() as inputs, tempfile.TemporaryFile() as outputs:
            inputs.write(
                canonical(
                    {
                        "url": self.config.base_url.rstrip("/") + "/chat/completions",
                        "request": request,
                        "credential": credential,
                        "timeout": timeout,
                        "max_bytes": self.config.max_response_bytes,
                    }
                )
            )
            inputs.seek(0)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise OptimizerSessionInterrupted("Chat deadline expired; request budget consumed")
            try:
                result = run_process_group(
                    [sys.executable, "-I", str(Path(__file__).with_name("_chat_request.py"))],
                    stdin=inputs,
                    stdout=outputs,
                    stderr=subprocess.DEVNULL,
                    timeout=remaining,
                    terminate_grace=0,
                )
            except subprocess.TimeoutExpired:
                raise OptimizerSessionInterrupted(
                    "Chat deadline expired; request budget consumed"
                ) from None
            if result.returncode:
                raise OptimizerSessionInterrupted(
                    "Chat request worker interrupted; request budget consumed"
                )
            outputs.seek(0)
            # JSON escaping may expand the already bounded response up to sixfold.
            record = json.loads(outputs.read(self.config.max_response_bytes * 6 + 4096))
        if record["status"] == "interrupted":
            raise OptimizerSessionInterrupted(record["message"])
        if record["status"] != "complete":
            raise ChatSessionError(record["message"])
        return record["result"]

    def run(self, prompt, *, system_prompt, skills, tools, on_event=None):
        return self.run_durable(
            prompt,
            system_prompt=system_prompt,
            skills=skills,
            tools=tools,
            checkpoint=None,
            on_checkpoint=lambda state: None,
            on_event=on_event,
        )

    def run_durable(
        self,
        prompt,
        *,
        system_prompt,
        skills,
        tools,
        checkpoint,
        on_checkpoint,
        on_event=None,
        deadline=None,
    ):
        if deadline is not None and (
            type(deadline) not in (int, float) or not math.isfinite(deadline)
        ):
            raise ValueError("deadline must be a finite monotonic timestamp")
        if (
            deadline is not None
            and deadline <= time.monotonic()
            and not (isinstance(checkpoint, dict) and "result" in checkpoint)
        ):
            raise TimeoutError("Chat invocation deadline expired before dispatch")
        self.preflight()
        from jsonschema import Draft202012Validator

        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or not isinstance(system_prompt, str)
            or not system_prompt.strip()
        ):
            raise ValueError("prompt and system_prompt must be nonempty text")
        if len({t.name for t in tools}) != len(tools) or any(
            not isinstance(t.name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t.name) is None
            for t in tools
        ):
            raise ValueError("Tools must have unique valid names")
        if len({s.name for s in skills}) != len(skills):
            raise ValueError("Skills must have unique names")
        for skill in skills:
            if hashlib.sha256(skill.instructions.encode()).hexdigest() != skill.sha256:
                raise ValueError("Skill digest mismatch")
        validators = {}
        for tool in tools:
            Draft202012Validator.check_schema(tool.parameters)
            validators[tool.name] = Draft202012Validator(tool.parameters)
        # Native typed tool APIs rebuild the envelope in this field order;
        # generic parameter dictionaries retain canonical wire ordering. Templates
        # can serialize both dictionaries, so semantic JSON equality is not enough.
        contracts = [
            dict(
                type="function",
                function=dict(
                    name=t.name,
                    description=t.description,
                    parameters=json.loads(canonical(t.parameters)),
                ),
            )
            for t in tools
        ]
        system = "\n".join(
            [
                system_prompt,
                *[
                    f'\n<alphahebe-skill name={json.dumps(s.name)} sha256="{s.sha256}">\n'
                    f"{s.instructions}\n</alphahebe-skill>"
                    for s in skills
                ],
            ]
        )
        identity = self.identity
        binding = digest(dict(identity=identity, prompt=prompt, system=system, tools=contracts))
        if checkpoint is not None and (
            not isinstance(checkpoint, dict)
            or checkpoint.get("schema") != "alphahebe.chat-conversation.v1"
            or checkpoint.get("binding") != binding
        ):
            raise ChatSessionError("Conversation identity changed")
        state = (
            copy.deepcopy(checkpoint)
            if checkpoint is not None
            else dict(
                schema="alphahebe.chat-conversation.v1",
                binding=binding,
                messages=[dict(role="system", content=system), dict(role="user", content=prompt)],
                receipts=[],
                usage=dict(input=0, output=0, totalTokens=0),
            )
        )
        credential = ""

        def safe(value):
            encoded = canonical(value)

            def contains_secret(item):
                if isinstance(item, str):
                    return credential in item
                if isinstance(item, dict):
                    return any(contains_secret(k) or contains_secret(v) for k, v in item.items())
                if isinstance(item, list | tuple):
                    return any(contains_secret(v) for v in item)
                return False

            if credential and contains_secret(value):
                raise ChatSessionError("Refusing to persist a credential echoed by the session")
            return json.loads(encoded)

        events = []

        def save():
            on_checkpoint(safe(state))

        def record(event):
            event = safe(event)
            events.append(event)
            if on_event:
                on_event(event)

        def finish(text, reason):
            return OptimizerSessionResult(
                text, {**state["usage"], "stop_reason": reason}, tuple(events), identity
            )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLease.acquire(self.path.with_suffix(self.path.suffix + ".lock")):
            budget_identity = digest(dict(identity=identity, system=system, tools=contracts))
            if self.path.exists():
                budget = json.loads(self.path.read_text())
                if (
                    not isinstance(budget, dict)
                    or budget.get("schema") != "alphahebe.chat-budget.v1"
                    or budget.get("identity") != budget_identity
                ):
                    raise ChatSessionError("Runtime budget identity changed")
            else:
                if checkpoint is not None or self.resume or self._budget_seen:
                    raise ChatSessionError("Missing runtime budget; refusing to reset saved work")
                budget = dict(
                    schema="alphahebe.chat-budget.v1",
                    identity=budget_identity,
                    requests=0,
                    tools=0,
                    deadline=time.time() + self.config.timeout_seconds,
                )
                write_json(self.path, budget)
            self._budget_seen = True
            for key, limit in [
                ("requests", self.config.max_requests),
                ("tools", self.config.max_tool_calls),
            ]:
                if type(budget.get(key)) is not int or not 0 <= budget[key] <= limit:
                    raise ChatSessionError("Invalid saved runtime budget")
            if type(budget.get("deadline")) not in (int, float) or not math.isfinite(
                budget["deadline"]
            ):
                raise ChatSessionError("Invalid saved runtime deadline")
            if deadline is not None:
                budget["deadline"] = min(
                    budget["deadline"], time.time() + max(0.0, deadline - time.monotonic())
                )
                write_json(self.path, budget)
            self._validate_checkpoint(state, system, prompt, validators)
            if budget["tools"] < len(state["receipts"]):
                raise ChatSessionError("Runtime budget precedes saved tool intent")
            if "result" in state:
                return finish(state["result"], state["stop_reason"])

            def remaining():
                wall = budget["deadline"] - time.time()
                return wall if deadline is None else min(wall, deadline - time.monotonic())

            credential = self._credential()
            handlers = {t.name: t.handler for t in tools}
            save()
            while True:
                if remaining() <= 0:
                    raise TimeoutError("Chat session scope exceeded its deadline")
                for receipt in state["receipts"]:
                    if receipt.get("acknowledged"):
                        continue
                    save()  # Tool intent is durable before controller dispatch.
                    if "result" not in receipt:
                        if remaining() <= 0:
                            raise TimeoutError("Chat session scope exceeded its deadline")
                        result = (
                            receipt["rejection"]
                            if "rejection" in receipt
                            else handlers[receipt["name"]](copy.deepcopy(receipt["arguments"]))
                        )
                        if not isinstance(result, dict):
                            raise ChatSessionError("Tool result must be a dictionary")
                        receipt["result"] = safe(result)
                        save()  # Result is durable before acknowledgement.
                    record(dict(type="tool_result", **receipt))
                    state["messages"].append(
                        dict(
                            role="tool",
                            tool_call_id=receipt["id"],
                            content=canonical(receipt["result"]).decode(),
                        )
                    )
                    receipt["acknowledged"] = True
                    save()
                if remaining() <= 0:
                    raise TimeoutError("Chat session scope exceeded its deadline")
                if budget["requests"] >= self.config.max_requests:
                    raise ChatSessionError("Generation request budget exhausted")
                messages = json.loads(canonical(state["messages"]))
                for message in messages:
                    for call in message.get("tool_calls") or []:
                        call["function"]["arguments"] = json.loads(call["function"]["arguments"])
                ids = self._tokenizer.apply_chat_template(
                    messages,
                    tools=contracts,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if isinstance(ids, Mapping):
                    ids = ids["input_ids"]
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                if not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids):
                    raise ChatSessionError("Tokenizer did not return integer token IDs")
                cap = min(self.config.max_tokens, self.config.context_window - len(ids))
                if cap < self.config.min_output_tokens:
                    if not state["receipts"]:
                        raise ChatSessionError(
                            "Initial full prompt exceeds configured context budget"
                        )
                    state.update(result="", stop_reason="context_budget")
                    record(
                        dict(
                            type="context_boundary",
                            prompt_tokens=len(ids),
                            remaining_output_tokens=cap,
                        )
                    )
                    save()
                    return finish("", "context_budget")
                request = dict(
                    model=self.config.model,
                    messages=state["messages"],
                    tools=contracts,
                    tool_choice="auto",
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    seed=self.config.generation_seed,
                    max_tokens=cap,
                    logprobs=True,
                    top_logprobs=0,
                    top_k=-1,
                    return_token_ids=True,
                    chat_template_kwargs=dict(enable_thinking=False),
                )
                request = safe(request)
                if len(canonical(request)) > self.config.max_request_bytes:
                    raise ChatSessionError("Request exceeds max_request_bytes")
                record(dict(type="model_request", index=budget["requests"], request=request))
                budget["requests"] += 1
                write_json(self.path, budget)  # Charge before possibly uncertain network dispatch.
                response = self._request(
                    request,
                    min(
                        self.config.request_timeout_seconds,
                        max(0.001, remaining()),
                    ),
                    credential,
                )
                if remaining() <= 0:
                    raise TimeoutError("Chat response exceeded its invocation deadline")
                record(dict(type="model_response", index=budget["requests"] - 1, response=response))
                message, calls, usage = self._validate_response(response, ids, cap, validators)
                for key, source in [
                    ("input", "prompt_tokens"),
                    ("output", "completion_tokens"),
                    ("totalTokens", "total_tokens"),
                ]:
                    state["usage"][key] += usage[source]
                if not calls:
                    state.update(result=message.get("content") or "", stop_reason="model_stop")
                    save()
                    return finish(state["result"], "model_stop")
                seen = {r["id"] for r in state["receipts"]}
                if len({r["id"] for r in calls}) != len(calls) or seen.intersection(
                    r["id"] for r in calls
                ):
                    raise ChatSessionError("Duplicate tool call identity")
                if budget["tools"] + len(calls) > self.config.max_tool_calls:
                    raise ChatSessionError("Tool budget exhausted before dispatch")
                budget["tools"] += len(calls)
                write_json(self.path, budget)
                state["messages"].append(
                    dict(
                        role="assistant",
                        content=message.get("content"),
                        tool_calls=message["tool_calls"],
                    )
                )
                state["receipts"].extend(calls)
                save()
                for call in calls:
                    record(dict(type="tool_call", **call))

    def _validate_response(self, response, ids, cap, validators):
        from jsonschema import ValidationError

        try:
            if response.get("model") != self.config.model or canonical(
                response.get("prompt_token_ids")
            ) != canonical(ids):
                raise ChatSessionError(
                    "Native model/prompt-token identity differs from the request"
                )
            choices = response["choices"]
            if len(choices) != 1:
                raise ChatSessionError("Expected exactly one generation choice")
            choice = choices[0]
            tokens = choice["token_ids"]
            probs = choice["logprobs"]["content"]
            if (
                not tokens
                or not isinstance(tokens, list)
                or any(type(token) is not int or token < 0 for token in tokens)
                or tokens[-1] != self._tokenizer.eos_token_id
                or len(tokens) > cap
                or len(probs) != len(tokens)
                or any(
                    type(p["logprob"]) not in (int, float) or not math.isfinite(p["logprob"])
                    for p in probs
                )
            ):
                raise ChatSessionError("Incomplete native end-of-turn/token-logprob evidence")
            usage = response["usage"]
            if any(
                type(usage.get(k)) is not int or usage[k] < 0
                for k in ["prompt_tokens", "completion_tokens", "total_tokens"]
            ):
                raise ChatSessionError("Invalid usage evidence")
            if (
                usage["prompt_tokens"] != len(ids)
                or usage["completion_tokens"] != len(tokens)
                or usage["total_tokens"] != len(ids) + len(tokens)
            ):
                raise ChatSessionError("Usage differs from native token evidence")
            message = choice["message"]
            if message.get("reasoning") or message.get("reasoning_content"):
                raise ChatSessionError("Thinking output is not admitted")
            calls = self._parse_tool_calls(message, validators)
            if choice["finish_reason"] != ("tool_calls" if calls else "stop"):
                raise ChatSessionError("Incomplete or mismatched generation finish reason")
            if message.get("content") is not None and not isinstance(message["content"], str):
                raise ChatSessionError("Assistant content must be text or null")
            return message, calls, usage
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, ValidationError):
            raise ChatSessionError(
                "Malformed model response or invalid raw tool arguments"
            ) from None

    @staticmethod
    def _parse_tool_calls(message, validators):
        """Reject a schema-invalid batch before any handler can run."""
        calls, failures = [], []
        for call in message.get("tool_calls") or []:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if (
                call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or not call["id"]
                or name not in validators
                or not isinstance(args, dict)
            ):
                raise ChatSessionError("Unauthorized or malformed tool call")
            error = next(validators[name].iter_errors(args), None)
            failures.append(
                None
                if error is None
                else (
                    "Tool arguments violate the declared schema at "
                    f"{canonical(list(error.absolute_path)).decode()} ({error.validator}). "
                    "No tools in this batch were dispatched; submit corrected tool arguments."
                )
            )
            calls.append(dict(id=call["id"], name=name, arguments=args))
        if any(failures):
            for call, failure in zip(calls, failures, strict=True):
                call["rejection"] = {
                    "status": "rejected",
                    "error": failure
                    or (
                        "Another call in this batch violates its schema; no tools in this "
                        "batch were dispatched. Submit a corrected batch."
                    ),
                }
        return calls

    @staticmethod
    def _validate_checkpoint(state, system, prompt, validators):
        """Validate receipt/message correspondence before any recovered dispatch."""
        from jsonschema import ValidationError

        try:
            messages, receipts = state["messages"], state["receipts"]
            if (
                not isinstance(messages, list)
                or not isinstance(receipts, list)
                or messages[:2]
                != [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            ):
                raise ValueError
            calls, acknowledgements = {}, {}
            for message in messages[2:]:
                if message["role"] == "assistant":
                    for call in ChatOptimizerSession._parse_tool_calls(message, validators):
                        if call["id"] in calls:
                            raise ValueError
                        calls[call["id"]] = call
                elif message["role"] == "tool":
                    call_id = message["tool_call_id"]
                    if call_id not in calls or call_id in acknowledgements:
                        raise ValueError
                    acknowledgements[call_id] = json.loads(message["content"])
                else:
                    raise ValueError
            if len({r["id"] for r in receipts}) != len(receipts) or set(calls) != {
                r["id"] for r in receipts
            }:
                raise ValueError
            for receipt in receipts:
                if "result" in receipt and not isinstance(receipt["result"], dict):
                    raise ValueError
                expected = calls[receipt["id"]]
                if expected["name"] != receipt["name"] or canonical(
                    expected["arguments"]
                ) != canonical(receipt["arguments"]):
                    raise ValueError
                if ("rejection" in receipt) != ("rejection" in expected):
                    raise ValueError
                if "rejection" in expected and (
                    canonical(receipt["rejection"]) != canonical(expected["rejection"])
                    or (
                        "result" in receipt
                        and canonical(receipt["result"]) != canonical(expected["rejection"])
                    )
                ):
                    raise ValueError
                acknowledged = receipt.get("acknowledged", False)
                if type(acknowledged) is not bool or acknowledged != (
                    receipt["id"] in acknowledgements
                ):
                    raise ValueError
                if acknowledged and canonical(receipt["result"]) != canonical(
                    acknowledgements[receipt["id"]]
                ):
                    raise ValueError
            if any(
                type(state["usage"].get(k)) is not int or state["usage"][k] < 0
                for k in ["input", "output", "totalTokens"]
            ):
                raise ValueError
            if "result" in state and (
                not isinstance(state["result"], str)
                or state.get("stop_reason") not in {"model_stop", "context_budget"}
                or any(not r.get("acknowledged", False) for r in receipts)
            ):
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError, ValidationError, ChatSessionError):
            raise ChatSessionError("Malformed saved chat conversation or tool receipt") from None

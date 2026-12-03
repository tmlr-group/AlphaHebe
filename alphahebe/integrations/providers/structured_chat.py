"""Bounded JSON source proposals over chat completions, without model tool calls."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from alphahebe._internal.json_file import digest, write_json
from alphahebe._internal.source_check import NATIVE_SYNTAX_CHECK
from alphahebe.integrations._internal._chat_request import request_json
from alphahebe.integrations.bindings.source_search import validate_prompt_text
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
    ProposalRequest,
)

_MAX_RESPONSE_BYTES = 64 * 1024 * 1024

_INSTRUCTIONS = """Propose one basic Meta-Harness source change using only the supplied
training observations, evaluated population and frontier. Inspect both successes
and failures when present; state when evidence is absent. Choose an evaluated
parent and test one falsifiable mechanism. Explain evidence, hypothesis and
expected correctness and token/tool cost effects, without claiming measurements.
Do not embed task names, answers or task-specific branches. Preserve model/runtime
bindings and change only the objective's allowed surface. Return a single JSON
object, without markdown: {"parent": "population key", "files": {"relative/path":
"complete file text"}, "rationale": "evidence, hypothesis, mechanism, expected effect"}.
Keep exactly the parent's file set unless frontier.edit_scope is full_harness.
For full_harness, return the complete inherited harness bundle; helper files may
be added or removed within its declared scope. There are no tools: do not claim checks.
For a .txt slot, return plain UTF-8 guidance, at most 65536 bytes, without NUL;
do not wrap it in executable code. The controller owns the runtime hook.
The controller checks submitted bytes and evaluates candidates independently.
"""


def parse_proposal(text: str, request: ProposalRequest) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Proposal repeats a JSON key")
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=unique)
    except json.JSONDecodeError as exc:
        raise ValueError("Proposal must be one JSON object without markdown") from exc
    if not isinstance(value, dict) or set(value) != {"parent", "files", "rationale"}:
        raise ValueError("Proposal requires exactly parent, files and rationale")
    parent = value["parent"]
    if not isinstance(parent, str) or parent not in request.population:
        raise ValueError("Proposal parent must be an evaluated population key")
    files = value["files"]
    full_harness = request.frontier.get("edit_scope") == "full_harness"
    if (
        not isinstance(files, dict)
        or not files
        or (not full_harness and set(files) != set(request.population[parent]))
    ):
        raise ValueError("Proposal must retain exactly the parent file set")
    for name, source in files.items():
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))
            or "\\" in name
            or "\x00" in name
            or not isinstance(source, str)
        ):
            raise ValueError("Proposal files must have safe relative paths and text contents")
    if not isinstance(value["rationale"], str) or not value["rationale"].strip():
        raise ValueError("Proposal rationale must be nonempty text")
    return value


def check_proposal_source(
    files: dict[str, str], session: Path, node: Path, deadline: float | None = None
) -> list[dict]:
    source = session / "source"
    source.mkdir()
    if len(files) == 1 and PurePosixPath(next(iter(files))).suffix == ".txt":
        name, content = next(iter(files.items()))
        if deadline is not None and deadline <= time.monotonic():
            raise TimeoutError("Proposer deadline expired before text checks")
        error = ""
        try:
            validate_prompt_text(content)
        except ValueError as exc:
            error = str(exc)
        checks = [
            {
                "file": name,
                "digest": digest(content),
                "returncode": 1 if error else 0,
                "stdout": "",
                "stderr": error,
                "scope": "prompt-text",
            }
        ]
        write_json(session / "checks.json", checks)
        if error:
            raise ProposalRejected("invalid_schema", {"session": str(session), "reason": error})
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return checks
    helper = session / "check.mjs"
    helper.write_text(NATIVE_SYNTAX_CHECK)
    for name, content in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    checks = []
    for name in files:
        if "harness.json" in files and PurePosixPath(name).suffix in {
            ".json",
            ".py",
            ".md",
            ".txt",
        }:
            import ast

            if name.endswith(".json"):
                json.loads(files[name])
            elif name.endswith(".py"):
                ast.parse(files[name], filename=name)
            elif "\0" in files[name]:
                raise ValueError("Harness guidance must be UTF-8 text without NUL")
            checks.append(
                {
                    "file": name,
                    "digest": digest(files[name]),
                    "returncode": 0,
                    "stdout": "",
                    "stderr": "",
                    "scope": "bundle-content",
                }
            )
            continue
        if PurePosixPath(name).suffix not in {".js", ".mjs", ".cjs", ".ts", ".mts", ".cts"}:
            raise ValueError("Structured source checks require JavaScript or TypeScript")
        # The fixed helper parses source without linking imports or evaluating it.
        command = [
            str(node),
            "--experimental-vm-modules",
            str(helper),
            str(source / name),
        ]
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            raise TimeoutError("Proposer deadline expired before source checks")
        result = subprocess.run(
            command, env={"LANG": "C.UTF-8"}, capture_output=True, text=True, timeout=remaining
        )
        check = {
            "file": name,
            "digest": digest(files[name]),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "scope": "syntax-only",
        }
        checks.append(check)
        write_json(session / "checks.json", checks)
        if result.returncode:
            if result.returncode != 1:
                raise RuntimeError("Source checker failed outside candidate syntax validation")
            raise ProposalRejected("syntax", {"session": str(session)})
    return checks


class StructuredChatCodeProposer:
    @staticmethod
    def validate_options(
        *,
        model,
        base_url,
        api_key_env="OPENAI_API_KEY",
        max_tokens=8192,
        request_timeout_s=300,
        timeout_seconds=300,
        enable_thinking=None,
        reasoning_effort=None,
    ):
        """Validate the complete transport binding without Node or model effects."""
        url = urlsplit(base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Proposer endpoint must be HTTP(S) without embedded credentials")
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Proposer timeout must be positive and finite")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Proposer model is required")
        if not isinstance(api_key_env, str) or not api_key_env.isidentifier():
            raise ValueError("Credential environment name is invalid")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("Proposer max_tokens must be positive")
        if (
            type(request_timeout_s) not in (int, float)
            or not math.isfinite(request_timeout_s)
            or request_timeout_s <= 0
        ):
            raise ValueError("Proposer request timeout must be positive and finite")
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("Proposer enable_thinking must be a boolean when supplied")
        if reasoning_effort is not None and (
            not isinstance(reasoning_effort, str) or not reasoning_effort.strip()
        ):
            raise ValueError("Proposer reasoning_effort must be a nonempty string")

    def __init__(
        self,
        *,
        workspace: str | Path,
        model: str,
        base_url: str,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 8192,
        request_timeout_s: float = 300,
        timeout_seconds: float = 300,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        client=None,
    ):
        self.validate_options(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            max_tokens=max_tokens,
            request_timeout_s=request_timeout_s,
            timeout_seconds=timeout_seconds,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        node = shutil.which("node")
        if not node:
            raise RuntimeError("Structured proposer source checks require node")
        self.node = Path(node).resolve()
        self.workspace = Path(workspace).resolve()
        self.timeout = timeout_seconds
        self.model, self.max_tokens = model, max_tokens
        self.request_timeout = request_timeout_s
        self.enable_thinking, self.reasoning_effort = enable_thinking, reasoning_effort
        self.base_url, self.api_key_env = base_url, api_key_env
        self._client = client
        self.identity = {
            "proposer": "structured_chat",
            "endpoint_digest": digest(base_url),
            "model": model,
            "api_key_env": api_key_env,
            "max_tokens": max_tokens,
            "request_timeout_s": request_timeout_s,
            "timeout_seconds": timeout_seconds,
            "enable_thinking": enable_thinking,
            "max_attempts": 2,
            "instructions_digest": digest(_INSTRUCTIONS),
            "syntax_check_digest": digest(NATIVE_SYNTAX_CHECK),
            "prompt_check": "utf8-single-text-64k-v1",
            "node_version": subprocess.check_output(
                [str(self.node), "--version"], text=True
            ).strip(),
            "isolation": "none-parse-only-v1",
        }
        if client is None:
            from openai.types.chat import ChatCompletion

            self._response_type = ChatCompletion
            self.identity.update(
                execution="owned-http-process-v1", max_response_bytes=_MAX_RESPONSE_BYTES
            )
        if reasoning_effort is not None:
            self.identity["reasoning_effort"] = reasoning_effort

    def _check(self, files: dict[str, str], session: Path, deadline: float) -> list[dict]:
        try:
            return check_proposal_source(files, session, self.node, deadline)
        except ProposalRejected as exc:
            if exc.kind != "syntax":
                raise
            raise ValueError("Candidate syntax check failed; see private checks.json") from exc

    def propose(self, request: ProposalRequest) -> CodeProposal:
        return self.propose_with_timeout(request, timeout_s=self.timeout)

    def propose_with_timeout(self, request: ProposalRequest, *, timeout_s) -> CodeProposal:
        from alphahebe._internal.deadline import Deadline

        deadline = Deadline(min(self.timeout, Deadline(timeout_s).kwargs()["timeout_s"])).expires
        session = self.workspace / f"iteration-{request.iteration:06d}"
        session.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_json(session / "request.json", asdict(request))
        messages = [
            {"role": "system", "content": _INSTRUCTIONS},
            {"role": "user", "content": json.dumps(asdict(request), ensure_ascii=False)},
        ]
        attempts = []
        try:
            for index in range(2):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Proposer deadline expired")
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "response_format": {"type": "json_object"},
                }
                if self.reasoning_effort is not None:
                    payload["reasoning_effort"] = self.reasoning_effort
                extra = (
                    {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
                    if self.enable_thinking is not None
                    else {}
                )
                if self._client is not None:
                    response = self._client.chat.completions.create(
                        **payload,
                        timeout=min(remaining, self.request_timeout),
                        **({"extra_body": extra} if extra else {}),
                    )
                else:
                    record = request_json(
                        url=self.base_url.rstrip("/") + "/chat/completions",
                        request={**payload, **extra},
                        credential=os.environ.get(self.api_key_env) or "EMPTY",
                        timeout=min(remaining, self.request_timeout),
                        max_bytes=_MAX_RESPONSE_BYTES,
                        ambient_proxy=True,
                    )
                    if record["status"] == "interrupted":
                        raise TimeoutError(record["message"])
                    if record["status"] != "complete":
                        raise ValueError(record["message"])
                    response = self._response_type.model_validate(record["result"])
                # Preserve truncation, refusal and reasoning evidence before
                # rejecting the response. Failed Qwen calls can spend their
                # entire budget thinking without producing any JSON content.
                attempts.append(response.model_dump(mode="json"))
                write_json(session / "attempts.json", attempts)
                if time.monotonic() > deadline:
                    raise TimeoutError("Structured-chat response exceeded the total deadline")
                if len(response.choices) != 1 or response.choices[0].finish_reason != "stop":
                    raise ValueError("Structured-chat proposer did not complete one response")
                if response.choices[0].message.tool_calls or response.choices[0].message.refusal:
                    raise ValueError("Structured-chat proposer returned tools or a refusal")
                content = response.choices[0].message.content
                if not isinstance(content, str):
                    raise ValueError("Structured-chat proposal has no JSON text")
                try:
                    value = parse_proposal(content, request)
                    break
                except ValueError as exc:
                    if index:
                        raise
                    messages.extend(
                        [
                            {"role": "assistant", "content": content},
                            {"role": "user", "content": str(exc) + ". Return corrected JSON only."},
                        ]
                    )
            checks = self._check(value["files"], session, deadline)
            write_json(session / "proposal.json", value)
            write_json(session / "status.json", {"status": "complete", "attempts": len(attempts)})
            return CodeProposal(
                **value,
                interaction={
                    "transport": "structured_chat",
                    "response_id": response.id,
                    "attempts": len(attempts),
                    "checks": checks,
                    "session": str(session),
                },
            )
        except Exception as exc:
            write_json(
                session / "status.json", {"status": "failed", "error_type": type(exc).__name__}
            )
            raise

    def close(self):
        if self._client is not None:
            self._client.close()

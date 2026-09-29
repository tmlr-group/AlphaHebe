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
from alphahebe.methods.meta_harness.contracts import CodeProposal, ProposalRequest

_INSTRUCTIONS = """Propose one basic Meta-Harness source change using only the supplied
training observations, evaluated population and frontier. Inspect both successes
and failures when present; state when evidence is absent. Choose an evaluated
parent and test one falsifiable mechanism. Explain evidence, hypothesis and
expected correctness and token/tool cost effects, without claiming measurements.
Do not embed task names, answers or task-specific branches. Preserve model/runtime
bindings and change only the objective's allowed surface. Return a single JSON
object, without markdown: {"parent": "population key", "files": {"relative/path":
"complete file text"}, "rationale": "evidence, hypothesis, mechanism, expected effect"}.
Keep exactly the parent's file set. There are no tools: do not claim to run checks.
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
    if not isinstance(files, dict) or not files or set(files) != set(request.population[parent]):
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


class StructuredChatCodeProposer:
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
        client=None,
    ):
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
        node, self.bwrap = shutil.which("node"), shutil.which("bwrap")
        if not node or not self.bwrap:
            raise RuntimeError("Structured proposer source checks require node and bwrap")
        self.node = Path(node).resolve()
        self.workspace = Path(workspace).resolve()
        self.timeout = timeout_seconds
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
        self.model, self.max_tokens = model, max_tokens
        self.request_timeout = request_timeout_s
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("Proposer enable_thinking must be a boolean when supplied")
        self.enable_thinking = enable_thinking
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
            "node_version": subprocess.check_output(
                [str(self.node), "--version"], text=True
            ).strip(),
            "isolation": "bubblewrap-networkless-syntax-v1",
        }

    def _check(self, files: dict[str, str], session: Path, deadline: float) -> list[dict]:
        source = session / "source"
        source.mkdir()
        helper = session / "check.mjs"
        helper.write_text(NATIVE_SYNTAX_CHECK)
        for name, content in files.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        checks = []
        for name in files:
            if PurePosixPath(name).suffix not in {".js", ".mjs", ".cjs", ".ts", ".mts", ".cts"}:
                raise ValueError("Structured source checks require JavaScript or TypeScript")
            command = [
                self.bwrap,
                "--die-with-parent",
                "--new-session",
                "--unshare-all",
                "--proc",
                "/proc",
                "--dev",
                "/dev",
                "--tmpfs",
                "/tmp",
                "--ro-bind",
                str(source),
                "/candidate",
                "--ro-bind",
                str(helper),
                "/check.mjs",
                "--ro-bind",
                str(self.node.parent.parent),
                "/runtime/node",
            ]
            for path in ("/usr", "/bin", "/lib", "/lib64"):
                if Path(path).exists():
                    command.extend(["--ro-bind", path, path])
            command.extend(
                [
                    "/runtime/node/bin/" + self.node.name,
                    "--experimental-vm-modules",
                    "/check.mjs",
                    "/candidate/" + name,
                ]
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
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
                raise ValueError("Candidate syntax check failed; see private checks.json")
        return checks

    def propose(self, request: ProposalRequest) -> CodeProposal:
        session = self.workspace / f"iteration-{request.iteration:06d}"
        session.mkdir(parents=True, exist_ok=False, mode=0o700)
        write_json(session / "request.json", asdict(request))
        messages = [
            {"role": "system", "content": _INSTRUCTIONS},
            {"role": "user", "content": json.dumps(asdict(request), ensure_ascii=False)},
        ]
        deadline = time.monotonic() + self.timeout
        attempts = []
        client = self._client
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.base_url,
                api_key=os.environ.get(self.api_key_env) or "EMPTY",
                max_retries=0,
                timeout=min(self.timeout, self.request_timeout),
            )
        try:
            for index in range(2):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Proposer deadline expired")
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                    timeout=min(remaining, self.request_timeout),
                    **(
                        {
                            "extra_body": {
                                "chat_template_kwargs": {"enable_thinking": self.enable_thinking}
                            }
                        }
                        if self.enable_thinking is not None
                        else {}
                    ),
                )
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
        finally:
            if self._client is None:
                client.close()

    def close(self):
        if self._client is not None:
            self._client.close()

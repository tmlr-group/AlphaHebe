"""Bounded JSON source proposals over chat completions, without model tool calls."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from alphahebe._internal.json_file import digest, write_json
from alphahebe._internal.source_check import NATIVE_SYNTAX_CHECK
from alphahebe.integrations.openai import OpenAIMessageLLM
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


class StructuredProposer:
    def __init__(
        self,
        *,
        workspace: str | Path,
        model: str,
        base_url: str,
        api_key_env: str,
        max_tokens: int = 4096,
        request_timeout_s: float = 300,
        timeout_seconds: float = 600,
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
            isinstance(timeout_seconds, bool)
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
        self._transport_settings = dict(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            max_tokens=max_tokens,
            request_timeout_s=request_timeout_s,
        )
        transport = OpenAIMessageLLM(**self._transport_settings)
        transport.close()
        self.identity = {
            "provider": "structured",
            "transport": transport.run_identity,
            "timeout_seconds": timeout_seconds,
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
        transport = OpenAIMessageLLM(**self._transport_settings)
        try:
            for index in range(2):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Proposer deadline expired")
                response = transport.propose_observed_with_timeout(messages, timeout_s=remaining)
                attempts.append(asdict(response))
                write_json(session / "attempts.json", attempts)
                try:
                    value = parse_proposal(response.text, request)
                    break
                except ValueError as exc:
                    if index:
                        raise
                    messages.extend(
                        [
                            {"role": "assistant", "content": response.text},
                            {"role": "user", "content": str(exc) + ". Return corrected JSON only."},
                        ]
                    )
            checks = self._check(value["files"], session, deadline)
            write_json(session / "proposal.json", value)
            write_json(session / "status.json", {"status": "complete", "attempts": len(attempts)})
            return CodeProposal(
                **value,
                interaction={
                    "provider": "structured",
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
            transport.close()

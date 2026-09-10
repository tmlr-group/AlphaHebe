"""Codex code proposals inside a minimal Linux mount/PID namespace.

Only the explicit request is staged; host projects, evaluation directories and
Codex history are absent. The outer controller validates the returned files.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from alphahebe._internal.json_file import digest, write_json
from alphahebe.methods.meta_harness.contracts import CodeProposal, ProposalRequest

_INSTRUCTIONS = """Run one iteration of basic Meta-Harness scaffold search.
Read /input/request.json: it contains the objective, all evaluated candidate
implementations, training observations (including successful and failed traces),
and the per-task and overall frontier. Diagnose failures and propose one general
improvement. You may choose any existing population member as parent. There is
no required subagent workflow or persistent proposer-memory treatment.
Do not run evaluations or access other experiments. Keep model/runtime bindings
unchanged. Return exactly one candidate by writing /workspace/proposal.json:
{"parent": "existing population key", "files": {"relative/path": "complete file text"},
 "rationale": "hypothesis and expected effect"}.
Include the exact same file set as the chosen parent. Edit only the allowed
surface described in the objective. Do not write credentials into source.
"""


class CodexProposer:
    def __init__(
        self,
        *,
        workspace: str | Path,
        model: str,
        base_url: str | None = None,
        api_key_env: str | None = None,
        auth_file: str | Path | None = None,
        proxy_env: str | None = None,
        timeout_seconds: float = 300,
        reasoning_effort: str = "medium",
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Proposer model is required")
        self.auth_file = Path(auth_file).expanduser().resolve() if auth_file else None
        if proxy_env and (not proxy_env.isidentifier() or not os.environ.get(proxy_env)):
            raise ValueError("Explicit proxy environment variable is unavailable")
        self.proxy_env = proxy_env
        if self.auth_file:
            if base_url is not None or api_key_env is not None:
                raise ValueError("Choose auth_file or explicit endpoint/key environment")
            auth = json.loads(self.auth_file.read_text())
            if auth.get("auth_mode") != "chatgpt" or not (auth.get("tokens") or {}).get(
                "access_token"
            ):
                raise ValueError("auth_file must contain an existing Codex ChatGPT login")
        else:
            if not isinstance(api_key_env, str) or not api_key_env.isidentifier() or not base_url:
                raise ValueError("Endpoint and credential environment name are required")
            parsed = urlsplit(base_url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
                raise ValueError("Proposer endpoint must be HTTP(S) without embedded credentials")
            if parsed.query or parsed.fragment:
                raise ValueError("Proposer endpoint must not contain query parameters or fragments")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("Proposer timeout must be positive and finite")
        if reasoning_effort not in {"minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported reasoning effort")
        codex, node, bwrap = (shutil.which(name) for name in ("codex", "node", "bwrap"))
        if not all((codex, node, bwrap)):
            raise RuntimeError("Codex proposer requires codex, node and bwrap")
        self.node_root = Path(node).resolve().parent.parent
        self.codex_relative = Path(codex).resolve().relative_to(self.node_root)
        self.bwrap = bwrap
        self.workspace = Path(workspace).resolve()
        self.model, self.base_url, self.api_key_env = model, base_url, api_key_env
        self.timeout, self.effort = timeout_seconds, reasoning_effort
        self.identity = {
            "provider": "codex-cli",
            "model": model,
            "endpoint_digest": digest(base_url),
            "credential_env": api_key_env,
            "auth_mode": "chatgpt-readonly-file" if self.auth_file else "api-key-env",
            "proxy_digest": digest(os.environ[proxy_env]) if proxy_env else None,
            "reasoning_effort": reasoning_effort,
            "timeout_seconds": timeout_seconds,
            "version": subprocess.check_output([codex, "--version"], text=True).strip(),
            "instructions_digest": digest(_INSTRUCTIONS),
            "isolation": "bubblewrap-v1",
            "subagents": False,
        }

    def command(self, inputs: Path, output: Path) -> list[str]:
        command = [
            self.bwrap,
            "--die-with-parent",
            "--new-session",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/home",
            "--dir",
            "/home/proposer",
            "--dir",
            "/home/proposer/.codex",
            "--ro-bind",
            str(inputs),
            "/input",
            "--bind",
            str(output),
            "/workspace",
            "--ro-bind",
            str(self.node_root),
            "/runtime/node",
        ]
        for path in (
            "/usr",
            "/bin",
            "/lib",
            "/lib64",
            "/etc/ssl",
            "/etc/resolv.conf",
            "/etc/hosts",
            "/etc/nsswitch.conf",
        ):
            if Path(path).exists():
                command += ["--ro-bind", path, path]
        if self.auth_file:
            command += ["--ro-bind", str(self.auth_file), "/home/proposer/.codex/auth.json"]
        command += [
            "--chdir",
            "/workspace",
            "--setenv",
            "HOME",
            "/home/proposer",
            "--setenv",
            "CODEX_HOME",
            "/home/proposer/.codex",
            "--setenv",
            "PATH",
            "/runtime/node/bin:/usr/bin:/bin",
            str(Path("/runtime/node") / self.codex_relative),
            "exec",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox",
            "workspace-write",
            "--json",
            "-m",
            self.model,
        ]
        settings = {
            "model_reasoning_effort": self.effort,
            "features.multi_agent": False,
            "features.multi_agent_v2": False,
        }
        if not self.auth_file:
            settings.update(
                {
                    "model_provider": "hebe",
                    "model_providers.hebe.name": "Hebe proposer endpoint",
                    "model_providers.hebe.base_url": self.base_url,
                    "model_providers.hebe.wire_api": "responses",
                    "model_providers.hebe.env_key": self.api_key_env,
                    "model_reasoning_effort": self.effort,
                    "model_providers.hebe.request_max_retries": 0,
                    "model_providers.hebe.stream_max_retries": 0,
                }
            )
        for key, value in settings.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        return [*command, "-"]

    def propose(self, request: ProposalRequest) -> CodeProposal:
        session = self.workspace / f"iteration-{request.iteration:06d}"
        session.mkdir(parents=True, exist_ok=False, mode=0o700)
        inputs, output = session / "input", session / "output"
        inputs.mkdir()
        output.mkdir()
        write_json(inputs / "request.json", asdict(request))
        (inputs / "instructions.txt").write_text(_INSTRUCTIONS)
        environment = {"LANG": "C.UTF-8"}
        if self.proxy_env:
            environment.update(
                HTTP_PROXY=os.environ[self.proxy_env],
                HTTPS_PROXY=os.environ[self.proxy_env],
                NO_PROXY="localhost,127.0.0.1",
            )
        if self.api_key_env:
            credential = os.environ.get(self.api_key_env)
            if not credential:
                raise ValueError("Proposer credential environment variable is unavailable")
            environment[self.api_key_env] = credential
        started = time.monotonic()
        command = self.command(inputs, output)
        with (
            (session / "events.jsonl").open("xb") as events,
            (session / "stderr.txt").open("xb") as errors,
        ):
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=events,
                stderr=errors,
                env=environment,
                start_new_session=True,
            )
            status = "failed"
            try:
                process.communicate(_INSTRUCTIONS.encode(), timeout=self.timeout)
                if process.returncode:
                    raise RuntimeError("Codex proposer failed; inspect its private session log")
                status = "complete"
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                write_json(
                    session / "status.json",
                    {
                        "status": status,
                        "returncode": process.returncode,
                        "wall_seconds": time.monotonic() - started,
                    },
                )
        proposal_path = output / "proposal.json"
        if (
            proposal_path.is_symlink()
            or not proposal_path.is_file()
            or proposal_path.stat().st_size > 2_000_000
        ):
            raise ValueError("Codex must write a bounded regular proposal.json")
        proposal = json.loads(proposal_path.read_text())
        if set(proposal) != {"parent", "files", "rationale"}:
            raise ValueError("Codex proposal has unexpected fields")
        usage = None
        for line in (session / "events.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                usage = event.get("usage")
        return CodeProposal(
            **proposal,
            interaction={
                "session": str(session),
                "identity": self.identity,
                "wall_seconds": time.monotonic() - started,
                "usage": usage,
                "cost_usd": None,
            },
        )

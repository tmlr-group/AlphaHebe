"""Codex code proposals inside a minimal Linux mount/PID namespace.

Only the explicit request is staged; host projects, evaluation directories and
Codex history are absent. The outer controller validates the returned files.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from alphahebe._internal.json_file import digest, write_json
from alphahebe._internal.source_check import NATIVE_SYNTAX_CHECK
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal, ProposalRequest

_INSTRUCTIONS = """Run one iteration of basic Meta-Harness scaffold search.
Read /input/request.json: it contains the objective, all evaluated candidate
implementations, training observations (including successful and failed traces),
and the per-task and overall frontier. Work autonomously until
/workspace/proposal.json exists: never end a response with a statement of
future intent — when you plan the next action, emit its tool call in that
same response. Follow this search procedure:

1. Examine both successful and failed training trajectories when available.
   Compare the candidates' behavior, identify the failure mechanism, and preserve
   what worked. Use the recorded evidence rather than scores alone. If one kind
   of trajectory is absent, say so; do not invent evidence.
2. Choose any evaluated population member as parent. State a falsifiable hypothesis
   grounded in those trajectories. Predict its effect on correctness and token/
   tool-turn cost; label these as expectations, not measured improvements.
   Test exactly one mechanism per candidate: make the
   smallest coherent change that tests that hypothesis, without bundling
   unrelated improvements. Generalize to unseen tasks: do not embed task/dataset
   names, answers, task-specific branches or hints in code, prompts or comments.
3. Validate the implementation locally before submitting it. The command
runner executes argv directly — there is no shell, so heredocs, pipes into
files and redirection operators do not work. To create or overwrite a file,
run a python3 -c command that calls open(path, "w").write(...) with the full
text. Write the exact proposed files under /workspace/checks/ and inspect
the diff against the parent.
   For each Pi JavaScript/TypeScript file run:
     node --experimental-vm-modules /input/check_pi_syntax.mjs /workspace/checks/<relative/path>
   For a .txt prompt slot, validate UTF-8 text, at most 65536 bytes and no NUL;
   do not run the JavaScript parser or implement a hook for that slot.
   For executable source, write a focused local behavior check to /workspace/checks/check.mjs,
   using a minimal mocked Pi event/API object where needed. Run it with:
     node --experimental-strip-types /workspace/checks/check.mjs
   Use a script file instead of inline eval so ESM imports and shell quoting work.
   Check registration and callback
   behavior without making solver/model calls. These local checks are distinct
   from the outer controller's candidate validation and benchmark evaluation.
   Fix problems found in the same mechanism. Do not install dependencies or
   replace the runtime. If a needed check cannot run in this namespace, record
   the exact limitation; do not claim that it passed. The helper supports erasable
   TypeScript; report unsupported syntax as a check limitation. Syntax checks
   alone do not prove real Pi extension loading or behavior.
   For full harness bundles, also parse JSON manifests and Python helpers with
   the standard library; Markdown guidance is text, not JavaScript.
4. Write /workspace/proposal.json only after the checks. Return exactly one
   candidate with this JSON shape:
   {"parent": "existing population key", "files": {"relative/path": "complete file text"},
    "rationale": "evidence; hypothesis; mechanism; expected effect; local checks"}.
   Describe validation commands, results and any limitations in the rationale.
   Keep the candidate self-contained; do not import another candidate.
   When request.frontier.edit_scope is full_harness, return the complete harness
   bundle: its prompt, extension, context/tool/feedback policy, helper files and
   candidate-local Pi implementation overrides are editable. Preserve the
   harness.json schema and all externally fixed model, budget and judge bindings.
   Bundle files may be added or removed; do not edit the shared Pi installation.
   Otherwise include the exact same candidate file set as the chosen parent.
   Keep local check scripts out of files. Ensure submitted bytes match checked files.

Do not run benchmark evaluations, access held-out data or other experiments, or
invoke Diana/scorers. Keep model/runtime bindings unchanged. Edit only the allowed
surface described in the objective. Do not write credentials into source.
There is no required subagent workflow or persistent proposer-memory treatment.
"""


_LOOPBACK_DIRECT = "localhost,127.0.0.1,::1"
_CONTINUE = """Continue the same proposal in /workspace. Read /input/instructions.txt
and /input/request.json. Inspect any files already written under /workspace/checks,
finish the required local checks, and write /workspace/proposal.json now. Do not
stop after describing a future action: execute it. Do not run benchmark evaluations.
"""


def _supports_isolation_flags(version: str) -> bool:
    """Numeric (major, minor) gate for --ignore-user-config/--ignore-rules.

    Substring checks would misjudge hypothetical future versions like 10.44;
    unparseable versions keep the flags so isolation fails loudly, not
    silently.
    """
    match = re.search(r"(\d+)\.(\d+)", version or "")
    if not match:
        return True
    return (int(match.group(1)), int(match.group(2))) >= (0, 45)


def _force_loopback_direct(environment: dict[str, str]) -> None:
    """Loopback traffic must bypass any inherited proxy, in both spellings."""
    for name in ("NO_PROXY", "no_proxy"):
        current = environment.get(name, "")
        parts = [part for part in current.split(",") if part]
        for entry in _LOOPBACK_DIRECT.split(","):
            if entry not in parts:
                parts.append(entry)
        environment[name] = ",".join(parts)


class CodexProposer:
    context_window = compact_at = max_model_calls = output_tokens = None

    @staticmethod
    def validate_options(
        *,
        model,
        base_url=None,
        api_key_env=None,
        auth_file=None,
        proxy_env=None,
        timeout_seconds=300,
        reasoning_effort="medium",
        max_attempts=3,
        attempt_timeout_seconds=None,
        context_window=None,
        compact_at=None,
        max_model_calls=None,
        output_tokens=None,
    ):
        """Validate configuration before inspecting credentials or starting executables."""
        limits = (max_model_calls, output_tokens)
        if any(value is not None for value in limits):
            if any(type(value) is not int or value <= 0 for value in limits):
                raise ValueError("Codex budgets require positive call and output limits together")
            if auth_file is not None:
                raise ValueError("Bounded Codex requires an explicit Responses endpoint")
        for name, value in (("context_window", context_window), ("compact_at", compact_at)):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"Codex {name} must be a positive integer when set")
        if context_window is not None and compact_at is not None:
            if compact_at >= context_window or (
                output_tokens is not None and output_tokens > context_window - compact_at
            ):
                raise ValueError("Codex compaction must leave room for the output allowance")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Proposer model is required")
        if proxy_env is not None and (
            not isinstance(proxy_env, str) or not proxy_env.isidentifier()
        ):
            raise ValueError("Explicit proxy environment variable must be an identifier")
        if auth_file is not None:
            if not isinstance(auth_file, (str, Path)) or not str(auth_file).strip():
                raise ValueError("auth_file must name a credential file")
            if base_url is not None or api_key_env is not None:
                raise ValueError("Choose auth_file or explicit endpoint/key environment")
        else:
            if not isinstance(api_key_env, str) or not api_key_env.isidentifier() or not base_url:
                raise ValueError("Endpoint and credential environment name are required")
            parsed = urlsplit(base_url)
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                raise ValueError("Proposer endpoint must be HTTP(S) without embedded credentials")
            if parsed.query or parsed.fragment:
                raise ValueError("Proposer endpoint must not contain query parameters or fragments")
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Proposer timeout must be positive and finite")
        if not isinstance(reasoning_effort, str) or reasoning_effort not in {
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        }:
            raise ValueError("Unsupported reasoning effort")
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError("Proposer max_attempts must be a positive integer")
        if attempt_timeout_seconds is not None and (
            isinstance(attempt_timeout_seconds, bool)
            or not isinstance(attempt_timeout_seconds, int | float)
            or not math.isfinite(attempt_timeout_seconds)
            or attempt_timeout_seconds <= 0
        ):
            raise ValueError("Proposer attempt_timeout_seconds must be positive and finite")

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
        max_attempts: int = 3,
        attempt_timeout_seconds: float | None = None,
        context_window: int | None = None,
        compact_at: int | None = None,
        max_model_calls: int | None = None,
        output_tokens: int | None = None,
    ):
        self.validate_options(
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            auth_file=auth_file,
            proxy_env=proxy_env,
            timeout_seconds=timeout_seconds,
            reasoning_effort=reasoning_effort,
            max_attempts=max_attempts,
            attempt_timeout_seconds=attempt_timeout_seconds,
            context_window=context_window,
            compact_at=compact_at,
            max_model_calls=max_model_calls,
            output_tokens=output_tokens,
        )
        self.auth_file = Path(auth_file).expanduser().resolve() if auth_file else None
        if proxy_env and not os.environ.get(proxy_env):
            raise ValueError("Explicit proxy environment variable is unavailable")
        self.proxy_env = proxy_env
        if self.auth_file:
            auth = json.loads(self.auth_file.read_text())
            if auth.get("auth_mode") != "chatgpt" or not (auth.get("tokens") or {}).get(
                "access_token"
            ):
                raise ValueError("auth_file must contain an existing Codex ChatGPT login")
        codex, node, bwrap = (shutil.which(name) for name in ("codex", "node", "bwrap"))
        if not all((codex, node, bwrap)):
            raise RuntimeError("Codex proposer requires codex, node and bwrap")
        self.node_root = Path(node).resolve().parent.parent
        codex_path = Path(codex).resolve()
        try:
            codex_relative = codex_path.relative_to(self.node_root)
        except ValueError:
            # The standalone release keeps the code-mode host beside Codex.
            # Expose its read-only bin directory, not Codex home or history.
            self.codex_source = codex_path.parent
            self.codex_target = Path("/runtime/codex-bin/codex")
        else:
            self.codex_source = None
            self.codex_target = Path("/runtime/node") / codex_relative
        self.bwrap = bwrap
        self.workspace = Path(workspace).resolve()
        self.model, self.base_url, self.api_key_env = model, base_url, api_key_env
        self.timeout, self.effort, self.max_attempts = (
            timeout_seconds,
            reasoning_effort,
            max_attempts,
        )
        self.attempt_timeout = attempt_timeout_seconds
        self.context_window, self.compact_at = context_window, compact_at
        self.max_model_calls, self.output_tokens = max_model_calls, output_tokens
        self.identity = {
            "provider": "codex-cli",
            "model": model,
            "endpoint_digest": digest(base_url),
            "credential_env": api_key_env,
            "auth_mode": "chatgpt-readonly-file" if self.auth_file else "api-key-env",
            "proxy_digest": digest(os.environ[proxy_env]) if proxy_env else None,
            "reasoning_effort": reasoning_effort,
            "timeout_seconds": timeout_seconds,
            "max_attempts": max_attempts,
            "attempt_timeout_seconds": attempt_timeout_seconds,
            "version": subprocess.check_output([codex, "--version"], text=True).strip(),
            "instructions_digest": digest(_INSTRUCTIONS),
            "continuation_instructions_digest": digest(_CONTINUE),
            "syntax_check_digest": digest(NATIVE_SYNTAX_CHECK),
            "isolation": "bubblewrap-v1",
            "subagents": False,
        }
        if any(
            value is not None
            for value in (context_window, compact_at, max_model_calls, output_tokens)
        ):
            self.identity["budget"] = {
                "context_window": context_window,
                "compact_at": compact_at,
                "max_model_calls": max_model_calls,
                "output_tokens": output_tokens,
            }

    def command(self, inputs: Path, output: Path, *, base_url=None) -> list[str]:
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
        if self.codex_source is not None:
            command += ["--ro-bind", str(self.codex_source), str(self.codex_target.parent)]
        # Native child tool sandboxes need the same admitted Bubblewrap even
        # when the host installs it outside /usr (for example on WSL).
        command += ["--ro-bind", str(Path(self.bwrap).resolve()), "/runtime/tools/bwrap"]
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
            "/runtime/tools:/runtime/node/bin:/usr/bin:/bin",
            str(self.codex_target),
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write",
            "--json",
            "-m",
            self.model,
        ]
        if _supports_isolation_flags(self.identity["version"]):
            command += ["--ignore-user-config", "--ignore-rules"]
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
                    "model_providers.hebe.base_url": base_url or self.base_url,
                    "model_providers.hebe.wire_api": "responses",
                    "model_providers.hebe.env_key": self.api_key_env,
                    "model_reasoning_effort": self.effort,
                    "model_providers.hebe.request_max_retries": 0,
                    "model_providers.hebe.stream_max_retries": 0,
                }
            )
        if self.context_window is not None:
            settings["model_context_window"] = self.context_window
        if self.compact_at is not None:
            settings["model_auto_compact_token_limit"] = self.compact_at
        for key, value in settings.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        return [*command, "-"]

    def propose(self, request: ProposalRequest) -> CodeProposal:
        return self.propose_with_timeout(request, timeout_s=self.timeout)

    @contextmanager
    def proposal_scope(self):
        """Share one candidate allowance across multiple reflection operations."""
        active = getattr(self, "_active_gateway", None)
        if active is not None or self.max_model_calls is None:
            yield active
            return
        from alphahebe.integrations.providers.codex_budget import ProposalBudgetGateway

        credential = os.environ.get(self.api_key_env)
        if not credential:
            raise ValueError("Proposer credential environment variable is unavailable")
        with ProposalBudgetGateway(
            self.base_url,
            calls=self.max_model_calls,
            output_tokens=self.output_tokens,
            timeout=self.timeout,
            proxy=os.environ.get(self.proxy_env) if self.proxy_env else None,
            credential=credential,
        ) as gateway:
            self._active_gateway = gateway
            self._proposal_deadline = time.monotonic() + self.timeout
            try:
                yield gateway
            finally:
                self._active_gateway = None

    def propose_with_timeout(self, request: ProposalRequest, *, timeout_s) -> CodeProposal:
        from alphahebe._internal.deadline import Deadline

        deadline = Deadline(min(self.timeout, Deadline(timeout_s).kwargs()["timeout_s"])).expires
        session = self.workspace / f"iteration-{request.iteration:06d}"
        session.mkdir(parents=True, exist_ok=False, mode=0o700)
        inputs, output = session / "input", session / "output"
        inputs.mkdir()
        output.mkdir()
        write_json(inputs / "request.json", asdict(request))
        (inputs / "instructions.txt").write_text(_INSTRUCTIONS)
        (inputs / "check_pi_syntax.mjs").write_text(NATIVE_SYNTAX_CHECK)
        environment = {
            "LANG": "C.UTF-8",
            "PATH": os.environ.get("PATH", ""),
        }
        for name in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "no_proxy",
        ):
            if os.environ.get(name):
                environment[name] = os.environ[name]
        if self.proxy_env:
            environment.update(
                HTTP_PROXY=os.environ[self.proxy_env],
                HTTPS_PROXY=os.environ[self.proxy_env],
            )
        # Inherited or explicit proxies must never capture loopback traffic
        # (credential-bearing requests to colocated endpoints).
        _force_loopback_direct(environment)
        if self.api_key_env:
            credential = os.environ.get(self.api_key_env)
            if not credential:
                raise ValueError("Proposer credential environment variable is unavailable")
            environment[self.api_key_env] = credential
        with self.proposal_scope() as gateway:
            if gateway:
                environment[self.api_key_env] = "hebe-proposal-budget"
                deadline = min(deadline, self._proposal_deadline)
            command = (
                self.command(inputs, output, base_url=gateway.url)
                if gateway
                else self.command(inputs, output)
            )
            return self._run_attempts(
                request, session, output, environment, command, deadline, gateway
            )

    def _run_attempts(self, request, session, output, environment, command, deadline, gateway):
        started = time.monotonic()
        initial_usage = gateway.usage if gateway else None

        def usage():
            return (
                {key: value - initial_usage[key] for key, value in gateway.usage.items()}
                if gateway
                else None
            )

        proposal_path = output / "proposal.json"
        status, attempts, proposal = "failed", [], None
        try:
            for attempt in range(1, self.max_attempts + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Codex proposer exceeded its total timeout")
                wait_seconds = min(remaining, self.attempt_timeout or remaining)
                event_name = "events.jsonl" if attempt == 1 else f"events-{attempt:03d}.jsonl"
                error_name = "stderr.txt" if attempt == 1 else f"stderr-{attempt:03d}.txt"
                timed_out = False
                with (
                    (session / event_name).open("xb") as events,
                    (session / error_name).open("xb") as errors,
                ):
                    process = subprocess.Popen(
                        command,
                        stdin=subprocess.PIPE,
                        stdout=events,
                        stderr=errors,
                        env=environment,
                        start_new_session=True,
                    )
                    try:
                        prompt = _INSTRUCTIONS if attempt == 1 else _CONTINUE
                        process.communicate(prompt.encode(), timeout=wait_seconds)
                    except subprocess.TimeoutExpired as exc:
                        timed_out = True
                        timeout_error = exc
                    finally:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                    attempts.append(
                        {
                            "events": event_name,
                            "returncode": process.returncode,
                            "timed_out": timed_out,
                        }
                    )
                if process.returncode and not timed_out:
                    # A malformed model-generated tool argument is a candidate
                    # attempt failure, not a trusted proposal. A bounded fresh
                    # attempt may use the checked files left in this workspace.
                    stderr_path = session / error_name
                    recoverable = (
                        stderr_path.stat().st_size <= 100_000
                        and "failed to parse function arguments"
                        in stderr_path.read_text(errors="replace")
                    )
                    attempts[-1]["recoverable_tool_failure"] = recoverable
                    if recoverable and attempt < self.max_attempts:
                        continue
                    raise RuntimeError("Codex proposer failed; inspect its private session log")
                if proposal_path.is_symlink() or (
                    proposal_path.exists()
                    and (not proposal_path.is_file() or proposal_path.stat().st_size > 2_000_000)
                ):
                    raise ValueError("Codex must write a bounded regular proposal.json")
                if proposal_path.is_file():
                    try:
                        candidate = json.loads(proposal_path.read_text())
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(candidate, dict) or set(candidate) != {
                        "parent",
                        "files",
                        "rationale",
                    }:
                        raise ValueError("Codex proposal has unexpected fields")
                    proposal = candidate
                    break
                if timed_out and (attempt == self.max_attempts or time.monotonic() >= deadline):
                    raise timeout_error
            if proposal is None:
                raise ValueError(
                    f"Codex did not write a valid proposal.json in {len(attempts)} attempts"
                )
            status = "complete"
        finally:
            write_json(
                session / "status.json",
                {
                    "status": status,
                    "attempts": attempts,
                    "budget_usage": usage(),
                    "proposal_budget_usage": gateway.usage if gateway else None,
                    "wall_seconds": time.monotonic() - started,
                },
            )
        usage_totals: dict[str, int] = {}
        for attempt in attempts:
            for line in (session / attempt["events"]).read_text().splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "turn.completed" and isinstance(event.get("usage"), dict):
                    for name, count in event["usage"].items():
                        if type(count) is int and count >= 0:
                            usage_totals[name] = usage_totals.get(name, 0) + count
        return CodeProposal(
            **proposal,
            interaction={
                "session": str(session),
                "identity": self.identity,
                "wall_seconds": time.monotonic() - started,
                "usage": usage_totals or None,
                "budget_usage": usage(),
                "proposal_budget_usage": gateway.usage if gateway else None,
                "attempts": len(attempts),
                "cost_usd": None,
            },
        )

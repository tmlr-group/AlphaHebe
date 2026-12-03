"""Native Mac/Linux Codex execution over a credential-free, proposal-scoped broker."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe._internal.source_check import NATIVE_SYNTAX_CHECK
from alphahebe.integrations.providers.codex import _CONTINUE, _INSTRUCTIONS
from alphahebe.integrations.providers.codex_login import (
    TOKEN_POLICY,
    ChatGPTLogin,
    LoginBudgetGateway,
)


def _file_digest(path):
    with path.open("rb") as file:
        result = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
        return result.hexdigest()


def mac_profile(*, inputs, output, home, temporary, codex, node, port):
    """Seatbelt grants software and this proposal only; never the real home."""
    read = [
        inputs,
        output,
        home,
        temporary,
        codex.parent,
        node.parent,
        Path("/System/Library"),
        Path("/usr"),
        Path("/bin"),
        Path("/sbin"),
        Path("/Library/Developer/CommandLineTools"),
        Path("/Library/Apple"),
        Path("/Library/Managed Preferences"),
        Path("/private/etc"),
        Path("/etc"),
        Path("/var/select"),
        Path("/private/var/select"),
        Path("/private/var/db/dyld"),
    ]
    # App bundles keep the Code Mode host in the enclosing, versioned CLI
    # package. Grant that software package, never the surrounding app/user data.
    for parent in codex.parents:
        if (parent / "codex-package.json").is_file() and (
            parent / "bin/codex-code-mode-host"
        ).is_file():
            read.append(parent)
            break
    ancestors = {Path("/"), Path("/tmp"), Path("/private/tmp"), Path("/var"), Path("/dev")}
    for path in read:
        ancestors.update(path.parents)

    def literal(p):
        return "(literal " + json.dumps(str(p), ensure_ascii=False) + ")"

    def subpath(p):
        return "(subpath " + json.dumps(str(p), ensure_ascii=False) + ")"

    return "\n".join(
        [
            "(version 1)",
            "(deny default)",
            "(allow process-exec process-fork)",
            "(allow process-info* (target self))",
            "(allow signal (target self))",
            "(allow sysctl-read)",
            # CoreFoundation synchronizes mandatory managed Codex policy through
            # these generation counters. User-preference read/write stays denied.
            '(allow ipc-posix-shm-read* (ipc-posix-name-prefix "apple.cfprefs."))',
            '(allow mach-lookup (global-name "com.apple.system.logger") '
            '(global-name "com.apple.system.notification_center") '
            '(global-name "com.apple.cfprefsd.agent") '
            '(global-name "com.apple.cfprefsd.daemon") '
            '(global-name "com.apple.system.opendirectoryd.libinfo"))',
            "(allow pseudo-tty)",
            '(allow file-read* file-write* file-ioctl (literal "/dev/ptmx"))',
            "(allow file-read* file-write* "
            '(require-all (regex #"^/dev/ttys[0-9]+") (extension "com.apple.sandbox.pty")))',
            '(allow file-read-data (literal "/"))',
            "(allow file-read-metadata " + " ".join(literal(p) for p in sorted(ancestors)) + ")",
            "(allow file-read* "
            + " ".join(subpath(p) for p in read)
            + " "
            + " ".join(
                literal(p) for p in ["/dev/null", "/dev/random", "/dev/urandom", "/etc/localtime"]
            )
            + ")",
            "(allow file-write* "
            + " ".join(subpath(p) for p in [output, home, temporary])
            + " "
            + literal("/dev/null")
            + ")",
            f'(allow network-outbound (remote tcp "localhost:{port}"))',
        ]
    )


class LocalCodexProposer:
    """Only launched by the local service, never on the solver host."""

    @staticmethod
    def validate_options(
        *,
        model,
        auth_file,
        reasoning_effort="medium",
        max_model_calls=20,
        output_tokens=32768,
        output_budget_policy=TOKEN_POLICY,
        timeout_seconds=300,
        max_attempts=3,
        codex_executable=None,
    ):
        if codex_executable is not None and (
            not isinstance(codex_executable, (str, os.PathLike))
            or not os.fspath(codex_executable).strip()
        ):
            raise ValueError("codex_executable must select a native executable path")
        if not isinstance(model, str) or not model.strip() or not auth_file:
            raise ValueError("Local Codex requires a model and existing login file")
        if reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Unsupported local reasoning effort")
        if any(
            type(v) is not int or v <= 0 for v in [max_model_calls, output_tokens, max_attempts]
        ):
            raise ValueError("Local Codex budgets must be positive integers")
        if output_budget_policy != TOKEN_POLICY:
            raise ValueError("ChatGPT login requires explicit observe_then_reject token policy")
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Local Codex timeout must be positive and finite")

    def __init__(
        self,
        *,
        workspace,
        model,
        auth_file,
        reasoning_effort="medium",
        max_model_calls=20,
        output_tokens=32768,
        output_budget_policy=TOKEN_POLICY,
        timeout_seconds=300,
        max_attempts=3,
        codex_executable=None,
    ):
        self.validate_options(
            model=model,
            auth_file=auth_file,
            reasoning_effort=reasoning_effort,
            max_model_calls=max_model_calls,
            output_tokens=output_tokens,
            output_budget_policy=output_budget_policy,
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
            codex_executable=codex_executable,
        )
        self.platform = sys.platform
        if self.platform not in {"darwin", "linux"}:
            raise RuntimeError("Local logged-in Codex requires macOS or Linux namespaces")
        if self.platform == "darwin" and not Path("/usr/bin/sandbox-exec").is_file():
            raise RuntimeError("Local logged-in Codex requires macOS Seatbelt")
        codex, node = codex_executable or shutil.which("codex"), shutil.which("node")
        if not codex or not node:
            raise RuntimeError("Local proposer requires installed Codex and Node")
        self.codex, self.node = Path(codex).expanduser().resolve(), Path(node).resolve()
        if not self.codex.is_file() or not os.access(self.codex, os.X_OK):
            raise ValueError("Select an installed native Codex executable")
        self.bwrap = None
        if self.platform == "linux":
            bwrap = shutil.which("bwrap")
            if not bwrap or not Path("/usr/bin/python3").is_file():
                raise RuntimeError("Linux local Codex requires Bubblewrap and /usr/bin/python3")
            self.bwrap = Path(bwrap).resolve()
            with self.codex.open("rb") as file:
                if file.read(4) != b"\x7fELF":
                    raise ValueError(
                        "Select the native Codex ELF with --codex-executable; "
                        "shell wrappers are not sandbox runtimes"
                    )
        self.workspace = Path(workspace).resolve()
        self.model, self.effort = model, reasoning_effort
        self.timeout, self.max_attempts = timeout_seconds, max_attempts
        self.attempt_timeout = None
        self.max_model_calls, self.output_tokens = max_model_calls, output_tokens
        self.login = ChatGPTLogin(auth_file, codex=str(self.codex))
        self.runtime_files = {"codex": self.codex, "node": self.node}
        self.package = self.codex.parent
        for parent in self.codex.parents:
            helper = parent / "bin/codex-code-mode-host"
            if (parent / "codex-package.json").is_file() and helper.is_file():
                self.package = parent
                self.runtime_files["code_mode_host"] = helper
                self.runtime_files["package_metadata"] = parent / "codex-package.json"
                break
        if self.platform == "linux":
            if "code_mode_host" not in self.runtime_files:
                raise RuntimeError(
                    "Linux Codex requires its matching CLI package and Code Mode host"
                )
            self.runtime_files.update(
                bubblewrap=self.bwrap, sandbox_python=Path("/usr/bin/python3")
            )
        self.runtime_hashes = {
            name: _file_digest(path) for name, path in self.runtime_files.items()
        }
        self.identity = {
            "provider": "codex-local-chatgpt",
            "model": model,
            "reasoning_effort": reasoning_effort,
            "version": subprocess.check_output([str(self.codex), "--version"], text=True).strip(),
            "isolation": (
                "macos-seatbelt-local-broker-v1"
                if self.platform == "darwin"
                else "linux-bubblewrap-unix-broker-v1"
            ),
            "auth_mode": "host-only-chatgpt-login",
            "context_window": None,
            "compact_at": None,
            "subagents": False,
            "max_model_calls": max_model_calls,
            "output_tokens": output_tokens,
            "output_budget_policy": output_budget_policy,
            "timeout_seconds": timeout_seconds,
            "max_attempts": max_attempts,
            "runtime_files_sha256": self.runtime_hashes,
            "implementation": {
                name: digest(Path(__file__).with_name(name).read_text())
                for name in [
                    "codex.py",
                    "codex_local.py",
                    "codex_login.py",
                    "codex_remote.py",
                    "codex_slots.py",
                    "codex_appserver.py",
                    "codex_linux.py",
                ]
            },
            "instructions_digest": digest(_INSTRUCTIONS),
            "syntax_check_digest": digest(NATIVE_SYNTAX_CHECK),
        }

    @contextmanager
    def proposal_scope(self):
        if active := getattr(self, "_active_gateway", None):
            yield active
            return
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        with LoginBudgetGateway(
            login=self.login,
            model=self.model,
            effort=self.effort,
            calls=self.max_model_calls,
            output_tokens=self.output_tokens,
            timeout=self.timeout,
            proxy=proxy,
            unix_socket=self.platform == "linux",
        ) as gateway:
            self._active_gateway = gateway
            self._proposal_deadline = time.monotonic() + self.timeout
            try:
                yield gateway
            finally:
                self._active_gateway = None

    def _process_workdir(self, output):
        return output

    def _attempt_prompt(self, attempt, session):
        text = _INSTRUCTIONS if attempt == 1 else _CONTINUE
        roots = {"/input": str(session / "input"), "/workspace": str(session / "output")}
        return re.sub(r"/(?:input|workspace)\b", lambda match: roots[match.group()], text)

    def command(self, inputs, output, *, base_url, unix_socket=None):
        session = output.parent
        home, temporary = session / "native-home", session / "tmp"
        home.mkdir(exist_ok=True, mode=0o700)
        temporary.mkdir(exist_ok=True, mode=0o700)
        settings = {
            "model_provider": "hebe_local",
            "model_providers.hebe_local.name": "Local ChatGPT login broker",
            "model_providers.hebe_local.base_url": base_url,
            "model_providers.hebe_local.wire_api": "responses",
            "model_providers.hebe_local.env_key": "HEBE_LOCAL_GATEWAY_TOKEN",
            "model_providers.hebe_local.supports_websockets": False,
            "model_providers.hebe_local.request_max_retries": 0,
            "model_providers.hebe_local.stream_max_retries": 0,
            "model_reasoning_effort": self.effort,
            "features.multi_agent": False,
            "features.multi_agent_v2": False,
            "approval_policy": "never",
        }
        if self.platform == "linux":
            from alphahebe.integrations.providers.codex_linux import linux_command

            if unix_socket is None:
                raise RuntimeError("Linux Codex must use the private Unix budget gateway")
            return linux_command(
                bwrap=self.bwrap,
                codex=self.codex,
                package=self.package,
                node=self.node,
                inputs=inputs,
                output=output,
                home=home,
                temporary=temporary,
                broker=unix_socket,
                settings=settings,
            )
        profile = session / "sandbox.sb"
        from urllib.parse import urlsplit

        profile.write_text(
            mac_profile(
                inputs=inputs,
                output=output,
                home=home,
                temporary=temporary,
                codex=self.codex,
                node=self.node,
                port=urlsplit(base_url).port,
            )
        )
        command = ["/usr/bin/sandbox-exec", "-f", str(profile), str(self.codex), "app-server"]
        for key, value in settings.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        return command

    def propose(self, request):
        return self.propose_with_timeout(request, timeout_s=self.timeout)

    def _check_budget(self, gateway):
        from alphahebe.optimization.methods.text.meta_harness.contracts import ProposalRejected

        if gateway.failure in {"call_limit", "token_limit"}:
            raise ProposalRejected(
                gateway.failure,
                {
                    "proposal_budget_usage": gateway.usage,
                    "output_budget_policy": "observe_then_reject",
                    "output_token_overrun": max(0, gateway.output_tokens - gateway.token_limit),
                },
            )
        if gateway.failure:
            raise RuntimeError("Native Codex usage is unknown; allowance closed")

    def propose_with_timeout(self, request, *, timeout_s):
        for name, path in self.runtime_files.items():
            if _file_digest(path) != self.runtime_hashes[name]:
                raise RuntimeError("Local Codex runtime changed; prepare a new frozen descriptor")
        for name, expected in self.identity["implementation"].items():
            if digest(Path(__file__).with_name(name).read_text()) != expected:
                raise RuntimeError("Local proposer implementation changed while serving")
        session = self.workspace / f"iteration-{request.iteration:06d}"
        session.mkdir(parents=True, exist_ok=False, mode=0o700)
        inputs, output = session / "input", session / "output"
        inputs.mkdir()
        output.mkdir()
        write_json(inputs / "request.json", asdict(request))
        (inputs / "instructions.txt").write_text(self._attempt_prompt(1, session))
        (inputs / "check_pi_syntax.mjs").write_text(NATIVE_SYNTAX_CHECK)
        with self.proposal_scope() as gateway:
            command = self.command(
                inputs, output, base_url=gateway.url, unix_socket=gateway.unix_path
            )
            environment = {
                "PATH": (
                    f"{self.node.parent}:/usr/bin:/bin:/usr/sbin:/sbin"
                    if self.platform == "darwin"
                    else "/runtime/bin:/usr/bin:/bin"
                ),
                "LANG": "en_US.UTF-8",
                "HOME": str(session / "native-home"),
                "CODEX_HOME": str(session / "native-home"),
                "TMPDIR": str(session / "tmp"),
                "HEBE_LOCAL_GATEWAY_TOKEN": gateway.token,
            }
            deadline = min(self._proposal_deadline, time.monotonic() + min(timeout_s, self.timeout))
            return self._run_local_turns(
                request, session, output, environment, command, deadline, gateway
            )

    def _run_local_turns(self, request, session, output, environment, command, deadline, gateway):
        from alphahebe.integrations.providers.codex_appserver import run_turn
        from alphahebe.optimization.methods.text.meta_harness.contracts import (
            CodeProposal,
            ProposalRejected,
        )

        started = time.monotonic()
        initial = dict(gateway.usage)
        initial_input = gateway.provider_usage["input_tokens"]
        attempts = []
        status = "failed"
        proposal = None
        try:
            for attempt in range(1, self.max_attempts + 1):
                record = {"attempt": attempt, "status": "started"}
                attempts.append(record)
                with (
                    (session / f"events-{attempt:03d}.jsonl").open("xb") as events,
                    (session / f"stderr-{attempt:03d}.txt").open("xb") as errors,
                ):
                    try:
                        record.update(
                            run_turn(
                                command,
                                environment=environment,
                                output=output,
                                prompt=self._attempt_prompt(attempt, session),
                                model=self.model,
                                effort=self.effort,
                                deadline=deadline,
                                events=events,
                                errors=errors,
                            )
                        )
                    except Exception:
                        self._check_budget(gateway)
                        raise
                self._check_budget(gateway)
                record["status"] = "completed"
                path = output / "proposal.json"
                if (
                    path.is_symlink()
                    or path.exists()
                    and (not path.is_file() or path.stat().st_size > 2_000_000)
                ):
                    raise ValueError("Native Codex must deliver a bounded regular proposal file")
                if path.is_file():
                    try:
                        value = json.loads(path.read_text())
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(value, dict) or set(value) != {
                        "parent",
                        "files",
                        "rationale",
                    }:
                        raise ValueError("Native Codex proposal has unexpected fields")
                    proposal = value
                    status = "complete"
                    break
            if proposal is None:
                raise ProposalRejected("no_submission", {"proposal_budget_usage": gateway.usage})
        finally:
            write_json(
                session / "status.json",
                {
                    "status": status,
                    "attempts": attempts,
                    "proposal_budget_usage": gateway.usage,
                    "wall_seconds": time.monotonic() - started,
                    "provider_usage": gateway.provider_usage,
                    "failure_detail": gateway.failure_detail,
                },
            )
        return CodeProposal(
            **proposal,
            interaction={
                "identity": self.identity,
                "attempts": len(attempts),
                "wall_seconds": time.monotonic() - started,
                "budget_usage": {k: v - initial[k] for k, v in gateway.usage.items()},
                "proposal_budget_usage": gateway.usage,
                "output_budget_policy": "observe_then_reject",
                "provider_usage": {
                    "input_tokens": (
                        gateway.input_tokens - initial_input
                        if initial_input is not None and gateway.input_usage_known
                        else None
                    ),
                    "output_tokens": gateway.output_tokens - initial["output_tokens"],
                },
                "cost_usd": None,
            },
        )

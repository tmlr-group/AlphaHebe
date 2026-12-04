"""Isolated Pi application source with a separate credential-owning model broker.

The source process has no network, credentials or evaluator reads. Its messages
are requests, not evidence: only the parent records broker responses and the
submitted bytes. Model-tool budgets count externally observed provider toolCall
blocks, not arbitrary local JavaScript helper invocations.
"""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import math
import os
import platform
import selectors
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path, PurePosixPath

import psutil
from alphacore import process as owned_process

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.integrations.pi.session import PiOptimizerConfig, PiOptimizerSession, _redact

_MODULE = Path(__file__).parent
_SCHEMA = "alphahebe.pi-source-target-trace.v1"
_SOURCE_FILES = 256


class PiSourceTargetError(RuntimeError):
    """No valid target submission exists after a source/runtime/model failure."""


_PROCESS_SCHEMA = "alphahebe.native-process.v1"
_control_directory = partial(owned_process.control_directory, error_type=PiSourceTargetError)
_register_process = partial(owned_process.register_process, schema=_PROCESS_SCHEMA)
_read_process_record = partial(
    owned_process.read_process_record, schema=_PROCESS_SCHEMA, error_type=PiSourceTargetError
)
_stop_process = partial(owned_process.stop_process, error_type=PiSourceTargetError)
_sync_directory = owned_process.sync_directory
cleanup_source_processes = partial(
    owned_process.cleanup_processes, schema=_PROCESS_SCHEMA, error_type=PiSourceTargetError
)


class PiSourceTargetCleanupError(PiSourceTargetError):
    """All children were attempted; inspect the chained primary error and failures.

    Failure objects stay private to the caller. The public summary contains only
    cleanup operations and exception types, never stderr or credential values.
    """

    def __init__(self, failures, primary_error):
        self.cleanup_failures = tuple(failures)
        self.primary_error = primary_error
        summary = ", ".join(f"{operation}:{type(error).__name__}" for operation, error in failures)
        super().__init__("Pi source cleanup incomplete: " + summary)


@dataclass
class _OwnedProcess:
    process: subprocess.Popen
    owner: psutil.Process | None = None
    record: Path | None = None


def _cleanup_processes(processes, control):
    """Try every owned Popen, including partial startup, and retain uncertain records."""
    failures = []
    for tracked in reversed(processes):
        process, owner = tracked.process, tracked.owner
        complete = True
        if owner is not None:
            try:
                _stop_process(owner)
            except psutil.NoSuchProcess:
                pass
            except Exception as error:
                failures.append(("stop_tree", error))
                complete = False
        # Popen refers to our own unreaped child: unlike a newly looked-up PID,
        # this fallback cannot target an unrelated process after PID reuse.
        try:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        except Exception as error:
            failures.append(("reap_child", error))
            complete = False
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=5)
            except Exception as fallback_error:
                failures.append(("reap_child_fallback", fallback_error))
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception as error:
                failures.append(("close_pipe", error))
        if not complete or process.returncode is None:
            continue
        # Registration can write the canonical record and then fail (e.g. fsync).
        # Discover only this captured PID/creation identity, never another job's record.
        try:
            candidates = []
            for path in control.glob("*.json"):
                record = _read_process_record(path)
                if (
                    owner is not None
                    and record["pid"] == owner.pid
                    and record["created"] == owner.create_time()
                ):
                    candidates.append(path)
                elif tracked.record == path:
                    raise PiSourceTargetError("Owned source process registry identity changed")
            for path in candidates:
                path.unlink()
        except Exception as error:
            failures.append(("remove_record", error))
    try:
        _sync_directory(control)
    except Exception as error:
        failures.append(("sync_registry", error))
    return failures


class _CandidateFailure(Exception):
    """The source process exceeded its declared resource budget."""


def _scratch_usage(directory, byte_limit, entry_limit):
    """Count logical regular-file bytes and all entries without following links.

    Directory/file/symlink entries all consume the count budget, preventing an
    empty-directory flood from making a watchdog scan unbounded. Hard links are
    conservatively counted per path; sparse files use logical, not allocated,
    bytes. FD-relative O_NOFOLLOW opens prevent a directory-to-symlink race from
    exposing another host directory to this privileged observer.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    pending = [os.open(directory, flags)]
    total_bytes = entries_seen = 0
    try:
        while pending:
            descriptor = pending.pop()
            try:
                with os.scandir(descriptor) as entries:
                    for entry in entries:
                        try:
                            status = os.stat(entry.name, dir_fd=descriptor, follow_symlinks=False)
                        except FileNotFoundError:
                            continue
                        entries_seen += 1
                        if entries_seen > entry_limit:
                            raise _CandidateFailure(
                                f"Candidate exceeded reactive scratch entry limit "
                                f"({entries_seen} > {entry_limit})"
                            )
                        if stat.S_ISREG(status.st_mode):
                            total_bytes += status.st_size
                            if total_bytes > byte_limit:
                                raise _CandidateFailure(
                                    f"Candidate exceeded reactive scratch byte limit "
                                    f"({total_bytes} > {byte_limit})"
                                )
                        elif stat.S_ISDIR(status.st_mode):
                            try:
                                child = os.open(entry.name, flags, dir_fd=descriptor)
                            except OSError as exc:
                                if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                                    continue
                                raise
                            pending.append(child)
            finally:
                os.close(descriptor)
    finally:
        for descriptor in pending:
            os.close(descriptor)
    return total_bytes, entries_seen


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _tree_digest(root):
    """Hash installed dependency bytes and links without following directory links."""
    result = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            value = os.readlink(path).encode()
        elif path.is_file():
            file_hash = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    file_hash.update(block)
            value = file_hash.digest()
        else:
            continue
        result.update(_canonical([path.relative_to(root).as_posix(), value.hex()]))
    return result.hexdigest()


@dataclass(frozen=True)
class PiSourceTargetConfig:
    entrypoint: str = "harness.mjs"
    timeout_seconds: float = 240
    max_model_calls: int = 8
    max_tool_calls: int = 32
    memory_mb: int = 1024
    host_free_memory_mb: int = 1024
    scratch_mb: int = 64
    scratch_files: int = 256
    host_free_disk_mb: int = 4096
    request_bytes: int = 4194304
    output_bytes: int = 4194304
    answer_bytes: int = 262144
    source_bytes: int = 1048576

    def __post_init__(self):
        _source_path(self.entrypoint)
        if not self.entrypoint.endswith((".mjs", ".js")):
            raise ValueError("Pi source entrypoint must be ESM .mjs/.js; TypeScript is unsupported")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("Source timeout_seconds must be positive and finite")
        for key, value in asdict(self).items():
            if key not in {"entrypoint", "timeout_seconds"} and (
                type(value) is not int or value <= 0
            ):
                raise ValueError(f"Source {key} must be a positive integer")


@dataclass(frozen=True)
class PiSourceTargetResult:
    answer: str
    answer_sha256: str
    source_sha256: str
    trace: Mapping
    usage: Mapping
    identity: Mapping

    def __post_init__(self):
        for name in ("trace", "usage", "identity"):
            object.__setattr__(self, name, freeze_mapping(copy.deepcopy(getattr(self, name))))


def _source_path(value):
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\x00" in value
        or PurePosixPath(value).is_absolute()
        or any(part in {"", ".", "..", "node_modules", ".git"} for part in value.split("/"))
        or any(part.startswith(".") for part in value.split("/"))
        or Path(value).name in {"package.json", "package-lock.json", "npm-shrinkwrap.json"}
    ):
        raise ValueError("Pi source paths must be safe relative application files")
    return value


def source_digest(files):
    """Content identity of executed paths/bytes, separate from a CAS tree revision."""
    return _sha(_canonical({name: _sha(value) for name, value in sorted(files.items())}))


def _sdk_root(sdk):
    for parent in sdk.parents:
        if parent.name == ".pnpm":
            return parent
    for parent in sdk.parents:
        if parent.name == "node_modules":
            return parent
    raise PiSourceTargetError("Pinned Pi SDK must live in an explicit node_modules runtime")


def _profile(node, software, source, bootstrap, scratch):
    roots = (*software, source, bootstrap, Path("/System/Library"), Path("/usr/lib"))
    ancestors = {Path("/"), Path("/private"), Path("/private/var"), Path("/var")}
    for root in (*roots, scratch, node):
        ancestors.update(root.parents)

    def literal(path):
        # Seatbelt paths need literal UTF-8, not JSON's ASCII-only \u escapes.
        return "(literal " + json.dumps(str(path), ensure_ascii=False) + ")"

    return "\n".join(
        [
            "(version 1)",
            "(deny default)",
            f"(allow process-exec {literal(node)})",
            "(allow process-info* (target self))",
            "(allow signal (target self))",
            '(allow file-read-data (literal "/"))',
            '(allow sysctl-read (sysctl-name-regex #"^hw\\.") '
            '(sysctl-name "kern.osrelease") (sysctl-name "kern.ostype") '
            '(sysctl-name "kern.osversion") (sysctl-name "kern.version") '
            '(sysctl-name "kern.maxfilesperproc") (sysctl-name "kern.hostname"))',
            "(allow file-read-metadata " + " ".join(map(literal, sorted(ancestors))) + ")",
            "(allow file-read* "
            + " ".join(
                "(subpath " + json.dumps(str(root), ensure_ascii=False) + ")" for root in roots
            )
            + " "
            + " ".join(map(literal, ("/dev/null", "/dev/random", "/dev/urandom", "/etc/localtime")))
            + ")",
            f"(allow file-read* (subpath {json.dumps(str(scratch), ensure_ascii=False)}))",
            f"(allow file-write* (subpath {json.dumps(str(scratch), ensure_ascii=False)}) "
            f"{literal('/dev/null')})",
        ]
    )


class PiSourceTargetRunner:
    """A fresh sandbox, credential broker and immutable source export per solve."""

    def __init__(self, target: PiOptimizerConfig, config: PiSourceTargetConfig):
        if target.require_tool_call or target.isolate_process_group:
            raise ValueError(
                "Pi source targets require require_tool_call=false/isolate_process_group=false"
            )
        if target.timeout_seconds is None:
            raise ValueError("Pi source targets require a finite timeout_seconds")
        self.target, self.config = target, config
        self._session = PiOptimizerSession(target)
        self._linux = None

    def _runtime(self):
        if sys.platform == "linux":
            if self._linux is None:
                from alphahebe.integrations._internal._linux_sandbox import LinuxSandbox

                self._linux = LinuxSandbox()
        elif sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
            raise PiSourceTargetError("Pi source requires macOS Seatbelt or Linux bubblewrap")
        node = Path(shutil.which(self.target.node) or self.target.node).resolve(strict=True)
        sdk = self._session._sdk_path()
        software = (node.parent.parent, _sdk_root(sdk))
        auth = Path(self.target.codex_auth_file).resolve() if self.target.codex_auth_file else None
        if auth is not None and any(auth.is_relative_to(root) for root in software):
            raise PiSourceTargetError("Codex auth file overlaps a readable runtime root")
        return node, sdk, software

    @property
    def identity(self):
        node, sdk, software = self._runtime()
        return {
            "schema": "alphahebe.pi-source-runtime.v1",
            "target": self._session.identity,
            "limits": asdict(self.config),
            "node": str(node),
            "node_sha256": _sha(node.read_bytes()),
            "sdk": str(sdk),
            "sdk_manifest_sha256": _sha((sdk / "package.json").read_bytes()),
            "sdk_dist_sha256": _sha(
                _canonical(
                    {
                        path.relative_to(sdk).as_posix(): _sha(path.read_bytes())
                        for path in sorted((sdk / "dist").rglob("*"))
                        if path.is_file()
                    }
                )
            ),
            "software_roots": list(map(str, software)),
            "dependency_tree_sha256": _tree_digest(software[-1]),
            "platform": {
                "system": sys.platform,
                "macos": platform.mac_ver()[0],
                "machine": platform.machine(),
            },
            "dependency_lock_sha256": _sha((software[-1] / "lock.yaml").read_bytes())
            if (software[-1] / "lock.yaml").is_file()
            else None,
            "scripts": {
                name: _sha((_MODULE / name).read_bytes())
                for name in (
                    "source_worker.mjs",
                    "model_broker.mjs",
                    "model_runtime.mjs",
                    "codex_stream.mjs",
                    "auth.mjs",
                )
            },
            "isolation": self._linux.identity
            if self._linux is not None
            else "seatbelt-no-network-no-credentials-source-readonly-scratch-writable",
            "tool_budget": "provider-observed-toolCall-blocks-not-local-javascript-functions",
        }

    def validate_files(self, files):
        if not isinstance(files, Mapping) or not files or len(files) > _SOURCE_FILES:
            raise ValueError("Pi source requires 1..256 files")
        total = 0
        for name, value in files.items():
            _source_path(name)
            if not isinstance(value, bytes):
                raise TypeError("Pi source contents must be bytes")
            if name.endswith((".ts", ".tsx", ".jsx")):
                raise ValueError("Pi source currently supports ESM .mjs/.js, not TypeScript/JSX")
            if not name.endswith((".mjs", ".js", ".json", ".md", ".txt")):
                raise ValueError("Unsupported Pi application source file type")
            total += len(value)
        if total > self.config.source_bytes:
            raise ValueError("Pi source exceeds source_bytes")
        if self.config.entrypoint not in files:
            raise ValueError("Pi source entrypoint is absent")
        node, _, _ = self._runtime()
        for name, value in files.items():
            if name.endswith((".mjs", ".js")):
                result = subprocess.run(
                    [str(node), "--input-type=module", "--check"],
                    input=value,
                    capture_output=True,
                    timeout=10,
                    env={"PATH": os.defpath},
                )
                if result.returncode:
                    raise ValueError(f"Invalid ESM JavaScript source: {name}")

    def preflight(self):
        self._session.preflight()
        self._execute({}, {}, preflight=True)
        return self.identity

    def run(self, files, public_input, *, timeout_s=None, output_root=None, on_event=None):
        if not isinstance(files, Mapping):
            raise TypeError("Pi source files must be a mapping")
        files = dict(files)  # Detach the exact staged bytes from mutable caller state.
        self.validate_files(files)
        if isinstance(public_input, str):
            public_input = {"problem": public_input}
        if not isinstance(public_input, dict):
            raise TypeError("Pi source public input must be a mapping or problem string")
        return self._execute(
            files, public_input, timeout_s=timeout_s, output_root=output_root, on_event=on_event
        )

    def _execute(
        self,
        files,
        public_input,
        *,
        timeout_s=None,
        output_root=None,
        on_event=None,
        preflight=False,
    ):
        node, sdk, software = self._runtime()
        runtime_identity = self.identity
        limits = self.config
        caps = [limits.timeout_seconds, self.target.timeout_seconds]
        if timeout_s is not None:
            if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError("Source outer timeout must be positive and finite")
            caps.append(timeout_s)
        deadline = time.monotonic() + min(caps)
        public = json.loads(_canonical(public_input))
        if len(_canonical(public)) > limits.request_bytes:
            raise ValueError("Source public input exceeds request_bytes")
        credential = self._session._credential()
        requests, seen, answer = [], set(), None
        usage = {
            key: 0
            for key in (
                "input",
                "output",
                "cacheRead",
                "cacheWrite",
                "total",
                "model_calls",
                "tool_calls",
            )
        }
        usage.update(reported_cost=None, cost_basis="unconfigured")
        processes, buffers = [], {}

        def event(value):
            if on_event is not None:
                on_event(json.loads(_canonical(value)))

        stage_parent = Path(output_root).resolve() if output_root is not None else None
        if stage_parent is not None:
            stage_parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="hebe-pi-source-", dir=stage_parent) as directory:
            root = Path(directory).resolve()
            source, scratch, bootstrap, broker_home = [
                root / name for name in ("source", "scratch", "bootstrap", "broker")
            ]
            for path in (source, scratch, bootstrap, broker_home):
                path.mkdir(mode=0o700)
            control_temporary = output_root is None
            control = _control_directory(
                Path(tempfile.mkdtemp(prefix="hebe-pi-source-control-"))
                if control_temporary
                else Path(output_root).resolve() / "source-processes",
                create=True,
            )
            if any(control.is_relative_to(path) for path in software):
                raise PiSourceTargetError("Source process registry overlaps readable runtime")
            for name, value in files.items():
                destination = source / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(value)
                destination.chmod(0o400)
            for path in sorted(source.rglob("*"), reverse=True):
                if path.is_dir():
                    path.chmod(0o500)
            source.chmod(0o500)
            (bootstrap / "source_worker.mjs").write_bytes(
                (_MODULE / "source_worker.mjs").read_bytes()
            )
            profile = root / "sandbox.sb"
            profile.write_text(_profile(node, software, source, bootstrap, scratch))

            def guard():
                if time.monotonic() >= deadline:
                    raise PiSourceTargetError("Pi source whole-target deadline exceeded")
                if psutil.virtual_memory().available < limits.host_free_memory_mb * 1024**2:
                    raise PiSourceTargetError(
                        "Host available memory fell below source safety floor"
                    )
                if psutil.disk_usage(scratch).free < limits.host_free_disk_mb * 1024**2:
                    raise PiSourceTargetError("Host free disk fell below source safety floor")
                try:
                    _scratch_usage(scratch, limits.scratch_mb * 1024**2, limits.scratch_files)
                except _CandidateFailure as exc:
                    raise PiSourceTargetError(str(exc)) from None
                if processes:
                    try:
                        owner = processes[-1].owner
                        rss = 0
                        if owner is not None:
                            for child in (owner, *owner.children(recursive=True)):
                                try:
                                    rss += child.memory_info().rss
                                except psutil.NoSuchProcess:
                                    pass
                    except psutil.NoSuchProcess:
                        rss = 0
                    if rss > limits.memory_mb * 1024**2:
                        raise PiSourceTargetError("Pi source exceeded reactive RSS limit")

            def launch(argv, environment):
                process = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=environment,
                    cwd=scratch,
                )
                tracked = _OwnedProcess(process)
                processes.append(tracked)
                owner = psutil.Process(process.pid)
                tracked.owner = owner
                tracked.record = _register_process(control, owner)
                buffers[process.pid] = {"stdout": bytearray(), "stderr": bytearray(), "read": 0}
                for stream in (process.stdin, process.stdout, process.stderr):
                    os.set_blocking(stream.fileno(), False)
                return process

            def send(process, value):
                raw = _canonical(value) + b"\n"
                if len(raw) > limits.request_bytes:
                    raise PiSourceTargetError("Source IPC request exceeded byte budget")
                position = 0
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdin, selectors.EVENT_WRITE)
                    while position < len(raw):
                        guard()
                        if not selector.select(0.05):
                            continue
                        try:
                            position += os.write(process.stdin.fileno(), raw[position:])
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            raise PiSourceTargetError("Source/broker IPC disconnected") from None

            def receive(process):
                state = buffers[process.pid]
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
                    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
                    while True:
                        guard()
                        if b"\n" in state["stdout"]:
                            line, _, rest = state["stdout"].partition(b"\n")
                            state["stdout"] = bytearray(rest)
                            try:
                                value = json.loads(line)
                            except (ValueError, UnicodeError):
                                raise PiSourceTargetError(
                                    "Malformed source/broker JSON IPC"
                                ) from None
                            if not isinstance(value, dict):
                                raise PiSourceTargetError("Source/broker IPC must be an object")
                            return value
                        for key, _ in selector.select(0.05):
                            chunk = os.read(key.fileobj.fileno(), 65536)
                            if not chunk:
                                selector.unregister(key.fileobj)
                                continue
                            state["read"] += len(chunk)
                            if state["read"] > limits.output_bytes:
                                raise PiSourceTargetError(
                                    "Source/broker output exceeded byte budget"
                                )
                            state[key.data].extend(chunk)
                        if not selector.get_map() or (
                            process.poll() is not None and not state["stdout"]
                        ):
                            raise PiSourceTargetError("Source/broker exited without completion")

            try:
                guard()
                base_env = {"PATH": str(node.parent) + os.pathsep + os.defpath, "PI_OFFLINE": "1"}
                broker_env = {
                    **base_env,
                    "HOME": str(broker_home),
                    "TMPDIR": str(broker_home),
                    "HEBE_SOURCE_TOKEN": credential,
                }
                broker = launch([str(node), str(_MODULE / "model_broker.mjs")], broker_env)
                broker_config = {
                    **asdict(self.target),
                    "sdk_path": str(sdk),
                    "workspace": str(broker_home),
                    "codex_access_token": self.target.codex_auth_file is not None,
                }
                if self.target.base_url:
                    broker_config["context_window"] = self.target.context_window or 128000
                    broker_config["max_tokens"] = self.target.max_tokens or 16384
                for key in ("codex_auth_file", "api_key_env"):
                    broker_config.pop(key)
                send(broker, broker_config)
                ready = receive(broker)
                expected = {
                    "type": "ready",
                    "provider": self.target.provider,
                    "model": self.target.model,
                    "thinking_level": self.target.thinking_level,
                    "sdk": "1.5.0",
                }
                if (
                    set(ready) != {*expected, "context_window", "max_tokens"}
                    or any(ready.get(key) != value for key, value in expected.items())
                    or any(
                        type(ready.get(key)) is not int or ready[key] <= 0
                        for key in ("context_window", "max_tokens")
                    )
                ):
                    raise PiSourceTargetError("Trusted model broker could not establish binding")
                worker_env = {
                    **base_env,
                    "HOME": str(scratch),
                    "TMPDIR": str(scratch),
                    "PI_CODING_AGENT_DIR": str(scratch),
                }
                worker_command = (
                    self._linux.command(
                        node,
                        [str(bootstrap / "source_worker.mjs")],
                        readonly=(*software, source, bootstrap),
                        scratch=scratch,
                        environment=worker_env,
                    )
                    if self._linux is not None
                    else [
                        "/usr/bin/sandbox-exec",
                        "-f",
                        str(profile),
                        str(node),
                        str(bootstrap / "source_worker.mjs"),
                    ]
                )
                worker = launch(
                    worker_command,
                    worker_env,
                )
                send(
                    worker,
                    {
                        "sdk_path": str(sdk),
                        "source_root": str(source),
                        "scratch": str(scratch),
                        "entrypoint": limits.entrypoint,
                        "public_input": public,
                        "preflight": preflight,
                        "linux_boundary": self._linux is not None,
                        "model": self.target.model,
                        "thinking_level": self.target.thinking_level,
                        "context_window": ready["context_window"],
                        "max_tokens": ready["max_tokens"],
                        "auto_compaction": self.target.auto_compaction,
                        "compaction_keep_recent_tokens": self.target.compaction_keep_recent_tokens,
                    },
                )
                loaded = False
                while True:
                    message = receive(worker)
                    kind = message.get("type")
                    if preflight and message == {"type": "preflight_complete"}:
                        return None
                    if kind == "loaded" and set(message) == {"type"} and not loaded:
                        loaded = True
                        continue
                    if kind == "log" and set(message) == {"type", "text"}:
                        continue  # Untrusted diagnostics never become canonical evidence.
                    if kind == "error":
                        event(
                            {
                                "type": "source_private_failure",
                                "origin": "untrusted-source",
                                "error_type": str(message.get("error_type", "Error"))[:80],
                                "message": _redact(str(message.get("message", "")), credential)[
                                    :4000
                                ],
                            }
                        )
                        raise PiSourceTargetError(
                            "Source protocol/module load or entrypoint failed"
                        )
                    if kind == "complete" and set(message) == {"type"}:
                        if answer is None or not requests:
                            raise PiSourceTargetError(
                                "Source completed without model-backed submission"
                            )
                        worker.stdin.close()
                        while worker.poll() is None:
                            guard()
                            time.sleep(0.01)
                        if worker.returncode != 0:
                            raise PiSourceTargetError("Source entrypoint did not exit cleanly")
                        break
                    if kind not in {"model", "submit"} or not loaded:
                        raise PiSourceTargetError("Invalid source protocol or module load failure")
                    identifier = message.get("id")
                    if (
                        not isinstance(identifier, str)
                        or not 1 <= len(identifier) <= 80
                        or identifier in seen
                    ):
                        raise PiSourceTargetError("Source request identity is invalid or repeated")
                    seen.add(identifier)
                    if answer is not None:
                        raise PiSourceTargetError("Source requested work after final submission")
                    if kind == "submit":
                        if set(message) != {"type", "id", "answer"} or not requests:
                            raise PiSourceTargetError(
                                "Submission requires completed model evidence"
                            )
                        answer = message["answer"]
                        if (
                            not isinstance(answer, str)
                            or not answer.strip()
                            or len(answer.encode()) > limits.answer_bytes
                        ):
                            raise PiSourceTargetError("Source answer must be bounded nonempty text")
                        event({"type": "source_submission", "answer_sha256": _sha(answer.encode())})
                        send(
                            worker,
                            {"type": "reply", "id": identifier, "result": {"accepted": True}},
                        )
                        continue
                    if (
                        set(message) != {"type", "id", "context"}
                        or len(requests) >= limits.max_model_calls
                    ):
                        raise PiSourceTargetError("Source model-call schema/budget exceeded")
                    context = message["context"]
                    if (
                        not isinstance(context, dict)
                        or set(context) - {"systemPrompt", "messages", "tools"}
                        or not isinstance(context.get("messages"), list)
                    ):
                        raise PiSourceTargetError("Source model context is invalid")
                    call_id = f"model-{len(requests) + 1:06d}"
                    event(
                        {
                            "type": "source_model_request",
                            "id": call_id,
                            "context_sha256": _sha(_canonical(context)),
                        }
                    )
                    send(broker, {"type": "model", "id": call_id, "context": context})
                    received = receive(broker)
                    if (
                        received.get("type") != "model_result"
                        or received.get("id") != call_id
                        or set(received) != {"type", "id", "response"}
                    ):
                        diagnostic = {
                            "origin": "trusted-model-broker",
                            "error_type": str(received.get("error_type", "ProtocolError"))[:80],
                            "finish_reason": str(received.get("finish_reason", "unknown"))[:40],
                            "http_status": received.get("http_status")
                            if type(received.get("http_status")) is int
                            else None,
                            "message": _redact(str(received.get("message", "")), credential)[:4000],
                        }
                        event({"type": "source_private_failure", **diagnostic})
                        raise PiSourceTargetError(
                            "Trusted model request failed or returned invalid evidence "
                            f"(HTTP status {diagnostic['http_status']})"
                        )
                    response = _redact(received["response"], credential)
                    if (
                        not isinstance(response, dict)
                        or response.get("model") != self.target.model
                        or response.get("provider") != self.target.provider
                    ):
                        raise PiSourceTargetError("Trusted model response identity mismatch")
                    provider_usage = response.get("usage", {})
                    for key in ("input", "output", "cacheRead", "cacheWrite"):
                        value = provider_usage.get(key, 0)
                        if type(value) is not int or value < 0:
                            raise PiSourceTargetError("Invalid trusted model usage")
                        usage[key] += value
                    usage["total"] = sum(
                        usage[key] for key in ("input", "output", "cacheRead", "cacheWrite")
                    )
                    tools = sum(
                        item.get("type") == "toolCall" for item in response.get("content", [])
                    )
                    usage["model_calls"] += 1
                    usage["tool_calls"] += tools
                    if usage["tool_calls"] > limits.max_tool_calls:
                        raise PiSourceTargetError("Source model-tool budget exceeded")
                    record = {
                        "id": call_id,
                        "provider": self.target.provider,
                        "model": self.target.model,
                        "thinking_level": self.target.thinking_level,
                        "request_sha256": _sha(_canonical(context)),
                        "response_sha256": _sha(_canonical(response)),
                        "context": context,
                        "response": response,
                    }
                    requests.append(record)
                    event({"type": "source_model_result", "receipt": record})
                    send(worker, {"type": "reply", "id": identifier, "result": response})
                source_sha = source_digest(files)
                answer_sha = _sha(answer.encode())
                trace = {
                    "schema": _SCHEMA,
                    "source_sha256": source_sha,
                    "answer_sha256": answer_sha,
                    "requests": requests,
                    "submitted": {
                        "answer_sha256": answer_sha,
                        "model_calls": usage["model_calls"],
                        "tool_calls": usage["tool_calls"],
                    },
                }
                if self.identity != runtime_identity:
                    raise PiSourceTargetError("Pi source runtime changed during execution")
                return PiSourceTargetResult(
                    answer, answer_sha, source_sha, trace, usage, runtime_identity
                )
            finally:
                primary_error = sys.exc_info()[1]
                failures = _cleanup_processes(processes, control)
                if control_temporary and not failures:
                    try:
                        control.rmdir()
                    except OSError as error:
                        failures.append(("remove_private_registry", error))
                if failures:
                    raise PiSourceTargetCleanupError(failures, primary_error) from primary_error

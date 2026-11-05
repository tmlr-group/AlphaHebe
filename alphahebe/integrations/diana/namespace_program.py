"""Single-process Python execution in an unprivileged Linux namespace sandbox.

No host project, home, credentials, procfs or network is exposed. Runtime roots
are trusted, caller-authorized software, not candidate workspaces. This adapter
deliberately forbids subprocesses and threads rather than approximating aggregate
resource limits without writable cgroups.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sysconfig
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from alphacore.containers import (
    FUNCTION_RUNNER_SOURCE as _FUNCTION_RUNNER,
)
from alphacore.containers import (
    ContainerProgramResult,
)
from alphacore.containers import (
    OutputLimitError as _CandidateLimit,
)
from alphacore.containers import (
    exchange_bounded as _exchange,
)
from alphacore.containers import (
    parse_json_value as _json_value,
)

_MOUNT = r"""
set -eu
root=$1
runtime=$2
system_lib=$3
tmp_mb=$4
bootstrap=$5
mount --make-rprivate /
mount -t tmpfs -o size=4m,nosuid,nodev tmpfs "$root"
mkdir -p "$root/runtime/bin" "$root/runtime/lib" "$root/usr/lib64" "$root/tmp"
ln -s usr/lib64 "$root/lib64"
ln -s usr/lib64 "$root/lib"
touch "$root/runtime/bin/python"
mount --bind "$runtime/bin/python" "$root/runtime/bin/python"
mount -o remount,bind,ro,nosuid,nodev "$root/runtime/bin/python"
mount --bind "$runtime/lib" "$root/runtime/lib"
mount -o remount,bind,ro,nosuid,nodev "$root/runtime/lib"
for directory in "$root"/runtime/lib/python*/site-packages; do
    if [ -d "$directory" ]; then
        mount -t tmpfs -o size=4k,ro,nosuid,nodev,noexec tmpfs "$directory"
    fi
done
mount --bind "$system_lib" "$root/usr/lib64"
mount -o remount,bind,ro,nosuid,nodev "$root/usr/lib64"
mount -t tmpfs -o "size=${tmp_mb}m,nosuid,nodev,noexec" tmpfs "$root/tmp"
mount -o remount,bind,ro,nosuid,nodev "$root"
chroot_bin=$(command -v chroot)
exec env -i "$chroot_bin" "$root" /runtime/bin/python -I -S -c "$bootstrap"
"""

_RESTRICT = r"""
import ctypes, errno, os, resource, sys
libc = ctypes.CDLL(None, use_errno=True)
sec = ctypes.CDLL('/usr/lib64/libseccomp.so.2', use_errno=True)
sec.seccomp_init.argtypes = [ctypes.c_uint32]
sec.seccomp_init.restype = ctypes.c_void_p
sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
sec.seccomp_load.argtypes = [ctypes.c_void_p]
sec.seccomp_release.argtypes = [ctypes.c_void_p]
if os.getpid() != 1 or os.environ:
    raise RuntimeError('Namespace or clean-environment setup failed')
if libc.prctl(38, 1, 0, 0, 0) != 0:
    raise RuntimeError('Cannot enforce no-new-privileges')
for capability in range(64):
    if libc.prctl(24, capability, 0, 0, 0) != 0 and ctypes.get_errno() != errno.EINVAL:
        raise RuntimeError('Cannot drop bounding capabilities')
class Header(ctypes.Structure):
    _fields_ = [('version', ctypes.c_uint32), ('pid', ctypes.c_int)]
class Data(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ('effective', 'permitted', 'inheritable')]
if libc.capset(ctypes.byref(Header(0x20080522, 0)), ctypes.byref((Data * 2)())) != 0:
    raise RuntimeError('Cannot drop capabilities')
ctx = sec.seccomp_init(0x7fff0000)
if not ctx:
    raise RuntimeError('Cannot allocate seccomp filter')
for name in (
    'fork', 'vfork', 'clone', 'clone3', 'execve', 'execveat', 'socket', 'socketpair',
    'mount', 'umount2', 'unshare', 'setns', 'pivot_root', 'chroot', 'ptrace',
    'process_vm_readv', 'process_vm_writev', 'bpf', 'perf_event_open', 'keyctl',
    'add_key', 'request_key', 'open_by_handle_at', 'io_uring_setup',
    'io_uring_enter', 'io_uring_register', 'reboot', 'kexec_load',
    'memfd_create', 'shmget', 'shmat', 'msgget', 'semget', 'mq_open', 'userfaultfd',
):
    number = sec.seccomp_syscall_resolve_name(name.encode())
    if number < 0 or sec.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, number, 0) != 0:
        raise RuntimeError('Cannot install required seccomp rule: ' + name)
if sec.seccomp_load(ctx) != 0:
    raise RuntimeError('Cannot enforce seccomp')
sec.seccomp_release(ctx)
for kind, value in (
    (resource.RLIMIT_AS, MEMORY_BYTES), (resource.RLIMIT_CPU, CPU_SECONDS),
    (resource.RLIMIT_FSIZE, FILE_BYTES), (resource.RLIMIT_CORE, 0),
    (resource.RLIMIT_NOFILE, 32),
):
    resource.setrlimit(kind, (value, value))
os.chdir('/tmp')
"""


def _default_system_lib() -> str:
    candidates = [Path("/usr/lib64")]
    multiarch = sysconfig.get_config_var("MULTIARCH")
    if isinstance(multiarch, str) and re.fullmatch(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)+", multiarch):
        candidates.extend((Path("/usr/lib") / multiarch, Path("/lib") / multiarch))
    for directory in candidates:
        if (directory / "libseccomp.so.2").is_file():
            return str(directory)
    raise RuntimeError("Cannot locate libseccomp in standard library roots; configure system_lib")


@dataclass(frozen=True)
class NamespaceProgramConfig:
    runtime: str
    system_lib: str | None = None
    memory_mb: int = 256
    tmpfs_mb: int = 32
    file_mb: int = 8
    cpu_seconds: int = 10
    timeout_seconds: float = 30
    output_bytes: int = 65536

    def __post_init__(self):
        for name in ("runtime", "system_lib"):
            value = getattr(self, name)
            if name == "system_lib" and value is None:
                continue
            if (
                not isinstance(value, str)
                or not Path(value).is_absolute()
                or str(Path(value)) != value
                or ".." in Path(value).parts
                or Path(value).resolve() == Path("/")
            ):
                raise ValueError(f"{name} must be an explicit absolute software directory")
        for name in ("memory_mb", "tmpfs_mb", "file_mb", "cpu_seconds", "output_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite")


class NamespacePythonRunner:
    def __init__(self, config: NamespaceProgramConfig):
        self.config = (
            replace(config, system_lib=_default_system_lib())
            if config.system_lib is None
            else config
        )
        self._software_digest = None
        self._software_signature = None

    def _inventory(self):
        runtime_lib = Path(self.config.runtime) / "lib"
        masked = set(runtime_lib.glob("python*/site-packages"))
        roots = (
            Path(self.config.runtime) / "bin/python",
            (Path(self.config.runtime) / "bin/python").resolve(),
            Path(self.config.runtime) / "lib",
            Path(self.config.system_lib),
        )
        files = []
        for root in roots:
            if not root.exists():
                raise ValueError("Configured namespace runtime is incomplete")
            if root.is_dir():
                for directory, subdirs, names in os.walk(root):
                    subdirs[:] = sorted(d for d in subdirs if Path(directory) / d not in masked)
                    files.extend(Path(directory) / name for name in sorted(names))
                    files.extend(
                        Path(directory) / d for d in subdirs if (Path(directory) / d).is_symlink()
                    )
            else:
                files.append(root)
        signature = []
        for path in files:
            status = path.lstat()
            if not (stat.S_ISREG(status.st_mode) or stat.S_ISLNK(status.st_mode)):
                raise ValueError("Runtime inventory contains a non-software special file")
            signature.append(
                (
                    str(path),
                    status.st_size,
                    status.st_mtime_ns,
                    status.st_ctime_ns,
                    status.st_ino,
                    status.st_mode,
                )
            )
        return files, signature

    def _verify_software(self):
        files, signature = self._inventory()
        if self._software_signature is not None:
            if signature != self._software_signature:
                raise RuntimeError("Namespace software changed after identity was recorded")
        # Metadata alone can miss a same-size write within one filesystem tick.
        digest = hashlib.sha256()
        for path in files:
            content_digest = hashlib.sha256()
            if path.is_symlink():
                content_digest.update(os.readlink(path).encode())
            else:
                with path.open("rb") as stream:
                    while block := stream.read(1024 * 1024):
                        content_digest.update(block)
            digest.update(json.dumps([str(path), content_digest.hexdigest()]).encode())
        if self._inventory()[1] != signature:
            raise RuntimeError("Namespace software changed during fingerprinting")
        if self._software_digest is not None and digest.hexdigest() != self._software_digest:
            raise RuntimeError("Namespace software changed after identity was recorded")
        self._software_signature = signature
        self._software_digest = digest.hexdigest()

    @property
    def identity(self):
        self._verify_software()
        return {
            "schema": "alphahebe.namespace-python.v1",
            "config": asdict(self.config),
            "bootstrap_sha256": hashlib.sha256(
                (_MOUNT + _RESTRICT + _FUNCTION_RUNNER).encode()
            ).hexdigest(),
            "execution": "single-process-standard-library-only",
            "software_sha256": self._software_digest,
        }

    def run(self, source, *, function, owner=None):
        if not isinstance(source, str) or len(source.encode()) > 1024 * 1024:
            raise ValueError("Source must be bounded text")
        if not isinstance(function, str) or not function.isidentifier() or function.startswith("_"):
            raise ValueError("Function must be a public identifier")
        for path in (
            Path(self.config.runtime) / "bin/python",
            Path(self.config.runtime) / "lib",
            Path(self.config.system_lib) / "libseccomp.so.2",
        ):
            if not path.exists():
                raise ValueError("Configured namespace runtime is incomplete")
        self._verify_software()
        bootstrap = (
            f"MEMORY_BYTES={self.config.memory_mb * 1024 * 1024}\n"
            f"CPU_SECONDS={self.config.cpu_seconds}\n"
            f"FILE_BYTES={self.config.file_mb * 1024 * 1024}\n" + _RESTRICT + _FUNCTION_RUNNER
        )
        payload = json.dumps({"source": source, "function": function}, allow_nan=False).encode()
        started = time.monotonic()
        execution_id = "namespace-" + uuid.uuid4().hex
        # Only the empty mountpoint exists on the host. All candidate files live
        # on private tmpfs mounts and disappear with the PID/mount namespace.
        with tempfile.TemporaryDirectory(prefix="hebe-namespace-") as root:
            command = [
                "setpriv",
                "--pdeathsig",
                "KILL",
                "unshare",
                "--user",
                "--map-root-user",
                "--mount",
                "--pid",
                "--fork",
                "--net",
                "--ipc",
                "--uts",
                "--kill-child",
                "bash",
                "-c",
                _MOUNT,
                "hebe-namespace",
                root,
                self.config.runtime,
                self.config.system_lib,
                str(self.config.tmpfs_mb),
                bootstrap,
            ]
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8"},
                start_new_session=True,
                close_fds=True,
            )
            value, error = None, None
            try:
                output, stderr = _exchange(
                    process, payload, self.config.timeout_seconds, self.config.output_bytes
                )
                if process.returncode:
                    raise RuntimeError(
                        "Namespace setup or candidate execution failed: "
                        + stderr.decode(errors="replace")[-2000:]
                    )
                value = _json_value(output)
            except _CandidateLimit as exc:
                error = str(exc)
            except subprocess.TimeoutExpired:
                error = "Namespace candidate exceeded wall-time limit"
            except (ValueError, RecursionError):
                error = "Namespace candidate returned invalid JSON"
            finally:
                # Kill the whole launcher group even after an attach/output error;
                # PID namespace init death also kills descendants at kernel level.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=10)
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
        self._verify_software()
        return ContainerProgramResult(
            value, error, execution_id, self._software_digest, time.monotonic() - started
        )

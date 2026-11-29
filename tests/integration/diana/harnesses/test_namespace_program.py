"""Opt-in real namespace checks using public, constructed candidate programs."""

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from alphahebe.integrations.diana.harnesses.container_source import DockerSourceRunner
from tests.fixtures.legacy_examples.integrations._service_source_demo import namespace_program
from tests.fixtures.legacy_examples.integrations._service_source_demo.namespace_program import (
    NamespaceProgramConfig,
    NamespacePythonRunner,
)
from tests.fixtures.legacy_examples.integrations._service_source_demo.service_source import (
    HostService,
    ServiceSourceRunner,
)


@pytest.fixture
def runner():
    runtime = os.environ.get("ALPHAHEBE_NAMESPACE_RUNTIME")
    if not runtime:
        pytest.skip("Requires explicitly authorized Linux namespace runtime")
    return NamespacePythonRunner(NamespaceProgramConfig(runtime, cpu_seconds=2, timeout_seconds=5))


def test_namespace_denies_host_files_network_processes_and_runtime_writes(runner):
    result = runner.run(
        """
import errno, os, socket
def denied(fn):
    try: fn()
    except OSError as exc: return exc.errno in (errno.EPERM, errno.ENOENT, errno.EROFS)
    return False
def run():
    return {
        'pid_one': os.getpid() == 1,
        'no_environment': not os.environ,
        'no_host_home': not os.path.exists('/data/home'),
        'no_host_proc': not os.path.exists('/proc'),
        'no_network': denied(socket.socket),
        'no_fork': denied(os.fork),
        'no_chroot': denied(lambda: os.chroot('/')),
        'readonly_runtime': denied(lambda: os.open(
            '/runtime/lib/probe', os.O_CREAT | os.O_WRONLY, 0o600)),
        'no_exec': denied(lambda: os.execve('/runtime/bin/python', ['python', '-V'], {})),
    }
""",
        function="run",
    )
    assert result.candidate_error is None
    assert all(result.value.values()), result.value


def test_candidate_failure_is_not_success(runner):
    with pytest.raises(RuntimeError, match="execution failed"):
        runner.run("def run(): raise RuntimeError('synthetic failure')", function="run")


def test_source_service_composition_executes_real_changed_workflow(runner):
    calls = []

    def model(payload, **kwargs):
        calls.append(payload)
        return payload + 1

    source = ServiceSourceRunner(
        DockerSourceRunner(runner), {"model": HostService({"fixture": True}, model)}
    )
    files = {"main.py": "from hebe_services import call\ndef run(x): return call('model', x)\n"}
    result = source.run(files, entrypoint="main.py", function="run", public_input=2)
    assert result.value == 3 and calls == [2]
    files["main.py"] = files["main.py"].replace("call('model', x)", "call('model', x * 3)")
    result = source.run(files, entrypoint="main.py", function="run", public_input=2)
    assert result.value == 7 and calls == [2, 6]


@pytest.mark.parametrize(
    "field,value", [("memory_mb", True), ("timeout_seconds", float("nan")), ("runtime", "/")]
)
def test_invalid_configuration_fails_early(field, value):
    with pytest.raises(ValueError):
        NamespaceProgramConfig(**{"runtime": "/authorized/runtime", field: value})


@pytest.mark.parametrize("root", ["/usr/lib/x86_64-linux-gnu", "/lib/x86_64-linux-gnu"])
def test_default_library_discovery_handles_loader_only_lib64(monkeypatch, root):
    # The captured Ubuntu layout has only ld-linux in /usr/lib64.
    existing = {"/usr/lib64/ld-linux-x86-64.so.2", root + "/libseccomp.so.2"}
    monkeypatch.setattr(namespace_program.sysconfig, "get_config_var", lambda _: "x86_64-linux-gnu")
    monkeypatch.setattr(Path, "is_file", lambda path: str(path) in existing)
    runner = NamespacePythonRunner(NamespaceProgramConfig("/authorized/runtime"))
    assert runner.config.system_lib == root


def test_default_library_discovery_preserves_complete_lib64(monkeypatch):
    monkeypatch.setattr(namespace_program.sysconfig, "get_config_var", lambda _: "x86_64-linux-gnu")
    monkeypatch.setattr(Path, "is_file", lambda path: path.name == "libseccomp.so.2")
    assert NamespacePythonRunner(
        NamespaceProgramConfig("/authorized/runtime")
    ).config.system_lib == ("/usr/lib64")


@pytest.mark.parametrize("multiarch", ["x86_64-linux-gnu", "../../private", None])
def test_default_library_discovery_fails_closed_without_seccomp(monkeypatch, multiarch):
    checked = []
    monkeypatch.setattr(namespace_program.sysconfig, "get_config_var", lambda _: multiarch)

    def loader_only(path):
        checked.append(str(path))
        return path.name == "ld-linux-x86-64.so.2"

    monkeypatch.setattr(Path, "is_file", loader_only)
    with pytest.raises(RuntimeError, match="configure system_lib"):
        NamespacePythonRunner(NamespaceProgramConfig("/authorized/runtime"))
    assert all(".." not in Path(path).parts for path in checked)
    assert not any("private" in path for path in checked)


def test_explicit_library_root_is_never_replaced(monkeypatch):
    def forbidden():
        pytest.fail("Explicit runtime configuration must not perform discovery")

    monkeypatch.setattr(namespace_program, "_default_system_lib", forbidden)
    config = NamespaceProgramConfig("/authorized/runtime", "/authorized/library")
    assert NamespacePythonRunner(config).config is config


def test_resolved_library_root_is_bound_into_identity(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "lib").mkdir()
    (runtime / "bin/python").write_bytes(b"constructed interpreter")
    library = tmp_path / "library"
    library.mkdir()
    (library / "libseccomp.so.2").write_bytes(b"constructed library")
    monkeypatch.setattr(namespace_program, "_default_system_lib", lambda: str(library))
    runner = NamespacePythonRunner(NamespaceProgramConfig(str(runtime)))
    assert runner.identity["config"]["system_lib"] == str(library)
    (library / "libseccomp.so.2").write_bytes(b"changed library")
    with pytest.raises(RuntimeError, match="software changed"):
        _ = runner.identity


def test_mount_script_exposes_same_readonly_library_at_loader_aliases(tmp_path):
    """Execute shell layout with captured mount commands; not a kernel acceptance."""
    tools = tmp_path / "tools"
    tools.mkdir()
    log = tmp_path / "commands.jsonl"
    for name in ("mount", "chroot"):
        executable = tools / name
        executable.write_text(
            "#!/bin/sh\nexec "
            + shlex.quote(sys.executable)
            + " -I -c "
            + shlex.quote(
                "import json,sys\n"
                f"with open({str(log)!r}, 'a') as stream: "
                "stream.write(json.dumps(sys.argv[1:])+'\\n')"
            )
            + " "
            + shlex.quote(name)
            + ' "$@"\n'
        )
        executable.chmod(0o700)
    root = tmp_path / "root"
    root.mkdir()
    runtime = tmp_path / "authorized runtime"
    library = tmp_path / "authorized library"
    subprocess.run(
        [
            "/bin/bash",
            "-c",
            namespace_program._MOUNT,
            "layout-regression",
            str(root),
            str(runtime),
            str(library),
            "32",
            "constructed bootstrap",
        ],
        env={"PATH": str(tools) + os.pathsep + os.defpath},
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert (root / "lib").resolve() == (root / "lib64").resolve() == root / "usr/lib64"
    commands = [json.loads(line) for line in log.read_text().splitlines()]
    library_mount = ["mount", "--bind", str(library), str(root / "usr/lib64")]
    readonly_mount = ["mount", "-o", "remount,bind,ro,nosuid,nodev", str(root / "usr/lib64")]
    assert library_mount in commands and readonly_mount in commands
    assert commands.index(library_mount) < commands.index(readonly_mount) < len(commands) - 1
    assert commands[-1] == [
        "chroot",
        str(root),
        "/runtime/bin/python",
        "-I",
        "-S",
        "-c",
        "constructed bootstrap",
    ]
    assert ["mount", "-o", "remount,bind,ro,nosuid,nodev", str(root)] in commands


@pytest.mark.parametrize("unchanged_metadata", [False, True])
def test_runtime_identity_detects_changed_software(tmp_path, monkeypatch, unchanged_metadata):
    runtime = tmp_path / "runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "lib").mkdir()
    (runtime / "bin/python").write_bytes(b"synthetic runtime")
    library = runtime / "lib/module.py"
    library.write_text("version = 1")
    system_lib = tmp_path / "system_lib"
    system_lib.mkdir()
    runner = NamespacePythonRunner(NamespaceProgramConfig(str(runtime), str(system_lib)))
    assert len(runner.identity["software_sha256"]) == 64
    if unchanged_metadata:
        # Simulate coarse filesystem timestamps without relying on clock timing.
        inventory = runner._inventory()
        monkeypatch.setattr(runner, "_inventory", lambda: inventory)
    library.write_text("version = 2")
    with pytest.raises(RuntimeError, match="software changed"):
        _ = runner.identity


def test_memory_and_file_limits_are_enforced(runner):
    result = runner.run(
        """
import errno, signal
def run():
    checks = {}
    try: bytearray(1024 * 1024 * 1024)
    except MemoryError: checks['memory'] = True
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        with open('/tmp/large', 'wb') as stream:
            for _ in range(200): stream.write(b'x' * 65536)
    except OSError as exc: checks['file'] = exc.errno == errno.EFBIG
    return checks
""",
        function="run",
    )
    assert result.value == {"memory": True, "file": True}


@pytest.mark.parametrize("body", ["import time; time.sleep(30)", "print('x' * 100000)"])
def test_wall_time_and_output_limits_return_failure(runner, body):
    result = runner.run("def run():\n    " + body, function="run")
    assert result.value is None and result.candidate_error


def test_cpu_hard_limit_terminates_busy_candidate(runner):
    with pytest.raises(RuntimeError, match="execution failed"):
        runner.run("def run():\n    while True: pass", function="run")


def test_killing_owner_terminates_namespace_processes(runner, tmp_path):
    def children_of(pid):
        # /proc/PID/task/TID/children requires CONFIG_CHECKPOINT_RESTORE;
        # ordinary stat parent IDs also work on kernels without that option.
        children = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text().rpartition(")")[2].split()
                if int(fields[1]) == pid:
                    children.append(int(entry.name))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
        return children

    code = (
        "from tests.fixtures.legacy_examples.integrations._service_source_demo."
        "namespace_program import "
        "NamespaceProgramConfig, NamespacePythonRunner; "
        f"runner=NamespacePythonRunner(NamespaceProgramConfig({runner.config.runtime!r}, "
        "timeout_seconds=60)); "
        "runner.run('import time\\ndef run(): time.sleep(60)', function='run')"
    )
    owner = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[4],
        env={**os.environ, "TMPDIR": str(tmp_path)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    sandbox_pid = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if owner.poll() is not None:
                pytest.fail("Owner failed before cancellation: " + owner.stderr.read().decode())
            children = children_of(owner.pid)
            for launcher in children:
                for child in children_of(launcher):
                    cmd = Path(f"/proc/{child}/cmdline")
                    if cmd.exists() and b"/runtime/bin/python" in cmd.read_bytes():
                        sandbox_pid = int(child)
            if sandbox_pid:
                break
            time.sleep(0.05)
        assert sandbox_pid, "Sandbox did not reach actual candidate execution"
        owner.kill()
        owner.wait(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = Path(f"/proc/{sandbox_pid}/stat")
            if not state.exists() or state.read_text().split()[2] == "Z":
                break
            time.sleep(0.05)
        else:
            pytest.fail("Candidate remained alive after owner death")
    finally:
        if owner.poll() is None:
            owner.kill()
        owner.wait(timeout=5)
        owner.stdout.close()
        owner.stderr.close()

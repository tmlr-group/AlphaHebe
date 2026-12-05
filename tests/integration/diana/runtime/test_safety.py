"""Negative identity and process-lifetime regressions (no model service calls)."""

import json
import os
import subprocess
import sys
import time
from importlib.resources import files
from types import SimpleNamespace

import pytest
from alphacore.execution.owned_process import ProcessGroupCleanupError

from alphahebe.artifacts import ArtifactPayload
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.runtime.provenance import plugin_identity, verify_runtime
from alphahebe.integrations.diana.runtime.replay import replay_execution
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.runs import RunRepository


def envelope(**kwargs):
    return EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {"problems": [{"id": "one", "problem": "Q", "answer": "private"}]},
        },
        **kwargs,
    )


def test_credential_injection_cannot_override_artifact_configuration():
    with pytest.raises(ValueError, match="only inject credential fields"):
        envelope(credential_env={"system_prompt": "PRIVATE_PROMPT"})


def test_plugin_code_identity_tracks_sibling_changes(tmp_path, monkeypatch):
    root = tmp_path / "constructed_plugin"
    root.mkdir()
    (root / "__init__.py").write_text("")
    sibling = root / "implementation.py"
    sibling.write_text("answer = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = plugin_identity(("constructed_plugin.implementation",))
    sibling.write_text("answer = 2\n")
    assert plugin_identity(("constructed_plugin.implementation",)) != before
    with pytest.raises(ValueError, match="module names"):
        plugin_identity(("../private",))


def test_worker_refuses_changed_implementation_before_native_execution(monkeypatch):
    from alphahebe.integrations.diana.runtime import worker

    monkeypatch.setattr(worker, "verify_runtime", lambda **_: {})
    with pytest.raises(RuntimeError, match="implementation changed"):
        worker.run_request({"implementation": {"code_digest": "obsolete"}})


def test_packaged_diana_pin_matches_the_independent_trusted_anchor():
    resources = files("alphahebe.integrations.diana")
    from alphahebe.integrations.diana.runtime.provenance import ACTIVE_APPROVAL

    approval = json.loads(resources.joinpath(ACTIVE_APPROVAL).read_text())
    pin, anchor = approval["pin"], approval["anchor"]
    assert pin["repository"] == "https://github.com/tmlr-group/AlphaDiana.git"
    assert len(pin["commit"]) == 40 and int(pin["commit"], 16) > 0
    assert anchor["commit"] == pin["commit"]
    assert anchor["source_files"] and anchor["wheel_files"]


def test_missing_or_unpinned_diana_installation_fails_closed(monkeypatch, tmp_path):
    import alphahebe.integrations.diana.runtime.provenance as provenance

    real_find_spec = provenance.importlib.util.find_spec
    monkeypatch.setattr(
        provenance.importlib.util,
        "find_spec",
        lambda name: None if name == "alphadiana" else real_find_spec(name),
    )
    with pytest.raises(RuntimeError, match="Install the pinned"):
        verify_runtime()
    root = tmp_path / "wrong-runtime"
    root.mkdir()
    (root / ".git").mkdir()

    def selected_spec(name, *args, **kwargs):
        if name == "alphadiana":
            return SimpleNamespace(origin=str(root / "alphadiana/__init__.py"))
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(provenance.importlib.util, "find_spec", selected_spec)
    monkeypatch.setattr(
        provenance,
        "measure_package",
        lambda *_: {"install_kind": "source", "revision": "0" * 40},
    )
    with pytest.raises(RuntimeError, match="does not match"):
        verify_runtime()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifetime contract")
@pytest.mark.parametrize("mode", ["timeout", "normal-exit"])
@pytest.mark.parametrize("harness", ["direct_llm", "hebe_opencode"])
def test_owned_worker_group_cleans_descendants_on_all_exit_paths(
    tmp_path, monkeypatch, mode, harness
):
    from alphahebe.integrations.diana.models import opencode_worker

    cleaned = []
    monkeypatch.setattr(opencode_worker, "cleanup_worker", cleaned.append)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("UNAUTHORIZED_TEST_SECRET", "not-for-worker")
    executor = DianaExecutor(tmp_path / "private", envelope(timeout_seconds=2))
    pid_file = tmp_path / "owned-child.pid"
    script = (
        "import subprocess,sys,time,pathlib; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(child.pid)); "
        + ("time.sleep(60)" if mode == "timeout" else "sys.exit(0)")
    )
    actual_popen = subprocess.Popen

    def spawn(args, *positional, **options):
        if "alphahebe.integrations.diana.runtime.worker" in args:
            assert options["env"]["CUDA_VISIBLE_DEVICES"] == "3"
            assert "UNAUTHORIZED_TEST_SECRET" not in options["env"]
            args = [sys.executable, "-c", script]
        return actual_popen(args, *positional, **options)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    result = executor.execute(
        DianaAgentConfigCodec().dump(
            {
                "name": harness,
                "version": "fixture",
                "config": {},
            }
        ),
        candidate_id="candidate",
    )
    assert result.status == "failed"
    assert len(cleaned) == (1 if harness == "hebe_opencode" else 0), result.error
    assert "private" not in result.error.replace("private run", "")
    assert not list((tmp_path / "private").rglob("request.json"))
    assert pid_file.exists(), "The owned descendant was not started; cleanup was not exercised"
    pid = int(pid_file.read_text())
    # SIGKILL delivery to another process is asynchronous. Wait briefly for
    # termination, while accepting a zombie until its OS reaper collects it.
    deadline = time.monotonic() + 2
    while True:
        observed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True
        )
        state = observed.stdout.strip()
        if not state or state.startswith("Z") or time.monotonic() >= deadline:
            break
        time.sleep(0.02)
    assert not state or state.startswith("Z"), state


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifetime contract")
def test_container_cleanup_is_attempted_when_process_group_cleanup_fails(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.models import opencode_worker
    from alphahebe.integrations.diana.runtime import execution

    executor = DianaExecutor(tmp_path / "private", envelope())
    cleaned = []
    observed = []
    monkeypatch.setattr(opencode_worker, "cleanup_worker", cleaned.append)

    def denied(command, **kwargs):
        assert kwargs["terminate_grace"] == 0
        kwargs["on_spawn"](123)
        assert (kwargs["cwd"] / "execution.json").is_file()
        observed.append(kwargs["cwd"])
        raise ProcessGroupCleanupError("process cleanup denied")

    monkeypatch.setattr(execution, "run_process_group", denied)
    result = executor.execute(
        DianaAgentConfigCodec().dump({"name": "hebe_opencode", "version": "1", "config": {}}),
        candidate_id="candidate",
    )
    assert result.status == "failed" and "(ProcessGroupCleanupError)" in result.error
    assert len(observed) == 1 and cleaned == observed
    assert not list(executor.root.rglob("request.json"))


def history(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("unit", {})
    attempt = repository.record_attempt(
        run_id="unit",
        method_id="fixture",
        status="proposed",
        idempotency_key="attempt",
    )
    version = repository.commit_artifact(
        run_id="unit",
        attempt_id=attempt.attempt_id,
        payload=ArtifactPayload(b"fixture", "prompt", "fixture", "text/plain", "v1", "text", "1"),
        idempotency_key="version",
    )
    original = repository.begin_execution(
        run_id="unit",
        artifact_version_id=version.version_id,
        envelope={"identity": "fixed", "authority": "promotion", "candidate_id": "candidate"},
        idempotency_key="original",
    )
    repository.finish_execution(
        original.execution_id,
        status="complete",
        trajectory_refs=("dataset://sha256/" + "a" * 64,),
    )
    return repository, version, repository.get_execution(original.execution_id)


def test_replay_identity_drift_is_rejected_before_creating_execution(tmp_path):
    repository, _, original = history(tmp_path)
    with pytest.raises(ValueError, match="identity differs"):
        replay_execution(
            repository,
            original.execution_id,
            SimpleNamespace(identity={"identity": "changed"}),
            idempotency_key="replay",
        )
    assert len(repository.list_executions("unit")) == 1


def test_replay_dataset_drift_fails_without_rewriting_original(tmp_path):
    repository, version, original = history(tmp_path)
    old_record = json.dumps(original.envelope, default=dict)
    executor = SimpleNamespace(
        identity={"identity": "fixed"},
        execute=lambda *_, **__: ExecutionEvidence(
            "candidate",
            "complete",
            artifact_digest=version.artifact_digest,
            score=1,
            trajectory_refs=("dataset://sha256/" + "b" * 64,),
        ),
    )
    with pytest.raises(ValueError, match="dataset differs"):
        replay_execution(repository, original.execution_id, executor, idempotency_key="replay")
    assert repository.get_execution(original.execution_id) == original
    assert json.dumps(original.envelope, default=dict) == old_record
    assert repository.list_executions("unit")[-1].status == "failed"

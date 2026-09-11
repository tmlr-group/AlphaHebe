"""Real native harness optimization, protected promotion and source-free replay."""

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.harness_source import HarnessSourceDianaExecutor
from alphahebe.integrations.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceWorkspaceMaterializer,
)
from alphahebe.runs import RunRepository

IMAGE = os.environ.get("ALPHADIANA_NATIVE_IMAGE")
FAKE_IMAGE = "sha256:" + "a" * 64


def envelope():
    return EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {"problems": [{"id": "one", "problem": "Q", "answer": "A"}]},
        }
    )


def agent():
    return {
        "name": "pi",
        "version": "v1",
        "config": {"image": FAKE_IMAGE, "model": "v1", "api_base": "http://fixture.invalid/v1"},
    }


@pytest.mark.parametrize("entry", ["../entry.ts", "/entry.ts", "entry.py", "./entry.ts"])
def test_source_entry_cannot_escape_or_select_host_code(tmp_path, entry):
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector("entry.ts", "replace_file")}))
    )
    with pytest.raises(ValueError):
        HarnessSourceDianaExecutor(
            tmp_path, envelope(), materializer=materializer, agent=agent(), entrypoint=entry
        )


@pytest.mark.parametrize("path", ["package.json", "package-lock.json", "node_modules/hidden.ts"])
def test_native_mutation_policy_cannot_change_dependencies(tmp_path, path):
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector(path, "replace_file")}))
    )
    with pytest.raises(ValueError, match="allowlisted JS/TS"):
        HarnessSourceDianaExecutor(
            tmp_path, envelope(), materializer=materializer, agent=agent(), entrypoint="entry.ts"
        )


def load_demo():
    script = Path(__file__).parents[3] / "examples/native_harness.py"
    spec = importlib.util.spec_from_file_location("native_demo", script)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE for real Podman integration")
@pytest.mark.parametrize("name", ["pi", "deepseek_harness"])
@pytest.mark.parametrize("kind", ["source", "config"])
def test_real_optimization_and_fresh_process_replay(tmp_path, name, kind):
    demo = load_demo()
    output = tmp_path / "demo"
    with demo.fixture_server() as (endpoint, requests):
        summary = demo.run(output, agent=name, kind=kind, image=IMAGE, api_base=endpoint)
        assert summary["score"] == 1 and summary["trial_count"] == 1
        repo = RunRepository(output / "history")
        assert len(repo.list_versions(summary["run_id"])) == 3
        assert len(repo.list_executions(summary["run_id"])) == 3
        assert len(repo.list_promotions(summary["run_id"])) == 1
        original = repo.get_execution(summary["selected_execution"])
        if kind == "source":
            assert original.envelope["source_executor"] == "native_harness"
            assert "candidate_root" not in str(original.envelope)
            from alphahebe.integrations.diana.replay import replay_execution

            options = dict(original.envelope["source_policy"])
            options["allowed_selectors"] = frozenset(
                SourceSelector(**item) for item in options["allowed_selectors"]
            )
            for field in ("protected_patterns", "secret_patterns"):
                options[field] = tuple(options[field])
            materializer = SourceWorkspaceMaterializer(
                original.envelope["source_revision"], SourceMutationPolicy(**options)
            )
            changed_agent = copy.deepcopy(original.envelope["source_agent"])
            changed_agent["config"]["image"] = FAKE_IMAGE
            evaluation = EvaluationEnvelope(
                **json.loads((output / "private/promotion.json").read_text())
            )
            changed_executor = HarnessSourceDianaExecutor(
                output / "private/changed-image",
                evaluation,
                materializer=materializer,
                agent=changed_agent,
                entrypoint=original.envelope["source_entrypoint"],
            )
            with pytest.raises(ValueError, match="identity differs"):
                replay_execution(
                    repo, original.execution_id, changed_executor, idempotency_key="image-drift"
                )
        # The demo already removed its source checkout. Replay runs independently.
        command = [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.replay",
            str(repo.root),
            summary["selected_execution"],
            str(output / "private/promotion.json"),
            "--output",
            str(output / "private/replay"),
            "--key",
            "native-replay",
        ]
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=150)
        assert result.returncode == 0, result.stderr
        replay = json.loads(result.stdout)
        assert replay["status"] == "complete"
        assert replay["artifact_version_id"] == summary["selected_version"]
        assert replay["replay_of_execution_id"] == summary["selected_execution"]
        assert replay["protected_evidence_ref"] is None
        assert replay["envelope"]["authority"] == "promotion"
        assert any(
            "TOOL_RAN" in str(m.get("content"))
            for r in requests
            for m in r["messages"]
            if m.get("role") == "tool"
        )
        # Existing keys never duplicate executions.
        repeated = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert repeated.returncode != 0 and "key already exists" in repeated.stderr
        private = output / "private/promotion.json"
        changed = json.loads(private.read_text())
        changed["configuration"]["benchmark_config"]["problems"][0]["answer"] = "changed"
        private.write_text(json.dumps(changed))
        command[-1] = "changed-evaluation"
        rejected = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=30)
        assert rejected.returncode != 0 and "identity differs" in rejected.stderr
        assert len(repo.list_executions(summary["run_id"])) == 4


@pytest.mark.parametrize(
    "field,value",
    [("image", "sha256:" + "b" * 64), ("api_base", "http://other/v1"), ("model", "other")],
)
def test_native_configuration_cannot_allowlist_runtime_changes(field, value):
    import copy

    from alphahebe.integrations.diana.artifacts import validate_configuration_candidate
    from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy

    parent = agent()
    changed = copy.deepcopy(parent)
    changed["config"][field] = value
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", field))}))
    with pytest.raises(PermissionError, match="bindings are immutable"):
        validate_configuration_candidate(parent, changed, policy)


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE for real worker cleanup")
def test_outer_worker_timeout_removes_an_observed_live_container(tmp_path, monkeypatch):
    import threading

    from alphadiana.engine.container_runtime.podman_cli import PodmanCLI

    from alphahebe.integrations.source import SourceTree

    revision = "c" * 40
    materializer = SourceWorkspaceMaterializer(
        revision, SourceMutationPolicy(frozenset({SourceSelector("entry.ts", "replace_file")}))
    )
    payload = materializer.dump(
        SourceTree(
            revision,
            {
                "entry.ts": (
                    b'export default function(pi) {pi.on("session_start", async () => {'
                    b"await new Promise(resolve => setTimeout(resolve, 600000));});}"
                )
            },
        )
    )
    settings = agent()
    settings["config"].update(image=IMAGE, timeout=90)
    private = tmp_path / "private"
    bound = envelope()
    from dataclasses import replace

    executor = HarnessSourceDianaExecutor(
        private,
        replace(bound, timeout_seconds=240),
        materializer=materializer,
        agent=settings,
        entrypoint="entry.ts",
    )
    seen, stop = threading.Event(), threading.Event()

    def watch():
        while not stop.wait(0.2):
            for destination in private.iterdir():
                if len(destination.name) == 32 and PodmanCLI().list_ids(
                    labels={"alphadiana.execution": destination.name}
                ):
                    seen.set()
                    return

    original_wait = subprocess.Popen.wait

    def expire_after_container_exists(process, timeout=None):
        if (
            timeout is not None
            and 0 < timeout <= 240
            and isinstance(process.args, list)
            and "alphahebe.integrations.diana.worker" in process.args
        ):
            # Exercise the actual parent timeout cleanup, without conflating a
            # slow cold import with the container-lifecycle behavior under test.
            assert seen.wait(180), "Worker never created an owned container"
            raise subprocess.TimeoutExpired(process.args, timeout)
        return original_wait(process, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", expire_after_container_exists)
    observer = threading.Thread(target=watch)
    observer.start()
    try:
        result = executor.execute(payload, candidate_id="timeout")
    finally:
        stop.set()
        observer.join(timeout=65)
    assert seen.is_set(), "Test must observe an actual container before killing its worker"
    assert result.status == "failed"
    for destination in private.iterdir():
        assert PodmanCLI().list_ids(labels={"alphadiana.execution": destination.name}) == []


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE for real task deadline")
@pytest.mark.parametrize("name", ["pi", "deepseek_harness"])
def test_task_deadline_remains_complete_zero_in_hebe(tmp_path, name):
    from alphahebe.integrations.diana.artifacts import DianaAgentConfigCodec
    from alphahebe.integrations.diana.execution import DianaExecutor

    material = {
        "name": name,
        "version": "deadline-regression",
        "config": {
            "image": IMAGE,
            "model": "fixture-v1",
            "api_base": "http://host.containers.internal:1/v1",
            # Deliberately less than container creation, distinct from the
            # outer worker timeout (which remains a failed execution).
            "timeout": 0.001,
        },
    }
    from dataclasses import replace

    executor = DianaExecutor(tmp_path / "private", replace(envelope(), timeout_seconds=240))
    result = executor.execute(DianaAgentConfigCodec().dump(material), candidate_id="deadline")
    assert result.status == "complete" and result.score == 0
    assert result.rewards == (0.0,) and result.successes == (False,)
    raw = json.loads(next((tmp_path / "private").glob("*/result.json")).read_text())
    assert raw["records"][0]["finish_reason"] == "timeout"
    assert raw["records"][0]["score_status"] == "valid_scored"
    assert raw["summary"]["failed"] == 0

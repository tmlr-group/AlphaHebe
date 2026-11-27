"""Real native harness optimization, protected promotion and source-free replay."""

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.runs import RunRepository

IMAGE = os.environ.get("ALPHADIANA_NATIVE_IMAGE")
FAKE_IMAGE = "sha256:" + "a" * 64


def test_methods_demo_loads_from_copied_examples(tmp_path):
    examples = Path(__file__).resolve().parents[4] / "examples"
    shutil.copytree(examples, tmp_path / "examples")
    result = subprocess.run(
        [sys.executable, "-m", "examples.text_opt_methods.methods_demo", "--help"],
        cwd=tmp_path,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--method {gepa,meta_harness}" in result.stdout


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


@pytest.mark.parametrize("name,executable", [("pi", "pi_bin"), ("deepseek_harness", "dsh_python")])
def test_source_binding_validates_the_selected_process_harness(tmp_path, name, executable):
    root = tmp_path / "processes"
    root.mkdir(mode=0o700)
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector("entry.ts", "replace_file")}))
    )
    material = {
        "name": name,
        "version": "v1",
        "config": {
            "runtime": "process",
            executable: sys.executable,
            "process_root": str(root),
            "model": "fixture",
            "api_base": "http://fixture.invalid/v1",
        },
    }
    if name == "deepseek_harness":
        material["config"]["shell_mode"] = "subprocess"

    def create():
        return HarnessSourceDianaExecutor(
            tmp_path / "private",
            envelope(),
            materializer=materializer,
            agent=material,
            entrypoint="entry.ts",
        )

    if sys.platform not in {"linux", "darwin"}:
        with pytest.raises(ValueError, match="requires Linux or a qualified native macOS host"):
            create()
        return
    executor = create()
    assert executor.agent["name"] == name
    assert executor.agent["config"][executable] == sys.executable


def test_deepseek_source_binding_rejects_pi_only_configuration(tmp_path):
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector("entry.ts", "replace_file")}))
    )
    material = agent()
    material["name"] = "deepseek_harness"
    material["config"]["context_window"] = 49152
    with pytest.raises(ValueError, match="context_window is supported only by Pi"):
        HarnessSourceDianaExecutor(
            tmp_path,
            envelope(),
            materializer=materializer,
            agent=material,
            entrypoint="entry.ts",
        )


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


def test_native_harness_accepts_allowlisted_prompt_workflow_and_tool_modules(tmp_path, monkeypatch):
    revision = "a" * 40
    source = {
        "entry.ts": b'import {prompt} from "./prompt.js";\n',
        "prompt.ts": b'export const prompt = "baseline";\n',
        "workflow.ts": b'export const stages = ["baseline"];\n',
        "tools.ts": b'export const tool = () => "baseline";\n',
        "package.json": b'{"name":"fixed-runtime"}\n',
    }
    allowed = {"prompt.ts", "workflow.ts", "tools.ts"}
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset(SourceSelector(name, "replace_file") for name in allowed)),
    )
    baseline = SourceTree(revision, source)
    proposal = SourceFileAdapter(materializer).files(baseline)
    assert list(proposal) == sorted(allowed)
    for name in allowed:
        proposal[name] = proposal[name].replace("baseline", "candidate")
    candidate = SourceFileAdapter(materializer).rebuild(baseline, proposal)
    assert candidate.files["entry.ts"] == baseline.files["entry.ts"]
    assert candidate.files["package.json"] == baseline.files["package.json"]

    executor = HarnessSourceDianaExecutor(
        tmp_path,
        envelope(),
        materializer=materializer,
        agent=agent(),
        entrypoint="entry.ts",
    )

    def inspect(_payload, material, *, candidate_id):
        assert candidate_id == "multi-module"
        root = Path(material["config"]["candidate_root"])
        assert all("candidate" in (root / name).read_text() for name in allowed)
        assert (root / "entry.ts").read_bytes() == source["entry.ts"]
        assert (root / "package.json").read_bytes() == source["package.json"]
        return "exported"

    monkeypatch.setattr(executor, "_execute_material", inspect)
    assert executor.execute(materializer.dump(candidate), candidate_id="multi-module") == "exported"


def load_demo():
    script = Path(__file__).parents[4] / "examples/integrations/native_harness.py"
    spec = importlib.util.spec_from_file_location("native_demo", script)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo


@pytest.fixture
def restrictive_umask():
    previous = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(previous)


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE for real Podman integration")
@pytest.mark.parametrize("name", ["pi", "deepseek_harness"])
@pytest.mark.parametrize("kind", ["source", "config"])
def test_real_optimization_and_fresh_process_replay(tmp_path, name, kind, restrictive_umask):
    demo = load_demo()
    output = tmp_path / "demo"
    from alphadiana.testing.native_model_fixture import model_server

    with model_server(
        final_finish_reason="length" if name == "pi" else "stop",
        reasoning_text="Check the observed marker.",
    ) as (
        endpoint,
        requests,
    ):
        summary = demo.run(output, agent=name, kind=kind, image=IMAGE, api_base=endpoint)
        assert summary["score"] == 1 and summary["trial_count"] == 1
        repo = RunRepository(output / "history")
        assert len(repo.list_versions(summary["run_id"])) == 3
        assert len(repo.list_executions(summary["run_id"])) == 3
        assert len(repo.list_promotions(summary["run_id"])) == 1
        original = repo.get_execution(summary["selected_execution"])
        assert original.cost["prompt_tokens"] == 20
        assert original.cost["completion_tokens"] == 8
        if name == "deepseek_harness":
            traces = list((output / "private").rglob("normalized_trace.json"))
            assert traces
            for path in traces:
                trace = json.loads(path.read_text())
                assert trace["reasoning_steps"][0]["content"] == "Check the observed marker."
                calls = [item for step in trace["steps"] for item in step.get("tool_calls", [])]
                results = [item for step in trace["steps"] for item in step.get("tool_results", [])]
                assert len(calls) == len(results) == 1
                assert calls[0]["id"] == results[0]["tool_use_id"]
                assert "TOOL_RAN" in results[0]["content"]
        if kind == "source":
            assert original.envelope["source_executor"] == "native_harness"
            assert "candidate_root" not in str(original.envelope)
            from alphahebe.integrations.diana.runtime.replay import replay_execution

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
            "alphahebe.integrations.diana.runtime.replay",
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

    from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
    from alphahebe.integrations.diana.runtime.artifacts import validate_configuration_candidate

    parent = agent()
    changed = copy.deepcopy(parent)
    changed["config"][field] = value
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", field))}))
    with pytest.raises(PermissionError, match="bindings are immutable"):
        validate_configuration_candidate(parent, changed, policy)


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE for real worker cleanup")
def test_outer_worker_timeout_removes_an_observed_live_container(tmp_path, monkeypatch):
    import threading

    from alphacore.execution.container_runtime.podman_cli import PodmanCLI

    from alphahebe.integrations.bindings.source import SourceTree
    from alphahebe.integrations.diana.runtime import execution as execution_module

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

    original_run = execution_module.run_process_group

    def expire_after_container_exists(args, **kwargs):
        timeout = kwargs["timeout"]
        assert timeout is not None and 0 < timeout <= 240
        assert "alphahebe.integrations.diana.runtime.worker" in args
        original_record = kwargs["on_spawn"]

        def expire(pid):
            original_record(pid)
            # Exercise the actual parent timeout cleanup, without conflating a
            # slow cold import with the container-lifecycle behavior under test.
            assert seen.wait(180), "Worker never created an owned container"
            raise subprocess.TimeoutExpired(args, timeout)

        return original_run(args, **{**kwargs, "on_spawn": expire})

    monkeypatch.setattr(execution_module, "run_process_group", expire_after_container_exists)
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
    from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
    from alphahebe.integrations.diana.runtime.execution import DianaExecutor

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


def test_export_preserves_source_modes_and_makes_nested_candidate_readable(
    tmp_path, monkeypatch, restrictive_umask
):
    demo = load_demo()
    source = tmp_path / "original"
    (source / "nested").mkdir(parents=True)
    entry = source / "nested/entry.ts"
    entry.write_text("export default function() {}")
    entry.chmod(0o700)
    demo.git(source, "init")
    demo.git(source, "add", ".")
    demo.git(
        source,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    revision = demo.git(source, "rev-parse", "HEAD")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({SourceSelector("nested/entry.ts", "replace_file")})),
    )
    tree = materializer.load(source)
    payload = materializer.dump(tree)
    executor = HarnessSourceDianaExecutor(
        tmp_path / "private",
        envelope(),
        materializer=materializer,
        agent=agent(),
        entrypoint="nested/entry.ts",
    )

    def inspect(payload, material, *, candidate_id):
        root = Path(material["config"]["candidate_root"])
        assert root.stat().st_mode & 0o777 == 0o755
        assert (root / "nested").stat().st_mode & 0o777 == 0o755
        assert (root / "nested/entry.ts").stat().st_mode & 0o777 == 0o755
        assert (root / "nested/entry.ts").read_bytes() == entry.read_bytes()
        return "inspected"

    monkeypatch.setattr(executor, "_execute_material", inspect)
    assert executor.execute(payload, candidate_id="fixture") == "inspected"
    assert source.stat().st_mode & 0o777 == 0o700
    assert entry.stat().st_mode & 0o777 == 0o700

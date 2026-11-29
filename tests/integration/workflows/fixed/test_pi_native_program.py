"""Pi/native program recipe wiring with constructed, model-free execution evidence.

The fixture catalog is a real clean pinned Git checkout with checked asset
digests. The execution boundary below is constructed; these are not ARC scores
or proof of provider/model availability.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("psutil")
pytest.importorskip("alphadiana.benchmarks.base")

from alphadiana.benchmarks.skydiscover.catalog import _tree_digest
from alphadiana.harness.native_program import NativeProgramConfig

from alphahebe._internal.json_file import digest
from alphahebe.integrations.pi import PiOptimizerSession
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.runs import RunRepository
from alphahebe.workflows.fixed import load_pipeline_config, parse_pipeline_config
from alphahebe.workflows.fixed.runtime import run_pipeline
from alphahebe.workflows.fixed.tasks.pi_native_program import _context
from tests.integration.pi.test_session import real_pi as real_pi

PRIVATE_SENTINEL = "PRIVATE_FINAL_ANSWER_NEVER_MODEL_INPUT"


def agent():
    return {
        "name": "hebe_pi_target",
        "version": "1",
        "config": {
            "harness": {
                "schema": "alphahebe.pi-target-harness.v1",
                "system_prompt": "CONSTRUCTED baseline procedure.",
                "stages": ["Plan the public task.", "Check and submit the complete program."],
                "submit_description": "Submit complete source without Markdown fences.",
            }
        },
    }


@pytest.fixture
def catalog(tmp_path):
    root = tmp_path / "pinned-source"
    root.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    paths = {}
    for name in ("alpha", "beta", "arc_agi_2"):
        directory = root / name
        directory.mkdir()
        seed = directory / "seed.py"
        seed.write_text(f"def solve_{name}():\n    return 0.4\n")
        evaluator = directory / "evaluator" / "evaluator.py"
        evaluator.parent.mkdir()
        evaluator.write_text(
            "import importlib.util\n"
            "def evaluate(path):\n"
            "    spec=importlib.util.spec_from_file_location('program',path)\n"
            "    program=importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(program)\n"
            f"    score=program.solve_{name}()\n"
            "    return {'combined_score':score,'validity':1,'train_pass_at_2_score':score}\n"
        )
        paths[name] = (seed, evaluator)
    final = root / "private-arc" / "evaluator.py"
    final.parent.mkdir()
    final.write_text(
        f"# {PRIVATE_SENTINEL}\n"
        "import importlib.util\n"
        "def evaluate(path):\n"
        "    spec=importlib.util.spec_from_file_location('program',path)\n"
        "    program=importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(program)\n"
        "    return {'combined_score':program.solve_arc_agi_2(),'validity':1}\n"
    )
    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    revision = git("rev-parse", "HEAD")

    def relative(path):
        return path.relative_to(tmp_path).as_posix()

    rows = []
    for name, (seed, evaluator) in paths.items():
        prompt = f"PUBLIC_{name}: produce complete Python with solve_{name}()."
        row = {
            "id": name,
            "source_repository": relative(root),
            "source_revision": revision,
            "seed_file": relative(seed),
            "seed_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
            "evaluator_file": relative(evaluator),
            "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
            "evaluator_tree": relative(evaluator.parent),
            "evaluator_tree_sha256": _tree_digest(evaluator.parent),
            "public_prompt": prompt,
            "public_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "interface": f"solve_{name}() -> finite float",
            "dependency_requirements": [],
            "helper_files": {},
            "helper_sha256": {},
            "evaluator_env": {},
            "data_files": {},
            "mode_bindings": {"search": {}, "promotion": {}},
        }
        if name == "arc_agi_2":
            row["mode_bindings"]["final_held_out"] = {
                "evaluator_file": relative(final),
                "evaluator_tree": relative(final.parent),
                "evaluator_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                "evaluator_tree_sha256": _tree_digest(final.parent),
            }
        rows.append(row)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"schema_version": 1, "tasks": rows}))
    return path


def recipe(tmp_path, catalog, *, benchmark="alpha", model="target-a", iterations=1):
    return {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "native-recipe-fixture", "output": str(tmp_path / "run"), "seed": 17},
        "models": {
            "optimizer": {
                "provider": "fixture",
                "model": "optimizer-independent",
                "api_key_env": "UNUSED_OPTIMIZER_KEY",
            },
            "target": {
                "provider": "fixture",
                "model": model,
                "backend": "pi",
                "api_key_env": "UNUSED_TARGET_KEY",
                "options": {
                    "isolate_process_group": False,
                    "require_tool_call": True,
                    "timeout_seconds": 1,
                    "request_timeout_seconds": 1,
                },
            },
        },
        "task": {
            "adapter": "pi-native-program",
            "objective": "CONSTRUCTED harness optimization, not a real benchmark score.",
            "options": {"catalog": str(catalog), "benchmark": benchmark},
        },
        "candidate": {
            "kind": "configuration",
            "options": {
                "agent": agent(),
                "mutable_paths": [["config", "harness", "system_prompt"]],
            },
        },
        "execution": {
            "repeats": 1,
            "workers": 1,
            "timeout_seconds": 120,
            "options": {
                "native": {"python": sys.executable, "timeout_seconds": 2, "memory_mb": 256},
                "task_retries": 0,
                "max_concurrent": 1,
            },
        },
        "search": {
            "method": "meta-harness",
            "iterations": iterations,
            "max_trials": 16,
            "max_tool_calls": 64,
            "batches": {"reflection_size": 1, "extra_size": 0, "use_merge": False},
        },
        "acceptance": {"promotion": "independent"},
    }


def save_recipe(tmp_path, data):
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_pipeline_config(path)


def candidate_distribution(root, package, resolved):
    site = root / "site-packages"
    metadata = site / f"{package}-{resolved}.dist-info" / "METADATA"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: {resolved}\n")
    return site


def native_context(roots, requirement):
    return json.loads(
        _context(
            {"interface": "solve() -> float", "dependency_requirements": [requirement]},
            NativeProgramConfig(python=sys.executable),
            {"schema": "CONSTRUCTED-native-runtime", "software_roots": list(map(str, roots))},
        )
    )


def test_native_dependency_version_comes_from_candidate_not_controller(tmp_path, monkeypatch):
    controller = candidate_distribution(tmp_path / "controller", "numpy", "99.0")
    monkeypatch.syspath_prepend(str(controller))
    assert version("numpy") == "99.0"
    candidate = candidate_distribution(tmp_path / "candidate", "numpy", "1.0")
    with pytest.raises(ValueError, match=r"Native numpy 1\.0 does not satisfy numpy>=2"):
        native_context([candidate], "numpy>=2")


def test_native_dependency_missing_from_candidate_cannot_use_controller(tmp_path, monkeypatch):
    controller = candidate_distribution(tmp_path / "controller", "numpy", "99.0")
    monkeypatch.syspath_prepend(str(controller))
    assert version("numpy") == "99.0"
    candidate = tmp_path / "candidate" / "site-packages"
    candidate.mkdir(parents=True)
    with pytest.raises(ValueError, match="missing required dependency numpy>=2"):
        native_context([candidate], "numpy>=2")


def test_native_dependency_duplicates_follow_candidate_import_root_order(tmp_path):
    first = candidate_distribution(tmp_path / "first", "numpy", "1.5")
    second = candidate_distribution(tmp_path / "second", "numpy", "2.0")
    assert native_context([first, second], "numpy>=1")["dependencies"] == {"numpy": "1.5"}
    assert native_context([second, first], "numpy>=1")["dependencies"] == {"numpy": "2.0"}


@pytest.mark.parametrize("declared", ["explicit", "invoking-environment"])
def test_native_python_preserves_venv_symlink_and_its_dependency_metadata(
    tmp_path, catalog, monkeypatch, declared
):
    """Constructed composition only: a symlink is not permission to change the venv."""
    from alphahebe.workflows.fixed.tasks import pi_native_program as native

    executable = tmp_path / "selected venv 用户/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(Path(sys.executable).resolve())
    site = candidate_distribution(
        executable.parent.parent / "lib/python3.12", "portable-native-dependency", "3.2"
    )
    value = json.loads(catalog.read_text())
    value["tasks"][0]["dependency_requirements"] = ["portable-native-dependency==3.2"]
    catalog.write_text(json.dumps(value))
    data = recipe(tmp_path, catalog)
    if declared == "explicit":
        data["execution"]["options"]["native"]["python"] = os.path.relpath(executable, tmp_path)
    else:
        del data["execution"]["options"]["native"]["python"]
        monkeypatch.setattr(native.sys, "executable", str(executable))
    configured = []

    class CandidateRuntime:
        def __init__(self, config):
            configured.append(config.python)
            self.site = Path(config.python).parent.parent / "lib/python3.12/site-packages"

        def preflight(self):
            return {"schema": "CONSTRUCTED-no-native-process", "software_roots": [str(self.site)]}

        def close(self):
            pass

    captured = {}

    def compose(config, context):
        captured["config"] = config
        return SimpleNamespace(identity={})

    monkeypatch.setattr(native, "NativePythonRunner", CandidateRuntime)
    monkeypatch.setattr(native.PiOptimizerSession, "preflight", lambda self: None)
    monkeypatch.setattr(native, "create_diana_task", compose)
    native.create_pi_native_program_task(save_recipe(tmp_path, data), {"resume": False})
    assert configured == [str(executable)]
    leaf = captured["config"].task["options"]["splits"]["train"]["evox_alpha"]
    assert leaf["envelope"]["configuration"]["scorer_config"]["native"]["python"] == str(executable)
    context = json.loads(leaf["executor"]["kwargs"]["execution_context"])
    assert context["dependencies"] == {"portable-native-dependency": "3.2"}
    assert site == Path(configured[0]).parent.parent / "lib/python3.12/site-packages"


class Session:
    identity = {"backend": "CONSTRUCTED-native-recipe-test"}

    def __init__(self, initial, iterations=1):
        self.initial, self.iterations = copy.deepcopy(initial), iterations
        self.calls, self.prompts = 0, []

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.calls += 1
        self.prompts.append(prompt + system_prompt)
        tool = {entry.name: entry.handler for entry in tools}
        tool["evaluate_candidate"]({"candidate_id": "baseline"})
        for index in range(self.iterations):
            step = tool["begin_parent_iteration"]({"parent_id": "baseline"})
            assert "evidence" in step
            diagnosis = tool["record_diagnosis"](
                {
                    "candidate_id": "baseline",
                    "evidence_ids": step["evidence"]["evidence_ids"],
                    "finding": "CONSTRUCTED measured baseline score is lower",
                    "hypothesis": "A changed public checking procedure can improve",
                    "proposed_change": "Change the allowlisted system prompt",
                    "validation_plan": "Reexecute and compare independent evidence",
                }
            )["diagnosis_id"]
            candidate = copy.deepcopy(self.initial)
            candidate["config"]["harness"]["system_prompt"] += f" Improve public checks {index}."
            label = tool["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "files": {"agent.json": json.dumps(candidate)},
                    "diagnosis_id": diagnosis,
                    "rationale": "CONSTRUCTED deterministic test mutation",
                }
            )["candidate_id"]
            tool["evaluate_candidate"]({"candidate_id": label})
        stopped = tool["begin_parent_iteration"]({"parent_id": "baseline"})
        assert stopped["reason"] == "max_iterations"
        return OptimizerSessionResult("CONSTRUCTED done", {}, (), self.identity)


@pytest.fixture
def constructed_backend(monkeypatch):
    from alphahebe.workflows.fixed.tasks import pi_native_program as native

    created, dispatched, preflights = [], [], []
    monkeypatch.setattr(
        native.NativePythonRunner,
        "preflight",
        lambda self: {"schema": "CONSTRUCTED-no-native-process"},
    )

    def preflight(session):
        preflights.append(session.config)
        return session.identity

    monkeypatch.setattr(native.PiOptimizerSession, "preflight", preflight)

    class Executor:
        def __init__(self, root, envelope, *, target, execution_context):
            self.root, self.envelope, self.target = root, envelope, target
            self.execution_context = execution_context
            self.target_identity = PiOptimizerSession(target).identity
            self.identity = {
                "fixture": "CONSTRUCTED; no model/native process",
                "envelope": envelope.public_identity(),
                "target_session": self.target_identity,
            }
            created.append(self)

        def execute(self, payload, *, candidate_id, timeout_s=None):
            settings = self.envelope.configuration
            authority = settings["benchmark_config"]["authority"]
            task_id = settings["benchmark_config"]["task"]["id"]
            material = json.loads(payload.content)
            changed = "Improve public checks" in material["config"]["harness"]["system_prompt"]
            score = 0.8 if changed else 0.4
            if authority == "final_held_out":
                score = 0.1
            sha = hashlib.sha256(payload.content).hexdigest()
            samples = settings["num_samples"]
            dispatched.append(
                {
                    "candidate_id": candidate_id,
                    "task": task_id,
                    "authority": authority,
                    "model": self.target.model,
                    "samples": samples,
                    "retries": settings["task_retries"],
                    "artifact_digest": sha,
                }
            )
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=sha,
                evaluator_digest=digest(self.identity),
                score=score,
                rewards=tuple(score for _ in range(samples)),
            )

    monkeypatch.setattr(native, "PiTargetDianaExecutor", Executor)
    monkeypatch.setattr(
        native,
        "pi_training_projection",
        lambda **kwargs: (
            lambda evidence: {
                "execution": {"fixture": "CONSTRUCTED public feedback", "score": evidence.score}
            }
        ),
    )
    return created, dispatched, preflights


@pytest.mark.parametrize("benchmark,model", [("alpha", "target-a"), ("beta", "target-b")])
def test_yaml_switches_real_catalog_task_and_effective_target_model(
    tmp_path, catalog, constructed_backend, benchmark, model
):
    created, dispatched, preflights = constructed_backend
    data = recipe(tmp_path, catalog, benchmark=benchmark, model=model)
    data["execution"]["repeats"] = 2
    data["execution"]["options"]["task_retries"] = 3
    config = save_recipe(tmp_path, data)
    session = Session(data["candidate"]["options"]["agent"])
    result = run_pipeline(config, session=session)
    assert session.calls == 1 and result["acceptance"]["promoted"]
    assert {row["task"] for row in dispatched} == {benchmark}
    assert {row["model"] for row in dispatched} == {model}
    assert all(row["samples"] == 2 and row["retries"] == 3 for row in dispatched)
    assert all(executor.target.model == model for executor in created)
    assert len(preflights) == 1 and preflights[0] == created[0].target
    assert config.optimizer_config.model == "optimizer-independent"
    assert created[0].envelope.configuration["scorer_config"]["native"]["memory_mb"] == 256
    assert all(PRIVATE_SENTINEL not in prompt for prompt in session.prompts)
    assert (tmp_path / "run/selected/manifest.json").is_file()
    manifest = json.loads((tmp_path / "run/selected/manifest.json").read_text())
    selected = json.loads((tmp_path / "run/selected.json").read_text())
    payload = (tmp_path / "run/selected/payload.bin").read_bytes()
    assert json.loads(selected["agent.json"]) == json.loads(payload)
    assert hashlib.sha256(payload).hexdigest() == manifest["version"]["artifact_digest"]


def test_yaml_round_count_changes_actual_controller_iterations(
    tmp_path, catalog, constructed_backend
):
    data = recipe(tmp_path, catalog, iterations=2)
    session = Session(data["candidate"]["options"]["agent"], iterations=2)
    run_pipeline(save_recipe(tmp_path, data), session=session)
    search = json.loads((tmp_path / "run/private/search-result.json").read_text())
    assert len(search["iterations"]) == 2


def test_initial_harness_can_be_loaded_from_recipe_relative_yaml(
    tmp_path, catalog, constructed_backend
):
    initial = agent()
    initial["config"]["harness"]["system_prompt"] = "CONSTRUCTED file-owned baseline."
    path = tmp_path / "initial-agent.yaml"
    path.write_text(yaml.safe_dump(initial))
    data = recipe(tmp_path, catalog)
    data["candidate"]["options"]["agent"] = path.name
    session = Session(initial)
    run_pipeline(save_recipe(tmp_path, data), session=session)
    repository = RunRepository(tmp_path / "run/history")
    baseline = repository.list_versions(data["run"]["id"])[0]
    assert json.loads(repository.load_payload(baseline.version_id).content) == initial


def test_arc_audits_selected_candidate_once_without_private_feedback(
    tmp_path, catalog, constructed_backend, monkeypatch
):
    _, dispatched, preflights = constructed_backend
    data = recipe(tmp_path, catalog, benchmark="arc_agi_2")
    session = Session(data["candidate"]["options"]["agent"])
    result = run_pipeline(save_recipe(tmp_path, data), session=session)
    audits = [row for row in dispatched if row["authority"] == "final_held_out"]
    assert len(audits) == 1 and audits[0]["artifact_digest"] == result["artifact_digest"]
    assert all(PRIVATE_SENTINEL not in prompt for prompt in session.prompts)
    search_text = (tmp_path / "run/private/search-result.json").read_text()
    assert PRIVATE_SENTINEL not in search_text and "final_held_out" not in search_text
    saved_calls = copy.deepcopy(dispatched)
    files = {p.name: p.read_bytes() for p in (tmp_path / "run/selected").iterdir()}

    def forbidden_preflight(session):
        pytest.fail("Sealed native replay must not require current target credentials")

    monkeypatch.setattr(PiOptimizerSession, "preflight", forbidden_preflight)
    data["run"]["resume"] = True
    resumed = run_pipeline(save_recipe(tmp_path, data), session=session)
    assert resumed == result and dispatched == saved_calls and session.calls == 1
    assert len(preflights) == 1
    assert all(
        (tmp_path / "run/selected" / name).read_bytes() == raw for name, raw in files.items()
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["task"]["options"].update(benchmark="absent"),
        lambda d: d["task"]["options"].update(unused=True),
        lambda d: d["execution"].update(workers=2),
        lambda d: d["execution"]["options"].update(max_concurrent=True),
        lambda d: d["execution"]["options"].update(task_retries=-1),
        lambda d: d["execution"]["options"].update(native=[["timeout_seconds", 2]]),
        lambda d: d["execution"].update(timeout_seconds=1),
        lambda d: d["models"]["target"]["options"].update(isolate_process_group=True),
        lambda d: d["models"]["target"]["options"].update(require_tool_call=False),
        lambda d: d["models"]["target"]["options"].update(timeout_seconds=None),
        lambda d: d["candidate"]["options"].update(mutable_paths=[["config", "model"]]),
        lambda d: d["candidate"]["options"]["agent"]["config"]["harness"].update(stages=[]),
        lambda d: d["acceptance"].update(options={"final_audit": True}),
    ],
)
def test_invalid_native_capability_fails_before_backend(
    tmp_path, catalog, constructed_backend, change
):
    _, dispatched, _ = constructed_backend
    data = recipe(tmp_path, catalog)
    change(data)
    session = Session(agent())
    with pytest.raises(ValueError):
        run_pipeline(save_recipe(tmp_path, data), session=session)
    assert not dispatched and session.calls == 0


def test_arc_final_audit_cannot_be_disabled(tmp_path, catalog, constructed_backend):
    data = recipe(tmp_path, catalog, benchmark="arc_agi_2")
    data["acceptance"]["options"] = {"final_audit": False}
    with pytest.raises(ValueError, match="final_audit"):
        run_pipeline(save_recipe(tmp_path, data), session=Session(agent()))


@pytest.mark.parametrize("bad", ["schema", "duplicate", "changed-seed"])
def test_catalog_schema_identity_and_asset_digests_are_enforced(
    tmp_path, catalog, constructed_backend, bad
):
    data = recipe(tmp_path, catalog)
    catalog_value = json.loads(catalog.read_text())
    if bad == "schema":
        catalog_value["schema_version"] = 99
    elif bad == "duplicate":
        catalog_value["tasks"].append(copy.deepcopy(catalog_value["tasks"][0]))
    else:
        path = tmp_path / catalog_value["tasks"][0]["seed_file"]
        changed = tmp_path / "changed-seed.py"
        changed.write_text(path.read_text() + "# changed after pin\n")
        # Keep the source checkout clean so the exact asset digest, not Git's
        # dirty-tree guard, is what rejects this changed external seed overlay.
        catalog_value["tasks"][0]["seed_file"] = changed.name
    catalog.write_text(json.dumps(catalog_value))
    with pytest.raises(ValueError):
        run_pipeline(save_recipe(tmp_path, data), session=Session(agent()))


def test_recipe_parse_is_effect_free_even_with_absent_catalog(tmp_path, monkeypatch):
    data = recipe(tmp_path, tmp_path / "not-installed-catalog.json")
    monkeypatch.delenv("UNUSED_OPTIMIZER_KEY", raising=False)
    monkeypatch.delenv("UNUSED_TARGET_KEY", raising=False)
    config = parse_pipeline_config(data, base_dir=tmp_path)
    assert config.task["adapter"] == "pi-native-program"
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "changed",
    [
        "model",
        "benchmark",
        "iterations",
        "harness",
        "limits",
        "optimizer-thinking",
        "target-thinking",
    ],
)
def test_changed_experiment_settings_refuse_resume_before_effects(
    tmp_path, catalog, constructed_backend, changed
):
    _, dispatched, _ = constructed_backend
    data = recipe(tmp_path, catalog)
    session = Session(agent())
    run_pipeline(save_recipe(tmp_path, data), session=session)
    count = len(dispatched)
    data["run"]["resume"] = True
    if changed == "model":
        data["models"]["target"]["model"] = "target-b"
    elif changed == "benchmark":
        data["task"]["options"]["benchmark"] = "beta"
    elif changed == "iterations":
        data["search"]["iterations"] = 2
    elif changed == "harness":
        data["candidate"]["options"]["agent"]["config"]["harness"]["system_prompt"] += " Changed."
    elif changed == "limits":
        data["execution"]["options"]["native"]["memory_mb"] = 512
    elif changed == "optimizer-thinking":
        data["models"]["optimizer"]["thinking_level"] = "medium"
    else:
        data["models"]["target"]["options"]["thinking_level"] = "medium"
    with pytest.raises(ValueError, match="configuration changed"):
        run_pipeline(save_recipe(tmp_path, data), session=session)
    assert len(dispatched) == count and session.calls == 1


def test_missing_target_preflight_stops_before_optimizer_effects(
    tmp_path, catalog, constructed_backend, monkeypatch
):
    created, dispatched, _ = constructed_backend
    observed = []

    def unavailable(session):
        observed.append(session.config)
        raise ValueError("Constructed target authorization is unavailable")

    monkeypatch.setattr(PiOptimizerSession, "preflight", unavailable)
    data = recipe(tmp_path, catalog)
    session = Session(agent())
    with pytest.raises(ValueError, match="target authorization"):
        run_pipeline(save_recipe(tmp_path, data), session=session)
    assert len(observed) == 1 and observed[0].model == "target-a"
    assert not created and not dispatched and session.calls == 0


def test_external_initial_harness_rejects_duplicate_yaml_keys(
    tmp_path, catalog, constructed_backend
):
    _, dispatched, preflights = constructed_backend
    original = yaml.safe_dump(agent(), sort_keys=False)
    duplicate = original.replace(
        "    system_prompt: CONSTRUCTED baseline procedure.\n",
        "    system_prompt: first\n    system_prompt: second\n",
    )
    assert duplicate != original
    initial = tmp_path / "duplicate-agent.yaml"
    initial.write_text(duplicate)
    data = recipe(tmp_path, catalog)
    data["candidate"]["options"]["agent"] = initial.name
    with pytest.raises(ValueError, match="Duplicate.*system_prompt"):
        run_pipeline(save_recipe(tmp_path, data), session=Session(agent()))
    assert not dispatched and not preflights


def test_shipped_native_recipe_cli_validate_uses_medium_for_both_model_roles(tmp_path):
    path = (
        Path(__file__).resolve().parents[4]
        / "tests/fixtures/legacy_examples/workflows/fixed/pi-native-program.yaml"
    )
    completed = subprocess.run(
        [sys.executable, "-m", "alphacore_cli.improvement.pipeline", str(path), "--validate"],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    configuration = json.loads(completed.stdout)["configuration"]
    assert configuration["models"]["optimizer"]["thinking_level"] == "medium"
    assert configuration["models"]["target"]["options"]["thinking_level"] == "medium"
    assert configuration["task"]["adapter"] == "pi-native-program"
    assert not (tmp_path / "private").exists()


def test_old_adapter_name_explains_migration_before_effects(tmp_path, catalog, constructed_backend):
    _, dispatched, preflights = constructed_backend
    data = recipe(tmp_path, catalog)
    data["task"]["adapter"] = "evox-native"
    session = Session(agent())
    with pytest.raises(ValueError, match="renamed to pi-native-program.*new run ID/output"):
        run_pipeline(save_recipe(tmp_path, data), session=session)
    assert session.calls == 0 and not dispatched and not preflights


@pytest.fixture
def native_sdk_provider():
    """Only the localhost provider is constructed; Pi and native execution are real."""
    requests = []

    def tool_value(message):
        content = message["content"]
        if isinstance(content, list):
            content = "".join(item.get("text", "") for item in content)
        return json.loads(content)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if request["model"] == "optimizer-config-only":
                results = {
                    row["tool_call_id"]: tool_value(row)
                    for row in request["messages"]
                    if row.get("role") == "tool"
                }
                index = len(results)
                evidence = results["native-opt-2"]["evidence"]["evidence_ids"] if index == 3 else []
                candidate = agent()
                candidate["config"]["harness"]["system_prompt"] += " Improve public checks."
                steps = [
                    ("read_state", {}),
                    ("evaluate_candidate", {"candidate_id": "baseline"}),
                    ("begin_parent_iteration", {"parent_id": "baseline"}),
                    (
                        "record_diagnosis",
                        {
                            "candidate_id": "baseline",
                            "evidence_ids": evidence,
                            "finding": "Constructed target underuses its public checking procedure",
                            "hypothesis": "A changed harness produces a higher measured objective",
                            "proposed_change": "Change the configured mutable system prompt",
                            "validation_plan": "Measure a new native submission",
                        },
                    ),
                    (
                        "propose_candidate",
                        {
                            "parent_id": "baseline",
                            "diagnosis_id": "diagnosis-0001",
                            "files": {"agent.json": json.dumps(candidate)},
                            "rationale": "Constructed public checking change",
                        },
                    ),
                    ("evaluate_candidate", {"candidate_id": "candidate-0001"}),
                    ("begin_parent_iteration", {"parent_id": "candidate-0001"}),
                ]
                if index < len(steps):
                    name, arguments = steps[index]
                    delta = {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"native-opt-{index}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ]
                    }
                    reason = "tool_calls"
                else:
                    delta, reason = {"content": "Constructed search complete."}, "stop"
            else:
                assert request["model"] in {"target-a", "target-b"}
                messages = request["messages"]
                user_indices = [
                    index for index, row in enumerate(messages) if row.get("role") == "user"
                ]
                assert user_indices
                submitted = any(
                    row.get("role") == "tool" for row in messages[user_indices[-1] + 1 :]
                )
                if request.get("tools") and not submitted:
                    text = json.dumps(request["messages"])
                    task = "alpha" if "PUBLIC_alpha" in text else "beta"
                    assert "PUBLIC_" + task in text
                    value = 0.8 if "Improve public checks" in text else 0.4
                    source = (
                        f"def solve_{task}():\n    return {value}\n"
                        f"# Constructed submission for user turn {len(user_indices)}\n"
                    )
                    delta = {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"native-target-submit-{len(requests)}",
                                "type": "function",
                                "function": {
                                    "name": "submit_answer",
                                    "arguments": json.dumps({"text": source}),
                                },
                            }
                        ]
                    }
                    reason = "tool_calls"
                else:
                    delta, reason = {"content": "Constructed public working notes."}, "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": "native-fixture-response",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": request["model"],
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
            chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.skipif(
    os.environ.get("ALPHAHEBE_NATIVE_RECIPE_INTEGRATION") != "1"
    or sys.platform not in {"darwin", "linux"},
    reason="Opt in to the installed-package, real-Pi/native integration check",
)
@pytest.mark.parametrize("benchmark,model", [("alpha", "target-a"), ("beta", "target-b")])
def test_real_pi_native_recipe_switches_benchmark_model_and_repeated_samples(
    tmp_path, catalog, real_pi, native_sdk_provider, monkeypatch, benchmark, model
):
    import alphahebe

    if "site-packages" not in Path(alphahebe.__file__).parts:
        pytest.skip("A fresh noneditable install is required for identity-bound native workers")
    node, sdk = real_pi
    endpoint, requests = native_sdk_provider
    monkeypatch.setenv("NATIVE_RECIPE_TEST_KEY", "constructed-local-provider-key")
    data = recipe(tmp_path, catalog, benchmark=benchmark, model=model)
    data["models"]["optimizer"] = {
        "provider": "native-optimizer-fixture",
        "model": "optimizer-config-only",
        "base_url": endpoint,
        "api_key_env": "NATIVE_RECIPE_TEST_KEY",
        "node": node,
        "sdk_path": str(sdk),
        "timeout_seconds": 180,
    }
    data["models"]["target"].update(
        provider="native-target-fixture", base_url=endpoint, api_key_env="NATIVE_RECIPE_TEST_KEY"
    )
    data["models"]["target"]["options"].update(
        node=node, sdk_path=str(sdk), timeout_seconds=20, request_timeout_seconds=10
    )
    data["execution"]["repeats"] = 2
    data["execution"]["timeout_seconds"] = 400
    data["execution"]["options"]["native"]["timeout_seconds"] = 10
    result = run_pipeline(save_recipe(tmp_path, data))
    assert result["acceptance"]["promoted"]
    assert (result["acceptance"]["before"], result["acceptance"]["after"]) == (0.4, 0.8)
    assert {row["model"] for row in requests} == {"optimizer-config-only", model}
    assert PRIVATE_SENTINEL not in json.dumps(requests)
    assert "constructed-local-provider-key" not in json.dumps(requests)
    executions = RunRepository(tmp_path / "run/history").list_executions(data["run"]["id"])
    assert executions and all(row.status == "complete" for row in executions)
    actual_rows = []
    for path in (tmp_path / "run/private/executions").rglob("result.json"):
        records = json.loads(path.read_text())["records"]
        assert len(records) == 2 and {row["sample_index"] for row in records} == {0, 1}
        actual_rows.extend(records)
        for row in records:
            assert row["score_status"] == "valid_scored"
            trace = row["metadata"]["target_trace"]
            assert trace["generated_source"].startswith(f"def solve_{benchmark}():")
            assert len(trace["stages"]) == 2
            assert all(stage["model_identity"]["model"] == model for stage in trace["stages"])
            assert row["score_metadata"]["source_sha256"] == trace["answer_sha256"]
    assert len(actual_rows) == 2 * len(executions)
    spent = len(requests)
    data["run"]["resume"] = True
    assert run_pipeline(save_recipe(tmp_path, data)) == result
    assert len(requests) == spent

"""Private subprocess boundary running the actual pinned AlphaDiana pipeline."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import re
import sys
from dataclasses import asdict, replace
from pathlib import Path

from alphahebe.integrations.diana.benchmarks.ale_bench import require_bound_pi_ale_workspace
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.runtime.provenance import (
    implementation_identity,
    plugin_identity,
    verify_runtime,
)


def _bind_evox_evaluator(native, output_dir):
    from alphadiana.benchmarks.skydiscover.benchmark import EvoXNativeBenchmark
    from alphadiana.benchmarks.skydiscover.scorer import EvoXNativeScorer
    from alphadiana.workflows.setup.components import BenchmarkRegistry, ScorerRegistry

    if native.get("benchmark_name") != "evox_native" or native.get("scorer_name") != "evox_native":
        raise ValueError("Native EvoX execution requires its canonical benchmark and scorer")
    if (
        BenchmarkRegistry.get("evox_native") is not EvoXNativeBenchmark
        or ScorerRegistry.get("evox_native") is not EvoXNativeScorer
    ):
        raise ValueError("Native EvoX registry must resolve the verified Diana provider")
    scorer = native.setdefault("scorer_config", {})
    if "control_root" in scorer:
        raise ValueError("Native control_root belongs to the private execution supervisor")
    scorer["control_root"] = str(Path(output_dir).parent / "native-processes")


def _canonical_benchmark_bindings(native):
    """Reserve migrated evaluator names for their verified Diana providers."""
    from alphadiana.workflows.setup.components import BenchmarkRegistry, ScorerRegistry

    providers = {
        "hle_verified": ("hle.verified", "HLEVerifiedBenchmark", "HLEVerifiedScorer"),
        "ale_bench": ("ale.ale_bench", "ALEBenchBenchmark", "ALEBenchScorer"),
        "evox_problems": ("skydiscover.problems", "EvoXProblemsBenchmark", "EvoXProblemsScorer"),
        "frontier_cs": ("skydiscover.frontier_cs", "FrontierCSBenchmark", "FrontierCSScorer"),
        "sky_harbor": ("harbor_single_file", "SkyHarborBenchmark", "SkyHarborScorer"),
        "circle_packing_container": (
            "skydiscover.circle_packing_container",
            None,
            "CirclePackingContainerScorer",
        ),
    }
    bindings = []
    for field, registry, index in (
        ("benchmark_name", BenchmarkRegistry, 1),
        ("scorer_name", ScorerRegistry, 2),
    ):
        name = native.get(field)
        if name in providers:
            class_name = providers[name][index]
            if class_name is None:
                raise ValueError(f"Canonical Diana provider {name} does not implement {field}")
            module = importlib.import_module(f"alphadiana.benchmarks.{providers[name][0]}")
            bindings.append((registry, name, getattr(module, class_name)))
    return bindings


def _require_canonical_bindings(bindings):
    for registry, name, expected in bindings:
        if registry.get(name) is not expected:
            raise ValueError(f"{name} registry must resolve the verified Diana provider")


def run_request(request: dict, *, training_task_ids: tuple[str, ...] | None = None) -> dict:
    runtime = verify_runtime(mode=request.get("provenance_mode", "verified"))
    if request["implementation"] != implementation_identity() or request[
        "plugin_code"
    ] != plugin_identity(tuple(request.get("imports", ()))):
        raise RuntimeError("Execution implementation changed after its identity was recorded")
    if request.get("runtime") != runtime:
        raise RuntimeError("Execution runtime changed after its identity was recorded")
    from alphadiana.harness.base import Agent
    from alphadiana.harness.registry import AgentRegistry
    from alphadiana.workflows.config.experiment_config import ExperimentConfig
    from alphadiana.workflows.runner import Runner

    is_evox = "evox_native" in (
        request["evaluation"].get("benchmark_name"),
        request["evaluation"].get("scorer_name"),
    )
    if is_evox:
        # Establish canonical registration before evaluating optional plugin imports.
        importlib.import_module("alphadiana.benchmarks.skydiscover.benchmark")
        importlib.import_module("alphadiana.benchmarks.skydiscover.scorer")
    canonical_bindings = _canonical_benchmark_bindings(request["evaluation"])
    for module in request.get("imports", []):
        importlib.import_module(module)
    _require_canonical_bindings(canonical_bindings)
    native = copy.deepcopy(request["evaluation"])
    scorer_credentials = request.get("scorer_credentials", {})
    if scorer_credentials:
        scorer_config = native.setdefault("scorer_config", {})
        if not isinstance(scorer_config, dict):
            raise TypeError("scorer_config must be a mapping")
        overlap = set(scorer_config).intersection(scorer_credentials)
        if overlap:
            raise ValueError("Scorer credentials may not override configured evaluator fields")
        scorer_config.update(scorer_credentials)
    if is_evox:
        _bind_evox_evaluator(native, request["output_dir"])
    material = request["agent"]
    if require_bound_pi_ale_workspace(native, material):
        from alphadiana.benchmarks.ale.ale_bench import ALEBenchScorer

        from alphahebe.integrations.diana.runtime.native import validate_target_config

        # Older Diana releases silently ignored submission_source. Verify both
        # sides of the opt-in in the interpreter that will execute it.
        if not callable(getattr(ALEBenchScorer, "score_source", None)):
            raise RuntimeError(
                "This AlphaDiana runtime does not support ALE workspace submission; "
                "use an approved release containing Diana PR #327"
            )
        validate_target_config(material)
    if material["name"] in {"pi", "deepseek_harness", "hebe_pi", "hebe_deepseek"}:
        material["config"]["_execution_id"] = request["execution_id"]
    if material["name"] == "hebe_prompt_harness":
        from alphahebe.integrations.diana.harnesses.prompt_harness import PackagedPromptAgent

        if AgentRegistry.get(material["name"]) is not PackagedPromptAgent:
            raise ValueError("hebe_prompt_harness must resolve the installed Hebe plugin")
        if material["config"]["target"] == "pi":
            material["config"]["_execution_id"] = request["execution_id"]
    if material["name"] == "hebe_opencode":
        from alphahebe.integrations.diana.models.opencode_worker import record_worker

        record_worker(Path(request["output_dir"]).parent)
    if "hebe_checkpoint_contract" in material["config"]:
        from alphahebe.integrations.diana.models.config import validate_checkpoint_harness

        validate_checkpoint_harness(AgentRegistry.get(material["name"]), material)
    if material["name"] == "hebe_local_model":
        from alphahebe.integrations.diana.models.harness import LocalModelHarness

        if AgentRegistry.get("hebe_local_model") is not LocalModelHarness:
            raise ValueError("hebe_local_model is reserved for the verified checkpoint loader")
    if material["name"] == "hebe_opencode":
        from alphahebe.integrations.diana.models.opencode import OpenCodeHarness

        if AgentRegistry.get("hebe_opencode") is not OpenCodeHarness:
            raise ValueError("hebe_opencode is reserved for the checkpoint-bound adapter")
    if material["name"] in {"hebe_pi", "hebe_deepseek"}:
        from alphahebe.integrations.diana.models.config import validate_checkpoint_harness
        from alphahebe.integrations.diana.models.deepseek import DeepSeekCheckpointHarness
        from alphahebe.integrations.diana.models.pi import PiCheckpointHarness

        expected = {"hebe_pi": PiCheckpointHarness, "hebe_deepseek": DeepSeekCheckpointHarness}[
            material["name"]
        ]
        if AgentRegistry.get(material["name"]) is not expected:
            raise ValueError(
                f"{material['name']} is reserved for the checkpoint-bound native adapter"
            )
        validate_checkpoint_harness(expected, material)
        execution_id = request["execution_id"]
        if not isinstance(execution_id, str) or not re.fullmatch(r"[0-9a-f]{32}", execution_id):
            raise ValueError(
                "Native execution identity must contain exactly 32 lowercase hex digits"
            )
        lease = Path(request["output_dir"]).parent / "native-execution.json"
        expected_lease = {"execution_id": execution_id}
        if material["config"].get("runtime") == "process":
            expected_lease.update(
                runtime="process", process_root=material["config"]["process_root"]
            )
        if json.loads(lease.read_text()) != expected_lease:
            raise ValueError("Native cleanup lease differs from the dispatched execution")
    ale_feedback = native.get("ale_feedback")
    config = ExperimentConfig(
        **native,
        agent_name=material["name"],
        agent_version=material["version"],
        agent_config=material["config"],
        output_dir=request["output_dir"],
        run_id=request["execution_id"],
        redo_all=ale_feedback is None,
    )
    runner = Runner(config)
    try:
        runner.setup()
        tasks = runner.benchmark.load_tasks(config.benchmark_config)
        ids = [task.task_id for task in tasks]
        if (
            not ids
            or len(ids) != len(set(ids))
            or any(
                not isinstance(value, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value)
                for value in ids
            )
        ):
            raise ValueError("Benchmark requires unique, safe task identities")
        question_keys = None
        if training_task_ids is not None:
            # Only the one-shot CoDaPO collector passes this keyword. Keep the
            # benchmark's own task IDs and exact question text for the scorer.
            training_plan = material["config"].get("sampling_plan", {})
            selected = training_plan.get("task_ids", ())
            if (
                material["name"] != "hebe_training_client"
                or set(ids) != set(training_task_ids)
                or not selected
                or len(selected) != len(set(selected))
                or not set(selected) <= set(training_task_ids)
            ):
                raise ValueError("CoDaPO benchmark tasks differ from the authorized training set")
            by_id = {task.task_id: task for task in tasks}
            tasks = [by_id[task_id] for task_id in selected]
            if any(not isinstance(task.problem, str) or not task.problem for task in tasks):
                raise ValueError("CoDaPO requires exact, nonempty question text")
            question_keys = {
                task.task_id: hashlib.sha256(task.problem.encode()).hexdigest() for task in tasks
            }
        task_records = []
        for task in tasks:
            record = asdict(task)
            record["attachments"] = {
                name: hashlib.sha256(content).hexdigest()
                for name, content in task.attachments.items()
            }
            task_records.append(record)
        dataset_digest = hashlib.sha256(canonical_bytes(task_records)).hexdigest()
        # Freeze the exact tasks measured; loading a remote dataset a second time
        # could otherwise silently measure a different revision.
        runner.benchmark.load_tasks = lambda _settings: copy.deepcopy(tasks)
        original_class = type(runner.agent)
        public_keys = frozenset(request.get("public_metadata_keys", ()))

        class PublicBoundary(Agent):
            """Also guards agents recreated by AlphaDiana's lifecycle machinery."""

            def __init__(self, delegate=None):
                self.delegate = delegate if delegate is not None else original_class()

            @property
            def name(self):
                return self.delegate.name

            @property
            def version(self):
                return self.delegate.version

            @version.setter
            def version(self, value):
                self.delegate.version = value

            def setup(self, settings):
                self.delegate.setup(settings)

            def solve(self, task, sandbox=None):
                public = replace(
                    task,
                    ground_truth=None,
                    metadata={
                        k: copy.deepcopy(v) for k, v in task.metadata.items() if k in public_keys
                    },
                    attachments=copy.deepcopy(task.attachments),
                )
                return self.delegate.solve(public, sandbox)

            def teardown(self):
                self.delegate.teardown()

            def __getattr__(self, name):
                return getattr(self.delegate, name)

        AgentRegistry.register(config.agent_name, PublicBoundary)
        runner.agent = PublicBoundary(runner.agent)
        summary = runner.run()
        records = runner.result_store.load()
        summary = asdict(summary)
        if ale_feedback is not None:
            from alphahebe.integrations.diana.benchmarks.ale_bench import revision_record

            records = [revision_record(row, ale_feedback["rounds"]) for row in records]
            if len(records) != 1:
                raise ValueError("ALE revision search requires one problem and one sample")
            # Complete raw Diana records stay under the protected traces directory.
            summary = {
                "mean_score": records[0]["score"],
                "completed": 1,
                "failed": 0,
                "total_tokens": summary["total_tokens"],
            }
        return {
            "runtime": runtime,
            "summary": summary,
            "records": records,
            "manifest": runner.result_store.load_manifest(),
            "dataset_digest": dataset_digest,
            **({"question_keys": question_keys} if question_keys is not None else {}),
        }
    finally:
        runner.teardown()


def main() -> None:
    request_path, result_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text())
    result = run_request(request)
    with result_path.open("x") as output:
        json.dump(result, output, allow_nan=False)


if __name__ == "__main__":
    main()

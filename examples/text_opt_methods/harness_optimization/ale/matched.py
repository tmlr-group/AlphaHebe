"""One-task ALE comparison: public search, fixed solver budget, separate private audit."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from alphahebe._internal.candidate_measurements import CandidateMeasurements
from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.bindings.source_search import validate_prompt_text
from alphahebe.optimization.evidence.search import SearchNoSubmission, SearchTrialFeedback
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample
from alphahebe.optimization.lifecycle.contracts.trials import TrialBudget
from examples.text_opt_methods.harness_optimization._identity import experiment_source_digest
from examples.text_opt_methods.harness_optimization.ale.rounds import measure_harness

if TYPE_CHECKING:
    from examples.text_opt_methods.harness_optimization.ale.gepa_recovery import GepaRecovery

TASKS = frozenset(f"ahc{number:03d}" for number in (8, 11, 15, 16, 24, 25, 26, 27, 39, 46))
OUTER_ROUNDS = 2
SOLVER_ROUNDS = 5
ENTRY = "extension.ts"
BASELINE_EXTENSION = "export default function (_pi: unknown) {}\n"
UNSCORED_FITNESS = -1e30  # GEPA requires a finite fitness; never an official score.


class _Measurements:
    """An arm owns one task and immutable bindings. Repeated reads cost no solves."""

    def __init__(self, output, identity, measure, recovery=None):
        self.identity, self.measure = identity, measure
        self.recovery = recovery
        self.candidates = CandidateMeasurements(
            output,
            limit=1 + OUTER_ROUNDS,
            budget_error="Matched ALE budget permits only baseline and two candidates",
        )
        self.requests = 0

    def read(self, prompt, extension=None):
        version = {"system_prompt": prompt, "extension": extension}
        key = digest({"measurement": self.identity, "version": version})
        self.requests += 1

        def evaluate(root, index):
            if (
                self.recovery is not None
                and index == 1
                and (prompt != self.recovery.proposal or extension is not None)
            ):
                raise RuntimeError("GEPA must evaluate the recorded first proposal before new work")
            root.mkdir(mode=0o700)
            write_json(root / "harness.json", version | {"measurement_id": key})
            if self.recovery is not None and index == 0:
                public = self.recovery.public
                write_json(root / "private-audit.json", self.recovery.private_audit)
            else:
                public = self.measure(prompt, extension, root)
            return public | {"measurement_id": key, "path": root.name}

        return self.candidates.read(key, evaluate)

    def finished(self):
        return self.candidates.finished()


class _ExtensionAdapter:
    """A single Pi extension; proposer and native runtime own syntax and loading."""

    @staticmethod
    def files(candidate):
        return {ENTRY: candidate}

    @staticmethod
    def candidate_digest(candidate):
        return digest({ENTRY: candidate})

    @staticmethod
    def rebuild(parent, files):
        if not isinstance(files, dict) or set(files) != {ENTRY}:
            raise CandidateValidationError(f"Only {ENTRY} may be replaced")
        source = files[ENTRY]
        try:
            checked = validate_prompt_text(source)
        except (ValueError, UnicodeError) as exc:
            raise CandidateValidationError("Pi extension must be bounded UTF-8 source") from exc
        if not checked or checked == parent.strip():
            raise CandidateValidationError("Pi extension did not change its parent")
        return source


def _meta_search(prompt, measurements, proposer, objective):
    from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer

    adapter = _ExtensionAdapter()

    class Trials:
        trials_used = 0

        def run(self, candidate, *, candidate_id, parent_id):
            self.trials_used += 1
            extension = None if candidate.strip() == BASELINE_EXTENSION.strip() else candidate
            receipt = measurements.read(prompt, extension)
            reward = receipt["search_reward"]
            if reward is None:
                raise SearchNoSubmission(receipt["outcome"])
            return SearchTrialFeedback(
                candidate_id, adapter.candidate_digest(candidate), reward, diagnostics=receipt
            )

    result = MetaHarnessOptimizer(
        artifact_adapter=adapter,
        proposer=proposer,
        objective=objective,
        iterations=OUTER_ROUNDS,
        allow_unscored_baseline=True,
    ).optimize(BASELINE_EXTENSION, budget=TrialBudget(1 + OUTER_ROUNDS), run_trial=Trials())
    return dict(result.search_record)


def _gepa_search(prompt, measurements, reflection, settings, *, replay_first_proposal=None):
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    class Sampler:
        def sample(self, candidate, problem):
            try:
                guidance = validate_prompt_text(candidate)
            except (ValueError, UnicodeError):
                return TaskSample(completion=json.dumps({"outcome": "invalid_prompt"}))
            if not guidance:
                return TaskSample(completion=json.dumps({"outcome": "invalid_prompt"}))
            return TaskSample(completion=json.dumps(measurements.read(guidance)))

    def score(_example, completion):
        receipt = json.loads(completion)
        reward = receipt.get("search_reward")
        if reward is not None and reward <= UNSCORED_FITNESS:
            raise ValueError("Public ALE reward is outside the matched fitness range")
        return (UNSCORED_FITNESS if reward is None else reward), completion

    task = {"problem": "Evaluate the bound ALE task with the five-round public solver protocol."}
    _, metadata = optimize_text(
        seed_text=prompt,
        trainset=[task],
        valset=[task],
        task_llm=Sampler(),
        reflection_llm=reflection,
        score_fn=score,
        budget=ComputeBudget.from_config(settings["budget"]),
        steps=OUTER_ROUNDS,
        batch_size=1,
        optimizer_config=settings["engine"],
        replay_first_proposal=replay_first_proposal,
    )
    return metadata


def run_search(
    *,
    output,
    identity,
    method,
    prompt,
    settings,
    model,
    measure,
    optimizer=None,
    recovery: GepaRecovery | None = None,
):
    """Run one arm in a new directory; measure returns only public receipt data."""
    if method not in {"gepa", "meta_harness"}:
        raise ValueError("Expected gepa or meta_harness")
    if recovery is not None:
        if method != "gepa" or settings["engine"].get("reflection_strategy") != "json_prompt":
            raise ValueError("Matched proposal recovery requires GEPA JSON reflection")
        identity = identity | {"gepa_recovery": recovery.origin}
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "manifest.json", identity | {"method": method, "optimizer": optimizer})
    measurements = _Measurements(output, identity, measure, recovery)
    baseline = measurements.read(prompt)
    if method == "gepa":
        details = _gepa_search(
            prompt,
            measurements,
            model,
            settings,
            replay_first_proposal=recovery.proposal if recovery is not None else None,
        )
    else:
        details = _meta_search(prompt, measurements, model, settings["objective"])
    receipts = measurements.finished()
    eligible = [row for row in receipts if row["search_reward"] is not None]
    winner = max(eligible, key=lambda row: row["search_reward"], default=None)
    completed_rounds = sum(len(row["rounds"]) for row in receipts)
    reused_rounds = identity.get("baseline_recovery", {}).get("reused_rounds", 0)
    if recovery is not None:
        reused_rounds = len(baseline["rounds"])
        if recovery.candidate_prefix is not None and len(receipts) > 1:
            reused_rounds += len(recovery.candidate_prefix["rounds"])
    result = {
        "task": identity["task"],
        "method": method,
        "outer_round_budget": OUTER_ROUNDS,
        "solver_rounds_per_measurement": SOLVER_ROUNDS,
        "solver_measurements": len(receipts),
        "solver_rounds_completed": completed_rounds,
        "reused_solver_rounds": reused_rounds,
        "new_solver_rounds": completed_rounds - reused_rounds,
        "measurement_requests": measurements.requests,
        "baseline": baseline["measurement_id"],
        "public_selected": winner["measurement_id"] if winner else None,
        "measurements": receipts,
    }
    if recovery is not None:
        result["reused_proposals"] = 1
    # Engine internals can contain an unscored fitness sentinel; public scores
    # and eligibility come only from receipts, never from that sentinel.
    write_json(output / "method.json", details)
    write_json(output / "summary.json", result)
    return result


def _experiment_config(recipe, task, solver, output, *, resume_prefix=None):
    from alphadiana.workflows.config.experiment_config import ExperimentConfig

    # Use typed construction so model-produced prompts are never expanded as
    # configuration variables (Diana's file loader expands $VAR and ${VAR}).
    return ExperimentConfig(
        agent_name="pi",
        agent_version="1.5.0",
        agent_config=solver | {"api_key": os.environ["ALE_SOLVER_API_KEY"]},
        benchmark_name="ale_bench",
        benchmark_config=recipe["benchmark"] | {"problem_ids": [task]},
        scorer_name="ale_bench",
        scorer_config=recipe["scorer"],
        output_dir=str(output),
        num_samples=1,
        max_concurrent=1,
        redo_all=False,
        task_retries=0,
        ale_feedback=recipe["ale_feedback"]
        | ({"resume_prefix": resume_prefix} if resume_prefix is not None else {}),
    )


def _measure(recipe, task, solver, prompt, extension, root, *, resume_prefix=None):
    from alphahebe.integrations.diana.runtime.native import native_harness

    with TemporaryDirectory(prefix="hebe-ale-extension-") as directory:
        agent = solver | {"system_prompt": prompt}
        if extension is not None:
            path = Path(directory)
            path.chmod(0o755)
            (path / ENTRY).write_text(extension, encoding="utf-8")
            (path / ENTRY).chmod(0o644)
            agent.update(
                candidate_root=str(path),
                candidate_entry=ENTRY,
                candidate_digest=native_harness().tree_digest(path),
            )
        return measure_harness(
            _experiment_config(recipe, task, agent, root / "diana", resume_prefix=resume_prefix),
            audit_path=root / "private-audit.json",
        )


def _validated_recipe(path):
    recipe = json.loads(Path(path).read_text())
    if set(recipe) != {"solver", "benchmark", "scorer", "ale_feedback", "gepa", "meta_harness"}:
        raise ValueError(
            "Expected one shared solver and Diana ALE recipe for GEPA and Meta-Harness"
        )
    if recipe["ale_feedback"] != {"rounds": SOLVER_ROUNDS, "parallel_judges": 1}:
        raise ValueError("Matched ALE requires five inner rounds, one measurement at a time")
    if recipe["benchmark"].get("lite_version") is not False or "problem_ids" in recipe["benchmark"]:
        raise ValueError("Use official full splits; --task selects one Lite task")
    scorer = recipe["scorer"]
    if (
        scorer.get("evaluation_mode") != "private"
        or scorer.get("submission_source") != "workspace"
        or scorer.get("record_case_results") is not True
    ):
        raise ValueError(
            "Use workspace submissions with full public receipts and separate private judging"
        )
    solver = recipe["solver"]
    if {
        "image",
        "api_base",
        "api_key",
        "candidate_root",
        "candidate_entry",
        "candidate_digest",
    } & set(solver):
        raise ValueError("Solver image, endpoint and candidate bindings belong to the runner")
    if not (prompt := solver.get("system_prompt")) or validate_prompt_text(prompt) != prompt:
        raise ValueError("Set one nonempty, canonical solver baseline system prompt")
    reflection = recipe["gepa"]["reflection"]
    if (
        reflection.get("temperature") != 1
        or reflection.get("top_p") != 0.95
        or "request_timeout_s" not in reflection
        or reflection["request_timeout_s"] is not None
        or "wall_time_s" not in recipe["gepa"]["budget"]
        or recipe["gepa"]["budget"]["wall_time_s"] is not None
        or reflection.get("model") != solver.get("model")
        or set(recipe["gepa"]["engine"]) & {"evaluation", "run_dir", "resume"}
    ):
        raise ValueError(
            "Matched GEPA requires shared sampling, explicit null deadlines and sequential search"
        )
    return recipe


def _endpoint(value):
    parsed = urlsplit(value or "")
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or (parsed.username is not None or parsed.query or parsed.fragment)
    ):
        raise ValueError("Explicit HTTP(S) model endpoint required, without embedded credentials")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--method", choices=("gepa", "meta_harness"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solver-image", required=True)
    parser.add_argument("--solver-api-base", required=True)
    parser.add_argument("--reflection-base-url")
    parser.add_argument("--proposer-base-url")
    parser.add_argument("--sdk-path", type=Path)
    parser.add_argument("--sdk-lock-path", type=Path)
    parser.add_argument("--resume-baseline-from", type=Path, metavar="FAILED_OUTPUT")
    parser.add_argument("--resume-baseline-receipt-sha256")
    parser.add_argument("--resume-gepa-from", type=Path, metavar="FAILED_OUTPUT")
    parser.add_argument("--resume-gepa-baseline-sha256", metavar="DIANA_JSONL_SHA256")
    parser.add_argument("--resume-gepa-proposal-sha256", metavar="PROMPT_UTF8_SHA256")
    parser.add_argument("--resume-gepa-candidate-from", type=Path, metavar="FAILED_OUTPUT")
    parser.add_argument("--resume-gepa-candidate-receipt-sha256", metavar="DIANA_JSONL_SHA256")
    args = parser.parse_args()
    if bool(args.resume_baseline_from) != bool(args.resume_baseline_receipt_sha256):
        parser.error("Provide both --resume-baseline-from and --resume-baseline-receipt-sha256")
    gepa_flags = (
        args.resume_gepa_from,
        args.resume_gepa_baseline_sha256,
        args.resume_gepa_proposal_sha256,
    )
    if any(gepa_flags) and (
        not all(gepa_flags) or args.method != "gepa" or args.resume_baseline_from is not None
    ):
        parser.error("GEPA recovery needs all three --resume-gepa-* flags and no baseline recovery")
    if bool(args.resume_gepa_candidate_from) != bool(args.resume_gepa_candidate_receipt_sha256) or (
        args.resume_gepa_candidate_from is not None and not all(gepa_flags)
    ):
        parser.error("Candidate round recovery requires both candidate flags and GEPA recovery")
    if any(
        archive is not None and args.output.resolve().is_relative_to(archive.resolve())
        for archive in (
            args.resume_gepa_from,
            args.resume_baseline_from,
            args.resume_gepa_candidate_from,
        )
    ):
        parser.error("Recovery output must be outside the original archive")

    from alphahebe.integrations.diana.runtime.native import native_harness
    from alphahebe.integrations.diana.runtime.provenance import verify_runtime

    recipe = _validated_recipe(args.config)
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory for each method and task")
    solver_key = os.environ.get("ALE_SOLVER_API_KEY", "").strip()
    optimizer_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not solver_key or not optimizer_key or solver_key == optimizer_key:
        raise ValueError(
            "Set separate ALE_SOLVER_API_KEY (scoped to the sandbox) and OPENAI_API_KEY"
        )
    provenance = verify_runtime()
    solver = recipe["solver"] | {
        "image": args.solver_image,
        "api_base": _endpoint(args.solver_api_base),
    }
    native_harness().validate_config(solver, harness="pi")
    identity = {
        "task": args.task,
        "solver": solver,
        "benchmark": recipe["benchmark"],
        "scorer": recipe["scorer"],
        "ale_feedback": recipe["ale_feedback"],
        "runtime": provenance,
        "recipe_sha256": digest(recipe),
        "experiment_source_sha256": experiment_source_digest(Path(__file__).resolve().parent),
    }
    recovery = None
    if args.resume_baseline_from is not None:
        from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark

        from examples.text_opt_methods.harness_optimization.ale.recovery import (
            load_baseline_recovery,
        )

        (task,) = ALEBenchBenchmark().load_tasks(recipe["benchmark"] | {"problem_ids": [args.task]})
        recovery = load_baseline_recovery(
            args.resume_baseline_from,
            identity=identity,
            method=args.method,
            task=task,
            receipt_sha256=args.resume_baseline_receipt_sha256,
        )
        identity["baseline_recovery"] = recovery.origin
    settings = recipe[args.method]
    if args.method == "gepa":
        from alphahebe.integrations.providers.gepa_provenance import backend_identity
        from alphahebe.integrations.providers.openai import OpenAIMessageLLM
        from alphahebe.optimization.methods.text.gepa.engine import validate_options

        ComputeBudget.from_config(settings["budget"])
        validate_options(settings["engine"], batch_size=1)
        model = OpenAIMessageLLM(
            **(settings["reflection"] | {"base_url": _endpoint(args.reflection_base_url)})
        )
        optimizer_identity = {"reflection": model.run_identity, "gepa": backend_identity()}
    else:
        from alphahebe.integrations.pi.proposer import PiCodeProposer

        proposer = copy.deepcopy(settings["proposer"])
        if proposer.pop("kind") != "pi" or args.sdk_path is None or args.sdk_lock_path is None:
            raise ValueError("Meta-Harness requires a pinned Pi SDK path and lockfile")
        proposer["runtime"].update(
            base_url=_endpoint(args.proposer_base_url),
            sdk_path=args.sdk_path,
            sdk_lock_path=args.sdk_lock_path,
        )
        proposer["api_reference"] = "pi"
        model = PiCodeProposer(workspace=args.output / "proposer", **proposer)
        optimizer_identity = model.identity

    gepa_recovery = None
    if args.resume_gepa_from is not None:
        from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark

        from examples.text_opt_methods.harness_optimization.ale.gepa_recovery import (
            load_gepa_recovery,
        )

        (task,) = ALEBenchBenchmark().load_tasks(recipe["benchmark"] | {"problem_ids": [args.task]})
        gepa_recovery = load_gepa_recovery(
            args.resume_gepa_from,
            identity=identity,
            optimizer=optimizer_identity,
            task=task,
            baseline_sha256=args.resume_gepa_baseline_sha256,
            proposal_sha256=args.resume_gepa_proposal_sha256,
            candidate_checkpoint=args.resume_gepa_candidate_from,
            candidate_receipt_sha256=args.resume_gepa_candidate_receipt_sha256,
        )

    def measure(prompt, extension, root):
        prefix = None
        if recovery and root.name == "measurement-00":
            prefix = recovery.prefix
        if gepa_recovery and root.name == "measurement-01":
            if prompt != gepa_recovery.proposal or extension is not None:
                raise RuntimeError("Candidate round recovery requires the archived GEPA prompt")
            prefix = gepa_recovery.candidate_prefix
        return _measure(recipe, args.task, solver, prompt, extension, root, resume_prefix=prefix)

    result = run_search(
        output=args.output,
        identity=identity,
        method=args.method,
        prompt=solver["system_prompt"],
        settings=settings,
        model=model,
        optimizer=optimizer_identity,
        measure=measure,
        recovery=gepa_recovery,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

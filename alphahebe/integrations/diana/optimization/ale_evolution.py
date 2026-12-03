"""Carry public-best source between native Diana ALE feedback blocks."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from collections.abc import Mapping
from dataclasses import replace

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.benchmarks.ale_bench import revision_record
from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor
from alphahebe.integrations.diana.harnesses.pi_workflow import PiWorkflowDianaExecutor
from alphahebe.integrations.diana.runtime.execution import DianaExecutor

_PUBLIC_FIELDS = {
    "evaluation_mode",
    "absolute_score",
    "judge_result",
    "allow_score_non_ac",
    "score_type",
    "public_seed_count",
    "case_results",
    "source_sha256",
    "reported_case_count",
    "submission_source",
}


def validate_ale_evolution(config):
    if config.get("solution_start", "original") not in ("original", "best"):
        raise ValueError("ALE solution_start must be original or best")
    if "solution_rounds" in config:
        raise ValueError("ALE uses ale_feedback.rounds, not math solution_rounds")
    for authority in ("search", "promotion"):
        if authority not in config:
            continue
        cfg = config[authority]["configuration"]
        feedback = cfg.get("ale_feedback", {})
        problems = cfg.get("benchmark_config", {}).get("problem_ids", [])
        if (
            cfg.get("benchmark_name") != "ale_bench"
            or cfg.get("scorer_name") != "ale_bench"
            or not isinstance(problems, (list, tuple))
            or len(problems) != 1
            or not isinstance(problems[0], str)
            or not problems[0]
            or not isinstance(feedback, Mapping)
            or type(feedback.get("rounds")) is not int
            or feedback["rounds"] < 1
            or cfg.get("num_samples", 1) != 1
            or cfg.get("task_retries", 0) != 0
        ):
            raise ValueError("ALE best requires one task/sample and native feedback rounds")
        if {"initial_solution", "solution_start"} & feedback.keys():
            raise ValueError("measurement.solution_start owns ALE continuation")


class ALEEvolution:
    """Use the native solver/judge loop; persist only eligible public continuation."""

    def __init__(
        self, output_root, envelope, *, solution_start="best", inherit_solution=True, **kwargs
    ):
        validate_ale_evolution(
            {
                "solution_start": solution_start,
                "search": {"configuration": envelope.configuration},
            }
        )
        if type(inherit_solution) is not bool:
            raise ValueError("ALE inherit_solution must be boolean")
        super().__init__(output_root, envelope, **kwargs)
        self.solution_start = solution_start
        self.inherit_solution = inherit_solution and solution_start == "best"
        self._solution_lock = threading.Lock()
        self.identity["ale_evolution"] = {
            "solution_start": solution_start,
            "inherit_solution": self.inherit_solution,
        }
        self.evaluator_digest = digest(self.identity)

    def _context(self, execution):
        if not isinstance(execution, str) or re.fullmatch("[a-f0-9]{32}", execution) is None:
            raise ValueError("Invalid best ALE execution")
        folder = self.root / execution
        result = json.loads((folder / "result.json").read_text())
        lines = (folder / "traces" / f"{execution}.jsonl").read_text().splitlines()
        (native,) = [json.loads(line) for line in lines if line]
        count = self.envelope.configuration["ale_feedback"]["rounds"]
        row = revision_record(native, count)
        if result["records"] != [row]:
            raise ValueError("Saved ALE result differs from its public transcript")
        problem = self.envelope.configuration["benchmark_config"]["problem_ids"][0]
        if row["task_id"] != f"ale_bench_{problem}" or row["sample_index"] != 0:
            raise ValueError("Best ALE source belongs to a different task/sample")
        if row["selected_round"] is None:
            return None
        number = row["selected_round"]
        public = native["metadata"]["ale_feedback"]["rounds"][number - 1]["public"]
        artifacts = folder / "traces" / execution / "artifacts"
        relative = native["artifact_manifest"]["files"]["workspace_files"][
            f"round-{number}/solution.cpp"
        ]
        path = artifacts / relative
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(artifacts.resolve())
        ):
            raise ValueError("Best ALE source escaped its execution artifacts")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != public["source_sha256"]:
            raise ValueError("Saved ALE source differs from its public judge receipt")
        return {
            "execution": execution,
            "execution_digest": digest({"result": result, "native": native}),
            "reward": row["score"],
            "initial_solution": {
                "task_id": row["task_id"],
                "source": content.decode("utf-8"),
                "public": {key: value for key, value in public.items() if key in _PUBLIC_FIELDS},
            },
        }

    def _prior_solution(self):
        path = self.root / "best-solution.json"
        if not path.exists():
            if any(self.root.glob("*/result.json")):
                raise ValueError("Best ALE state is missing; reconcile before continuing")
            write_json(path, {"evaluator_digest": self.evaluator_digest, "best": None})
        state = json.loads(path.read_text())
        if state["evaluator_digest"] != self.evaluator_digest:
            raise ValueError("Saved ALE continuation has a different evaluation binding")
        best = state["best"]
        if best is None:
            return None
        context = self._context(best["execution"])
        if context is None or context["execution_digest"] != best["execution_digest"]:
            raise ValueError("Saved best ALE evidence changed")
        return context

    def _execute_material(self, payload, material, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        with self._solution_lock:
            prior = self._prior_solution() if self.inherit_solution else None
            cfg = copy.deepcopy(dict(self.envelope.configuration))
            cfg["ale_feedback"]["solution_start"] = self.solution_start
            if prior is not None:
                cfg["ale_feedback"]["initial_solution"] = prior["initial_solution"]
            executor = DianaExecutor(
                self.root,
                replace(self.envelope, configuration=cfg),
                python=self.python,
                gpu=self.gpu,
                library_path=self.library_path,
            )
            evidence, result = executor._run_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )
            if self.inherit_solution and evidence.status == "complete" and result is not None:
                (reference,) = evidence.trajectory_refs
                if not reference.startswith("diana://"):
                    raise ValueError("ALE continuation requires a native Diana execution")
                current = self._context(reference[8:])
                if current is not None and (prior is None or current["reward"] > prior["reward"]):
                    write_json(
                        self.root / "best-solution.json",
                        {
                            "evaluator_digest": self.evaluator_digest,
                            "best": {
                                key: current[key] for key in ("execution", "execution_digest")
                            },
                        },
                    )
            return replace(evidence, evaluator_digest=self.evaluator_digest)


class ALESourceEvolutionExecutor(ALEEvolution, HarnessSourceDianaExecutor):
    pass


class ALEConfigurationEvolutionExecutor(ALEEvolution, DianaExecutor):
    pass


class ALEWorkflowEvolutionExecutor(ALEEvolution, PiWorkflowDianaExecutor):
    pass

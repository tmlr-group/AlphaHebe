"""Sequential, budgeted same-task solves over immutable harness candidates.

Each round is a real Diana execution with the original scorer. The configured
block start uses the upstream seed or the best prior search solution. Only
public score/correctness feedback crosses rounds and harness boundaries.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.benchmarks.math_round import NAME
from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor
from alphahebe.integrations.diana.harnesses.pi_workflow import PiWorkflowDianaExecutor
from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback
from alphahebe.integrations.diana.runtime.execution import DianaExecutor
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.optimization.evidence.search import SearchNoSubmission


def validate_math_evolution(config):
    rounds = config.get("solution_rounds")
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Math solution_rounds must be a positive integer")
    if config.get("solution_start", "original") not in ("original", "best"):
        raise ValueError("Math solution_start must be original or best")
    for authority in ("search", "promotion"):
        if authority not in config:
            continue
        cfg = config[authority]["configuration"]
        if (
            cfg.get("benchmark_name") != "evox_problems"
            or cfg.get("scorer_name") != "evox_problems"
        ):
            raise ValueError("Math evolution requires the original evox_problems benchmark/scorer")
        problems = cfg.get("benchmark_config", {}).get("problems", [])
        if len(problems) != 1 or not problems[0].get("path", "").startswith("benchmarks/math/"):
            raise ValueError("Math evolution requires one explicit SkyDiscover math task")
        if cfg.get("num_samples", 1) != 1 or cfg.get("task_retries", 0) != 0:
            raise ValueError("Sequential solves require one sample and no automatic task retries")
        if "hebe_continuation" in cfg.get("benchmark_config", {}):
            raise ValueError("The trusted block driver owns solution continuation")


class MathEvolution:
    """Shared block execution for source, configuration and compiled workflow targets."""

    def __init__(self, *args, rounds, solution_start="original", recover_failures=False, **kwargs):
        if solution_start not in ("original", "best"):
            raise ValueError("Math solution_start must be original or best")
        super().__init__(*args, **kwargs)
        self.rounds = rounds
        self.recover_failures = recover_failures
        self.solution_start = solution_start
        self._solution_lock = threading.Lock()
        self.identity.update(
            math_evolution={
                "rounds": rounds,
                "restart": "upstream_seed" if solution_start == "original" else "best_solution",
            }
        )
        self.evaluator_digest = digest(self.identity)

    def _prior_solution(self):
        path = self.root / "best-solution.json"
        if self.solution_start == "original":
            return None
        if not path.exists():
            for result_path in self.root.glob("*/result.json"):
                result = json.loads(result_path.read_text())
                if result.get("has_valid_solution"):
                    raise ValueError("Best math solution state is missing")
            return None
        state = json.loads(path.read_text())
        if state["evaluator_digest"] != self.evaluator_digest:
            raise ValueError("Saved math solution belongs to a different evaluation binding")
        block_id = state["block"]
        if (
            not isinstance(block_id, str)
            or len(block_id) != 32
            or any(ch not in "0123456789abcdef" for ch in block_id)
        ):
            raise ValueError("Invalid best math solution block")
        result = json.loads((self.root / block_id / "result.json").read_text())
        if digest({"block": block_id, "result": result}) != state["execution_digest"]:
            raise ValueError("Saved best math solution differs from its recorded result")
        valid = [
            r for r in result["math_rounds"] if r.get("correct") is True and r.get("predicted")
        ]
        row = max(valid, key=lambda r: float(r["score"]))
        return {
            "task_id": row["task_id"],
            "source": row["predicted"],
            "score": float(row["score"]),
            "correct": True,
        }

    def _save_best(self, block_id, result, best, prior):
        if (
            self.solution_start == "best"
            and best is not None
            and (prior is None or float(best["score"]) > prior["score"])
        ):
            write_json(
                self.root / "best-solution.json",
                {
                    "evaluator_digest": self.evaluator_digest,
                    "block": block_id,
                    "execution_digest": digest({"block": block_id, "result": result}),
                },
            )

    def _execute_material(self, payload, material, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        with self._solution_lock if self.solution_start == "best" else nullcontext():
            return self._measure_block(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )

    def _measure_block(self, payload, material, *, candidate_id, timeout_s=None):
        started = time.monotonic()
        limits = [x for x in (timeout_s, self.envelope.timeout_seconds) if x is not None]
        deadline = Deadline(min(limits) if limits else None)
        block_id = uuid4().hex
        block_root = self.root / block_id
        block_root.mkdir(mode=0o700)
        best = None
        prior = self._prior_solution()
        continuation = prior
        if self.solution_start == "best":
            write_json(block_root / "start.json", {"continuation": prior})
        receipts, records, costs = [], [], []
        problem = self.envelope.configuration["benchmark_config"]["problems"][0]
        task_id = "evox_" + problem.get("id", Path(problem["path"]).name)
        for index in range(self.rounds):
            cfg = copy.deepcopy(dict(self.envelope.configuration))
            cfg["benchmark_name"] = NAME
            if continuation is not None:
                cfg["benchmark_config"]["hebe_continuation"] = continuation
            envelope = replace(
                self.envelope,
                configuration=cfg,
                imports=tuple(
                    dict.fromkeys(
                        (
                            *self.envelope.imports,
                            "alphahebe.integrations.diana.benchmarks.math_round",
                        )
                    )
                ),
            )
            executor = DianaExecutor(block_root / f"round-{index + 1:03d}", envelope)
            evidence, result = executor._run_material(
                payload,
                material,
                candidate_id=f"{candidate_id}-solve-{index + 1}",
                **deadline.kwargs(),
            )
            costs.append(evidence.cost)
            receipts.append({"round": index + 1, "evidence": asdict(evidence)})
            if self.solution_start == "best" and index == 0:
                receipts[-1]["initial_continuation_digest"] = digest(prior)
            write_json(block_root / "rounds.json", receipts)
            if evidence.status != "complete" or result is None:
                if self.recover_failures and evidence.status == "failed":
                    # Keep this failed slot and its cost. The next independent
                    # slot starts from the last valid program, never this failed
                    # attempt and never a refilled allowance.
                    continue
                # Preserve completed receipts. Never turn an infrastructure failure
                # into a low score, refill its solve slot, or silently replay it.
                raise RuntimeError(f"Math solve {index + 1} failed; receipts: {block_root}")
            if len(result["records"]) != 1:
                raise ValueError("Math round did not execute exactly one task/sample")
            row = result["records"][0]
            if row["task_id"] != task_id or row.get("sample_index", 0) != 0:
                raise ValueError("Math task/sample identity changed within the block")
            records.append(row)
            valid = row.get("correct") is True and bool(row.get("predicted"))
            if valid and (best is None or float(row["score"]) > float(best["score"])):
                best = row
            continuation = {
                "task_id": task_id,
                "source": best["predicted"] if best else None,
                "score": float(best["score"] if best else row["score"]),
                "correct": best is not None,
            }
            if prior is not None and (best is None or prior["score"] >= float(best["score"])):
                continuation = prior
        selected = best or (records[-1] if records else None)
        result = {
            "runtime": self.runtime,
            "records": [selected] if selected is not None else [],
            "math_rounds": records,
            "has_valid_solution": best is not None,
            "round_receipts": receipts,
            "math_round_slots": [
                r["round"] for r in receipts if r["evidence"]["status"] == "complete"
            ],
        }
        write_json(block_root / "result.json", result)
        self._save_best(block_id, result, best, prior)
        return ExecutionEvidence(
            candidate_id,
            "complete" if selected is not None else "failed",
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            evaluator_digest=self.evaluator_digest,
            execution_digest=digest({"block": block_id, "result": result}),
            score=float(selected["score"]) if selected is not None else None,
            rewards=(float(selected["score"]),) if selected is not None else (),
            error=None
            if selected is not None
            else "SearchNoSubmission: All math solve slots failed; no official score",
            successes=(best is not None,),
            trajectory_refs=(f"diana://{block_id}",),
            cost=ExecutionCost(
                **{
                    key: sum(getattr(cost, key) for cost in costs)
                    for key in ("prompt_tokens", "completion_tokens", "model_calls", "tool_calls")
                },
                wall_seconds=time.monotonic() - started,
            ),
        )

    def continue_block(self, payload, *, candidate_id, block, binding, journal):
        """Continue explicitly bound remaining slots of one interrupted block."""
        from alphahebe.integrations.diana.optimization.math_continuation import (
            continue_math_rounds,
            read_partial_block,
            validate_continuation_progress,
            write_continuation_progress,
        )

        if self.envelope.timeout_seconds is not None:
            raise ValueError("Math recovery cannot reset a persisted block deadline")
        artifact_digest = hashlib.sha256(payload.content).hexdigest()
        rows, receipts = read_partial_block(
            block,
            binding,
            candidate_id=candidate_id,
            artifact_digest=artifact_digest,
            total_rounds=self.rounds,
        )
        prior = None
        if self.solution_start == "best":
            prior = json.loads((block / "start.json").read_text())["continuation"]
            if receipts[0].get("initial_continuation_digest") != digest(prior):
                raise ValueError("Math block starting solution changed")
        problem = self.envelope.configuration["benchmark_config"]["problems"][0]
        task_id = "evox_" + problem.get("id", Path(problem["path"]).name)
        block_ref = digest({"recovery_block": block.name, "binding": binding})[:32]
        resumed_root = self.root / block_ref
        marker = {
            "schema": "alphahebe.math-continuation-owner.v1",
            "source_block": block.name,
            "binding_digest": digest(binding),
        }
        try:
            resumed_root.mkdir(mode=0o700)
        except FileExistsError:
            marker_path = resumed_root / "owner.json"
            if resumed_root.is_symlink() or not marker_path.is_file() or marker_path.is_symlink():
                raise ValueError("Math continuation output is not owned") from None
            if digest(json.loads(marker_path.read_text())) != digest(marker):
                raise ValueError("Math continuation output identity changed") from None
        else:
            write_json(resumed_root / "owner.json", marker)
        validate_continuation_progress(resumed_root / "rounds.json", journal, len(receipts))
        deadline = Deadline(self.envelope.timeout_seconds)
        with self._staged_candidate(self.materializer.load(payload)) as material:

            def run_round(index, continuation):
                cfg = copy.deepcopy(dict(self.envelope.configuration))
                cfg["benchmark_name"] = NAME
                cfg["benchmark_config"]["hebe_continuation"] = continuation
                envelope = replace(
                    self.envelope,
                    configuration=cfg,
                    imports=tuple(
                        dict.fromkeys(
                            (
                                *self.envelope.imports,
                                "alphahebe.integrations.diana.benchmarks.math_round",
                            )
                        )
                    ),
                )
                executor = DianaExecutor(resumed_root / f"round-{index:03d}", envelope)
                evidence, result = executor._run_material(
                    payload,
                    material,
                    candidate_id=f"{candidate_id}-solve-{index}",
                    **deadline.kwargs(),
                )
                return {"evidence": asdict(evidence), "result": result}

            resumed = continue_math_rounds(
                journal,
                candidate_id=candidate_id,
                task_id=task_id,
                artifact_digest=artifact_digest,
                total_rounds=self.rounds,
                prior_rows=rows,
                prior_receipts=receipts,
                run_round=run_round,
                on_progress=lambda progress: write_continuation_progress(
                    resumed_root / "rounds.json", progress
                ),
                initial_continuation=prior,
                recover_failures=self.recover_failures,
            )
        selected = resumed["best"] or (resumed["rows"][-1] if resumed["rows"] else None)
        result = {
            "runtime": self.runtime,
            "records": [selected] if selected is not None else [],
            "math_rounds": resumed["rows"],
            "has_valid_solution": resumed["best"] is not None,
            "round_receipts": resumed["receipts"],
            "math_round_slots": [
                r["round"] for r in resumed["receipts"] if r["evidence"]["status"] == "complete"
            ],
        }
        result_path = resumed_root / "result.json"
        if result_path.exists():
            if result_path.is_symlink() or digest(json.loads(result_path.read_text())) != digest(
                result
            ):
                raise ValueError("Math continuation result changed")
        else:
            write_json(result_path, result)
        self._save_best(block_ref, result, resumed["best"], prior)
        costs = [r["evidence"]["cost"] for r in resumed["receipts"]]
        return ExecutionEvidence(
            candidate_id,
            "complete" if selected is not None else "failed",
            artifact_digest=artifact_digest,
            evaluator_digest=self.evaluator_digest,
            execution_digest=digest({"block": block_ref, "result": result}),
            score=float(selected["score"]) if selected is not None else None,
            rewards=(float(selected["score"]),) if selected is not None else (),
            error=None
            if selected is not None
            else "SearchNoSubmission: All math solve slots failed; no official score",
            successes=(resumed["best"] is not None,),
            trajectory_refs=(f"diana://{block_ref}",),
            cost=ExecutionCost(
                **{
                    key: sum(c[key] for c in costs)
                    for key in ("prompt_tokens", "completion_tokens", "model_calls", "tool_calls")
                },
                wall_seconds=sum(c["wall_seconds"] for c in costs),
            ),
        )


class MathEvolutionExecutor(MathEvolution, HarnessSourceDianaExecutor):
    """Math rounds with a CAS-backed source harness."""


class MathConfigurationEvolutionExecutor(MathEvolution, DianaExecutor):
    """Math rounds with a prompt or skill configuration artifact."""


class MathWorkflowEvolutionExecutor(MathEvolution, PiWorkflowDianaExecutor):
    """Math rounds with an optimizer-editable compiled Pi workflow."""


class MathEvolutionFeedback(ScoredTrainingFeedback):
    def _result(self, feedback):
        result = super()._result(feedback)
        evidence = self.collector.evidence[feedback.candidate_id]
        ref = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        if digest({"block": ref[8:], "result": result}) != evidence.execution_digest:
            raise ValueError("Math block result differs from its recorded derivation")
        return result

    def __call__(self, feedback):
        result = self._result(feedback)
        if not result["has_valid_solution"]:
            raise SearchNoSubmission("No valid solution in the measured math block")
        # Use the existing allowlisted projection for every round, never raw scorer
        # metadata, gold answers, private paths or arbitrary response metadata.
        projected = super().__call__(feedback)
        projected["solution_rounds"] = [
            self._project({"records": [row]}) for row in result["math_rounds"]
        ]
        return projected


def math_report(executor, evidence, output):
    """Publish curves and the exact selected answer without additional solver calls."""
    rounds = []
    best = None
    elapsed = 0.0
    for item in evidence.values():
        ref = next(ref for ref in item.trajectory_refs if ref.startswith("diana://"))
        result = json.loads((executor.root / ref[8:] / "result.json").read_text())
        if digest({"block": ref[8:], "result": result}) != item.execution_digest:
            raise ValueError("Math report differs from its recorded derivation")
        row_iter = iter(result["math_rounds"])
        for receipt in result["round_receipts"]:
            elapsed += receipt["evidence"]["cost"]["wall_seconds"]
            if receipt["evidence"]["status"] != "complete":
                rounds.append(
                    {
                        "solve": len(rounds) + 1,
                        "score": None,
                        "valid": None,
                        "status": "failed",
                        "best_score": best["score"] if best else None,
                        "solver_wall_seconds": elapsed,
                    }
                )
                continue
            row = next(row_iter)
            if row.get("correct") is True and (best is None or row["score"] > best["score"]):
                best = row
            rounds.append(
                {
                    "solve": len(rounds) + 1,
                    "score": row["score"],
                    "valid": row.get("correct") is True,
                    "best_score": best["score"] if best else None,
                    "solver_wall_seconds": elapsed,
                }
            )
        if next(row_iter, None) is not None:
            raise ValueError("Math result has more rows than completed receipts")
    if best is not None:
        source = best["predicted"]
        (output / "selected-answer.txt").write_text(source, encoding="utf-8")
    return {
        "solves": len(rounds),
        "curve": rounds,
        "selected_answer_sha256": hashlib.sha256(best["predicted"].encode()).hexdigest()
        if best
        else None,
    }

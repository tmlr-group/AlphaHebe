"""Constructed packing collector checks YAML source search with numeric evidence.

The trusted fixture runs actual packing source and measures its geometry. It does
not exercise Docker or the pinned official predicate; their integration tests
own those contracts.
"""

import hashlib
import json
import math
import subprocess
import sys

import pytest
import yaml

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.workflows.fixed.runtime import run_pipeline


def packing_source(radius):
    return f"""import json
def run_packing():
    centers = [[0.1 + 0.2*i, 0.1 + 0.2*j] for i in range(5) for j in range(5)]
    return [centers + [[0.02, 0.02]], [{radius}] * 25 + [0.01], 999999999]
print(json.dumps(run_packing()))
"""


class PackingExecutor:
    """Trusted test collector: actual source execution, no binary agreement."""

    calls = []

    def __init__(self, *, envelope, materializer, output_root):
        self.envelope, self.materializer, self.root = envelope, materializer, output_root
        self.identity = {
            "fixture": "constructed-numeric-packing",
            "source_revision": materializer.revision,
            **envelope.public_identity(),
        }

    def execute(self, payload, *, candidate_id, timeout_s=None):
        tree = self.materializer.load(payload)
        source = self.materializer.export(tree, self.root / candidate_id)
        measured = subprocess.run(
            [sys.executable, str(source / "solver.py")],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            cwd=source,
        )
        centers, radii, _reported_sum = json.loads(measured.stdout)
        assert len(centers) == len(radii) == 26
        for index, (center, radius) in enumerate(zip(centers, radii, strict=True)):
            assert radius >= 0 and all(radius <= coordinate <= 1 - radius for coordinate in center)
            for other in range(index):
                assert math.dist(center, centers[other]) >= radius + radii[other] - 1e-6
        score = sum(radii)
        type(self).calls.append((self.envelope.configuration["benchmark_name"], score))
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            evaluator_digest=digest(self.identity),
            execution_digest=digest([candidate_id, score]),
            score=score,
            rewards=(score,),
            trajectory_refs=(f"constructed://packing/{candidate_id}",),
        )


class PackingSession:
    identity = {"backend": "constructed-yaml-packing-protocol"}
    calls = 0

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.calls += 1
        handlers = {tool.name: tool.handler for tool in tools}
        handlers["evaluate_candidate"]({"candidate_id": "baseline"})
        step = handlers["begin_parent_iteration"]({"parent_id": "baseline"})
        diagnosis = handlers["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "The measured packing leaves room between the circles.",
                "hypothesis": "Larger radii can increase the sum while preserving feasibility.",
                "proposed_change": "Increase the grid circles from 0.04 to 0.08.",
                "validation_plan": "Run the packing and measure the independent geometric checks.",
            }
        )["diagnosis_id"]
        candidate = handlers["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": {"solver.py": packing_source(0.08)},
                "diagnosis_id": diagnosis,
                "rationale": "Use the measured space between grid circles",
            }
        )["candidate_id"]
        result = handlers["evaluate_candidate"]({"candidate_id": candidate})
        assert result["search_score"]["repair_fraction"] is None
        assert result["search_score"]["extra_count"] is None
        assert result["preservation_audit"]["status"] == "not_run"
        assert (
            handlers["begin_parent_iteration"]({"parent_id": candidate})["reason"]
            == "max_iterations"
        )
        return OptimizerSessionResult("done", {}, (), self.identity)


def test_yaml_numeric_source_packing_has_no_classification_requirement(tmp_path):
    active = tmp_path / "active"
    active.mkdir()
    baseline = packing_source(0.04)
    (active / "solver.py").write_text(baseline)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(active), *args], text=True).strip()

    git("init", "-q")
    git("add", "solver.py")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "seed",
    )
    executor = {
        "factory": f"{__name__}:PackingExecutor",
        "inject": {
            "envelope": "envelope",
            "materializer": "materializer",
            "output_root": "output_root",
        },
    }
    leaf = {
        "envelope": {
            "configuration": {"benchmark_name": "constructed-packing", "scorer_name": "sum-radii"}
        },
        "executor": executor,
    }
    data = {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "packing-source-yaml", "output": str(tmp_path / "run")},
        "models": {
            "optimizer": {
                "provider": "test",
                "model": "unused",
                "api_key_env": "UNUSED_FIXTURE_KEY",
            }
        },
        "task": {
            "adapter": "diana",
            "objective": "Maximize the sum of radii of 26 circles in the unit square.",
            "options": {
                "splits": {"train": {"packing": leaf}, "selection": {"packing": leaf}},
                "promotion": leaf,
            },
        },
        "candidate": {
            "kind": "source",
            "options": {
                "setup": {
                    "factory": "alphahebe.workflows.fixed.tasks.diana:source_candidate",
                    "kwargs": {
                        "workspace": str(active),
                        "revision": git("rev-parse", "HEAD"),
                        "mutable_files": ["solver.py"],
                    },
                    "inject": {
                        "repository": "repository",
                        "run_id": "run_id",
                        "output": "output",
                        "resume": "resume",
                    },
                }
            },
        },
        "search": {
            "method": "meta-harness",
            "iterations": 1,
            "max_trials": 4,
            "revision": {"strategy": "sequential-repair", "max_revisions": 0},
            "scoring": {"quality_direction": "maximize"},
            "batches": {"reflection_size": 1, "extra_size": 0, "use_merge": False},
        },
        "acceptance": {"promotion": "independent"},
    }
    path = tmp_path / "packing.yaml"
    path.write_text(yaml.safe_dump(data))
    PackingExecutor.calls.clear()
    session = PackingSession()
    result = run_pipeline(path, session=session)
    assert result["selected"] == "candidate-0001"
    assert result["search_score"] == pytest.approx(2.01)
    assert result["acceptance"]["promoted"]
    assert result["acceptance"]["before"] == pytest.approx(1.01)
    assert result["acceptance"]["after"] == pytest.approx(2.01)
    assert result["trials_used"] == 4
    assert (active / "solver.py").read_text() == baseline
    assert git("status", "--porcelain") == ""
    spent = len(PackingExecutor.calls)
    data["run"]["resume"] = True
    path.write_text(yaml.safe_dump(data))
    assert run_pipeline(path, session=session) == result
    assert len(PackingExecutor.calls) == spent and session.calls == 1

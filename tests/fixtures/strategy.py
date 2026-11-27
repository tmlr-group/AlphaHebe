"""Constructed generic measurements and legacy protocol labels for feature tests."""

import copy
from dataclasses import asdict

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult


def choice_id(method):
    return {"gepa": "coverage", "meta-harness": "agent"}.get(method, method)


class Components:
    def files(self, candidate):
        return dict(candidate)

    def candidate_digest(self, candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        assert set(parent) == set(files)
        return dict(files)


def score(candidate, task):
    a, b = candidate["a"] == "improved", candidate["b"] == "improved"
    if task == "train":
        return 0.1 + 0.2 * (a + b)
    if a and b:
        return 1.0
    if a:
        return 1.0 if int(task) < 3 else 0.0
    if b:
        return 0.0 if int(task) < 3 else 1.0
    return 0.5


class BatchTrials:
    def __init__(self, scoring=score):
        self.calls = []
        self.scoring = scoring

    @property
    def trials_used(self):
        return len(self.calls)

    def run(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        scores = [self.scoring(candidate, task) for task in batch.example_ids]
        self.calls.append((copy.deepcopy(candidate), batch, candidate_id, parent_id))
        return SearchTrialFeedback(
            candidate_id,
            digest(candidate),
            sum(scores) / len(scores),
            diagnostics={
                "batch": asdict(batch),
                "scores": scores,
                "evidence_ids": [f"{candidate_id}/{i}" for i in range(len(scores))],
                "examples": [
                    {"task_id": t, "target": "train-only-target"} for t in batch.example_ids
                ],
            },
        )

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s, batch):
        if (
            feedback.candidate_id != candidate_id
            or feedback.artifact_digest != digest(candidate)
            or digest(feedback.diagnostics["batch"]) != digest(asdict(batch))
        ):
            raise ValueError("Recorded batch measurement identity changed during replay")
        scores = [self.scoring(candidate, task) for task in batch.example_ids]
        if digest(feedback.diagnostics["scores"]) != digest(scores) or feedback.score != sum(
            scores
        ) / len(scores):
            raise ValueError("Recorded batch measurement changed during replay")
        self.calls.append((copy.deepcopy(candidate), batch, candidate_id, parent_id))
        return feedback


class Session:
    identity = {"backend": "constructed-gepa-protocol-test"}

    def __init__(self, script):
        self.script = script

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        assert "begin_iteration" in system_prompt
        self.script({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("done", {}, (), self.identity)

import json
from types import SimpleNamespace

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.classification_experiment import run_classification_experiment
from alphahebe.integrations.classification_search import (
    LabeledExample,
    RepeatedClassificationTrials,
)
from alphahebe.search import TrialBudget


@pytest.mark.parametrize("changed", [True, False])
def test_freeze_precedes_validation_and_no_validation_feedback_returns(changed, tmp_path):
    order = []
    training = SimpleNamespace(candidate_digest=digest, reports=[])

    class Optimizer:
        def optimize(self, baseline, *, budget, run_trial):
            assert run_trial is training
            assert not order
            order.append("search_finished")
            return SimpleNamespace(
                candidate_config={"v": int(changed)}, search_record={"selected": "c"}
            )

    def validation_factory():
        assert order == ["search_finished"]
        frozen = json.loads((tmp_path / "selected.json").read_text())
        assert frozen["candidate"] == {"v": 1}
        order.append("validation_started")
        return RepeatedClassificationTrials(
            [LabeledExample("validation", {"public": True}, "a", {"note": "private"})],
            classes=("a",),
            candidate_digest=digest,
            repeats=1,
            execute=lambda *a, **k: {"prediction": "a", "evidence": {}},
        )

    report = run_classification_experiment(
        optimizer=Optimizer(),
        baseline={"v": 0},
        training=training,
        validation_factory=validation_factory,
        budget=TrialBudget(3),
        output=tmp_path,
        identity={"test": True},
        encode_candidate=lambda c: c,
    )
    assert report["validation"]["status"] == ("complete" if changed else "skipped")
    assert order == (["search_finished", "validation_started"] if changed else ["search_finished"])


def test_failure_does_not_publish_success(tmp_path):
    class Broken:
        def optimize(self, *args, **kwargs):
            raise RuntimeError("execution failed")

    with pytest.raises(RuntimeError):
        run_classification_experiment(
            optimizer=Broken(),
            baseline={},
            training=None,
            validation_factory=lambda: pytest.fail("must not access validation"),
            budget=TrialBudget(3),
            output=tmp_path,
            identity={},
            encode_candidate=lambda c: c,
        )
    assert not (tmp_path / "report.json").exists()
    assert json.loads((tmp_path / "failure.json").read_text())["status"] == "failed"

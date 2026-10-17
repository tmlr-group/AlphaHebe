"""Changed search semantics must not reopen a pre-fix active workflow."""

import json

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.runs.search_journal import SearchJournal
from tests.alphahebe.optimizer.test_recovery import RestorableTrials
from tests.alphahebe.optimizer.test_workflow import optimize


def test_pre_fix_policy_checkpoint_is_refused_before_model_or_trial(tmp_path):
    path = tmp_path / "method.json"

    def interrupted(tools):
        raise TimeoutError("Stop before the first optimizer tool")

    with pytest.raises(TimeoutError):
        optimize(interrupted, trials=RestorableTrials(), journal=SearchJournal(path, {}))

    checkpoint_path = path.with_suffix(".checkpoint.json")
    checkpoint = json.loads(checkpoint_path.read_text())
    checkpoint["state"]["identity"]["schema"] = "alphahebe.agent-workflow.v8"
    checkpoint["digest"] = digest(checkpoint["state"])
    checkpoint_path.write_text(json.dumps(checkpoint))
    original = checkpoint_path.read_bytes()
    runner = RestorableTrials()

    with pytest.raises(ValueError, match="identity"):
        optimize(
            lambda _: pytest.fail("A pre-fix checkpoint must stop before a model call"),
            trials=runner,
            journal=SearchJournal(path, {}, resume=True),
        )

    assert not runner.executions
    assert checkpoint_path.read_bytes() == original

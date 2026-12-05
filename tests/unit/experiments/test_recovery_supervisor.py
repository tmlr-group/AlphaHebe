"""Real child exits exercise bounded host supervision without model work."""

import json
import os
from pathlib import Path

import pytest

from alphahebe.workflows.baselines.recovery_supervisor import diagnose_failure, supervise


def configured(tmp_path, *, failure="HTTP 502", successful_after=2):
    output = tmp_path / "experiment"
    (output / "native/private/search").mkdir(parents=True)
    (output / "native/private/search-calls.json").write_text("{}")
    script = tmp_path / "example.sh"
    script.write_text(
        """#!/usr/bin/env bash
set -eu
"$PYTHON" - "$OUTPUT" <<'FIXTURE'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); counter=p/'fixture-starts'
n=int(counter.read_text())+1 if counter.exists() else 1
counter.write_text(str(n))
if n < SUCCESS:
 print(FAILURE)
 raise SystemExit(1)
(p/'experiment.json').write_text(json.dumps({'fixture':True}))
FIXTURE
""".replace("SUCCESS", str(successful_after)).replace("FAILURE", repr(failure))
    )
    return {
        "task": "constructed-supervisor",
        "example": str(script),
        "output": str(output),
        "status": str(tmp_path / "status.json"),
        "logs": str(tmp_path / "logs"),
        "max_retries": 2,
        "retry_delay_seconds": 0,
    }


def test_known_failure_restarts_real_child_and_reaches_terminal_report(tmp_path):
    config = configured(tmp_path)
    assert supervise(config) == 0
    state = json.loads(Path(config["status"]).read_text())
    assert state["state"] == "completed" and state["attempt"] == 2
    assert (Path(config["output"]) / "fixture-starts").read_text() == "2"
    assert len(list(Path(config["logs"]).glob("*attempt-*.log"))) == 2


@pytest.mark.parametrize(
    "failure",
    [
        "HTTP 401 Unauthorized",
        "identity differs",
        "Search dispatch is unresolved; refusing to repeat it",
    ],
)
def test_nonretryable_failure_never_creates_an_extra_attempt(tmp_path, failure):
    config = configured(tmp_path, failure=failure)
    assert supervise(config) == 0
    assert (Path(config["output"]) / "fixture-starts").read_text() == "1"
    assert json.loads(Path(config["status"]).read_text())["state"] == "failed_needs_inspection"


def test_repeated_transient_failure_is_bounded(tmp_path):
    config = configured(tmp_path, successful_after=99)
    assert supervise(config) == 0
    assert (Path(config["output"]) / "fixture-starts").read_text() == "3"
    assert json.loads(Path(config["status"]).read_text())["consecutive_failures"] == 3


def test_current_nested_error_is_classified_without_reusing_stale_errors(tmp_path):
    log = tmp_path / "outer.log"
    log.write_text("Local proposer failed; inspect retained receipt")
    nested = tmp_path / "native/private/search/current/worker.log"
    nested.parent.mkdir(parents=True)
    nested.write_text("HTTP 502 Bad Gateway")
    stale = nested.parent.parent / "stale/worker.log"
    stale.parent.mkdir(parents=True)
    stale.write_text("HTTP 401 Unauthorized")
    os.utime(stale, (1, 1))
    outcome = diagnose_failure(tmp_path, log, nested.stat().st_mtime)
    assert outcome["retry"] is True
    assert str(stale) not in outcome["evidence"]

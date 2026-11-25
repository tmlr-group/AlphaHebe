import json
import os

import pytest


@pytest.mark.parametrize(
    ("reply", "terminal", "snapshot_index", "expected_source"),
    [
        ("```python\nprint('new')\n```", "stop", 4, "print('new')"),
        ("Steps reached.\n\n```python\nprint('new')\n```\n", "stop", 4, "print('new')"),
        ("FILE_READY\n", "stop", 4, "print('old')"),
        ("FILE_READY", "stop", 3, ""),
        ("FILE_READY", "stop", None, ""),
        ("```python\nprint('new')\n```", "length", 4, ""),
        ("```python\nprint('new')", "stop", 4, ""),
        ("```python\nprint('new')\n```\n```python\nprint('other')\n```", "stop", 4, ""),
        ("```bash\ncheck\n```\n```python\nprint('new')\n```", "stop", 4, ""),
        ("Done", "stop", 4, ""),
    ],
)
def test_final_submission_is_bound_to_one_explicit_source(
    tmp_path, reply, terminal, snapshot_index, expected_source
):
    pytest.importorskip("psutil")
    from examples.text_opt_methods.ahc027_evolving.solver import select_submission

    requests = tmp_path / "requests"
    requests.mkdir()
    chunks = [
        {"delta": {"reasoning_content": "```python\nprint('thinking')\n```"}},
        {"delta": {"content": reply}},
        {"finish_reason": terminal},
    ]
    (requests / "04.response.raw").write_text(
        "".join("data: " + json.dumps({"choices": [chunk]}) + "\n\n" for chunk in chunks)
    )
    snapshot = (snapshot_index, "print('old')") if snapshot_index is not None else None
    source, origin, error = select_submission(tmp_path, 4, snapshot)
    assert source == expected_source
    assert (origin is not None, error is None) == (bool(expected_source),) * 2


def test_best_accepted_does_not_adopt_failures_or_ties():
    pytest.importorskip("psutil")
    from examples.text_opt_methods.ahc027_evolving.solver import best_accepted

    parent = {"judge_result": "ACCEPTED", "absolute_score": 100}
    failed = {"judge_result": "WRONG_ANSWER", "absolute_score": None}
    worse = {"judge_result": "ACCEPTED", "absolute_score": 101}
    tied = {"judge_result": "ACCEPTED", "absolute_score": 100}
    better = {"judge_result": "ACCEPTED", "absolute_score": 99}

    assert best_accepted([failed]) is None
    assert best_accepted([parent, failed, worse, tied]) is parent
    assert best_accepted([parent, failed, worse, better, tied]) is better


def test_in_round_feedback_is_bound_to_current_edit_and_scored_once(tmp_path):
    pytest.importorskip("psutil")
    from examples.text_opt_methods.ahc027_evolving.solver import candidate_feedback, sha

    calls = []

    def judge(source):
        calls.append(source)
        return {
            "source_sha256": sha(source),
            "evaluation_mode": "public",
            "case_count": 5,
            "cases": [],
            "judge_result": "ACCEPTED",
            "absolute_score": 101,
        }

    state = {
        "previous": "parent source",
        "submission_file": "candidate.py",
        "steps": 7,
        "workspace": {"snapshot": (2, "parent source")},
        "candidate_measurements": {},
        "judge": judge,
        "directory": tmp_path,
    }
    assert "no changed candidate.py" in candidate_feedback(state, 2)
    for index, source in ((3, "new"), (4, "new"), (5, "refined")):
        state["workspace"]["snapshot"] = (index, source)
        feedback = candidate_feedback(state, index)
        assert sha(source) in feedback and '"total_dirt": 101' in feedback
    state["workspace"]["snapshot"] = (6, "unmeasured")
    feedback = candidate_feedback(state, 6)
    assert "has no score yet" in feedback and sha("refined") not in feedback
    assert calls == ["new", "refined"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "candidate-check-03.json",
        "candidate-check-05.json",
    ]


def test_incumbent_and_editable_candidate_are_staged_alongside_public_inputs(tmp_path):
    pytest.importorskip("psutil")
    from examples.text_opt_methods.ahc027_evolving.solver import snapshot_workspace

    work = tmp_path / "opencode-task-fixture"
    work.mkdir()
    workspace = {}
    state = {
        "submission_file": "candidate.py",
        "arm": "opencode",
        "scratch": tmp_path,
        "directory": tmp_path,
        "workspace": workspace,
        "fixtures": [("public-0.in", b"input", 0o400)],
        "previous": "print('parent')",
    }
    try:
        snapshot_workspace(state, 1)
        assert (work / "solution.py").read_text() == (work / "candidate.py").read_text()
        assert workspace["snapshot"] == (1, state["previous"])
        assert (work / "public-0.in").read_bytes() == b"input"
    finally:
        if "handle" in workspace:
            os.close(workspace["handle"])

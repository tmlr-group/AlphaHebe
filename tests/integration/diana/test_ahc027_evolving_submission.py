import json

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

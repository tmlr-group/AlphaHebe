"""Reject invalid training requests before importing any optional trainer package."""

import pytest

from alphahebe.backends.verl.offline.sft import run_request


def request():
    return {
        "checkpoint": {},
        "batch_path": "/unread",
        "batch_sha256": "unread",
        "output_dir": "/unwritten",
        "total_steps": 2,
        "learning_rate": 0.001,
        "batch_size": 4,
        "micro_batch_size": 2,
        "max_sequence_length": 64,
        "seed": 0,
        "lora": None,
    }


@pytest.mark.parametrize(
    "lora",
    [True, 0, [0, 8], [8], [8, "16"], {"rank": 8, "alpha": 16}],
)
def test_invalid_lora_settings_fail_before_runtime(lora):
    with pytest.raises(ValueError, match="lora"):
        run_request({**request(), "lora": lora})


@pytest.mark.parametrize(
    "field", ["total_steps", "batch_size", "micro_batch_size", "max_sequence_length", "seed"]
)
@pytest.mark.parametrize("value", [True, -1, 1.5])
def test_invalid_integer_settings_fail_before_runtime(field, value):
    data = request()
    data[field] = value
    with pytest.raises(ValueError, match=field):
        run_request(data)


@pytest.mark.parametrize("value", [True, 0, -1, float("inf"), float("nan")])
def test_invalid_learning_rate_fails_before_runtime(value):
    with pytest.raises(ValueError, match="learning_rate"):
        run_request({**request(), "learning_rate": value})


def test_unknown_training_settings_are_not_ignored():
    with pytest.raises(ValueError, match="fields"):
        run_request({**request(), "trust_remote_code": True})


def test_plain_python_launch_is_rejected(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    with pytest.raises(RuntimeError, match="torchrun"):
        run_request(request())


def test_global_microbatch_is_checked_before_runtime(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "3")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "fresh-launch")
    with pytest.raises(ValueError, match="per-GPU microbatches"):
        run_request(request())


def test_late_rank_joins_same_launch_after_sibling_writes(tmp_path):
    from alphahebe.backends.verl.offline.sft import _prepare_output

    output = tmp_path / "training"
    _prepare_output(output, request(), 0, "launch-one")
    (output / "batch.rank0.json").write_text("rank zero is already preparing")
    _prepare_output(output, request(), 1, "launch-one")
    with pytest.raises(ValueError, match="different launch"):
        _prepare_output(output, request(), 1, "launch-two")
    with pytest.raises(ValueError, match="different launch"):
        _prepare_output(output, {**request(), "seed": 1}, 1, "launch-one")
    with pytest.raises(ValueError, match="new or empty"):
        _prepare_output(output, request(), 0, "launch-two")

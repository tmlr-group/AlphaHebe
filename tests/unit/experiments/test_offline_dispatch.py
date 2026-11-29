"""Offline launch ownership and unknown-outcome protection need no GPU."""

from types import SimpleNamespace

import pytest

from alphahebe.workflows.baselines.offline import run_dpo, validate_dpo_launch


def config(tmp_path):
    return SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path / "checkpoints")))


def launch_env(monkeypatch):
    for key, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": "12345",
    }.items():
        monkeypatch.setenv(key, value)


def test_plain_python_and_multirank_fail_before_dispatch(tmp_path, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    with pytest.raises(ValueError, match="torchrun"):
        validate_dpo_launch(config(tmp_path))
    launch_env(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="torchrun"):
        validate_dpo_launch(config(tmp_path))
    assert not (tmp_path / "checkpoints").exists()


def test_existing_checkpoints_never_authorize_rerun(tmp_path, monkeypatch):
    launch_env(monkeypatch)
    (tmp_path / "checkpoints" / "global_step_2").mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh"):
        validate_dpo_launch(config(tmp_path))


def test_unknown_training_keeps_dispatch_marker(tmp_path, monkeypatch):
    import alphahebe.backends.verl.offline.off_policy as backend

    launch_env(monkeypatch)
    calls = []

    def fail(conf):
        calls.append(conf)
        raise RuntimeError("unknown training outcome")

    monkeypatch.setattr(backend, "main_entry", fail)
    with pytest.raises(RuntimeError, match="unknown training"):
        run_dpo(config(tmp_path))
    assert len(calls) == 1
    with pytest.raises(ValueError, match="dispatch already"):
        run_dpo(config(tmp_path))
    assert len(calls) == 1


def test_backend_without_checkpoint_cannot_report_success(tmp_path, monkeypatch):
    import alphahebe.backends.verl.offline.off_policy as backend

    launch_env(monkeypatch)
    monkeypatch.setattr(backend, "main_entry", lambda _: None)
    with pytest.raises(RuntimeError, match="fresh loadable checkpoint"):
        run_dpo(config(tmp_path))


def test_policy_checkpoint_has_one_authority_before_reading_cache(tmp_path):
    from alphahebe.workflows.baselines.offline import dpo_configuration

    plan = SimpleNamespace(
        training={"checkpoint": "first"}, target={"model": {"checkpoint_path": "second"}}
    )
    with pytest.raises(ValueError, match="duplicates target.model"):
        dpo_configuration(plan, tmp_path)


def test_mac_verl_dpo_refuses_before_writing_dispatch(tmp_path, monkeypatch):
    from alphahebe.workflows.baselines import dispatch, offline

    output = tmp_path / "output"
    plan = SimpleNamespace(resume={}, legacy=None)
    monkeypatch.setattr(dispatch, "prepare_plan", lambda *_: ("dpo", config(output)))
    monkeypatch.setattr(offline.sys, "platform", "darwin")

    with pytest.raises(ValueError, match="accelerator platform.*unavailable"):
        dispatch.run_plan(plan, output)
    assert not output.exists()

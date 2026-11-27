"""The handoff prepares real local artifacts without pretending to train on Mac."""

import base64
import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from importlib.metadata import FileHash, PackagePath
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def acceptance():
    path = Path(__file__).resolve().parents[3] / "scripts/accept_standalone_sft.py"
    spec = importlib.util.spec_from_file_location("standalone_sft_acceptance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("platform,gpu", [("darwin", "0"), ("linux", "0,1"), ("linux", "")])
def test_cpu_or_implicit_multi_gpu_is_refused_before_torch(acceptance, monkeypatch, platform, gpu):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(RuntimeError, match="Linux and one explicit"):
        acceptance.admit_gpu(gpu)


@pytest.mark.parametrize("provider", ["alphaapollo", "alphadiana"])
def test_standalone_admission_refuses_other_business_provider(acceptance, monkeypatch, provider):
    monkeypatch.setattr(
        acceptance.importlib.util, "find_spec", lambda name: object() if name == provider else None
    )
    monkeypatch.setattr(
        acceptance.importlib,
        "import_module",
        lambda name: pytest.fail("No provider import before refusal"),
    )
    with pytest.raises(RuntimeError, match=provider):
        acceptance.installed_providers()


def test_changed_prepared_data_refuses_before_dispatch(acceptance, tmp_path):
    data = tmp_path / "train.parquet"
    data.write_bytes(b"original")
    (tmp_path / "prepared.json").write_text(
        json.dumps(
            {
                "status": "prepared",
                "script_sha256": acceptance.digest(acceptance.__file__),
                "files": {data.name: acceptance.digest(data)},
            }
        )
    )
    data.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Prepared input changed"):
        acceptance.verify_prepared(tmp_path)


def test_prepared_model_admission_never_rehashes_weights(acceptance, monkeypatch, tmp_path):
    from alphahebe.integrations.bindings.huggingface import capture_checkpoint

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    weights = model / "model.safetensors"
    weights.write_bytes(b"constructed-publication-fixture")
    (model / "tokenizer.json").write_text("{}")
    (model / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    checkpoint = capture_checkpoint(model)
    report = {
        "status": "prepared",
        "script_sha256": acceptance.digest(acceptance.__file__),
        "files": acceptance.files(tmp_path),
        "model_checkpoint": asdict(checkpoint),
    }
    (tmp_path / "prepared.json").write_text(json.dumps(report))
    original = Path.read_bytes

    def forbid_weight_reads(path):
        if path.suffix == ".safetensors":
            pytest.fail("prepared-model admission must not hash weight contents")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", forbid_weight_reads)
    assert acceptance.verify_prepared(tmp_path) == json.loads(json.dumps(report))
    weights.write_bytes(b"resized")
    with pytest.raises(ValueError, match="layout"):
        acceptance.verify_prepared(tmp_path)


def test_actual_provider_bytes_must_match_retained_record(acceptance, tmp_path):
    path = tmp_path / "provider.py"
    path.write_bytes(b"original")
    member = PackagePath("alphahebe/provider.py")
    encoded = (
        base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b"=").decode()
    )
    member.hash = FileHash("sha256=" + encoded)
    member.size = path.stat().st_size
    distribution = SimpleNamespace(files=[member], locate_file=lambda member: path)
    assert acceptance.record_members(distribution, "alphahebe") == {
        str(member): hashlib.sha256(path.read_bytes()).hexdigest()
    }
    path.write_bytes(b"modified")
    with pytest.raises(RuntimeError, match="RECORD mismatch"):
        acceptance.record_members(distribution, "alphahebe")


def test_provider_python_without_record_hash_is_refused(acceptance):
    member = PackagePath("alphahebe/provider.py")
    member.hash = None
    with pytest.raises(RuntimeError, match="Unrecorded provider module"):
        acceptance.record_members(SimpleNamespace(files=[member]), "alphahebe")


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_dtype_conversion_is_not_training(acceptance, dtype):
    torch = pytest.importorskip("torch")
    before = {"weight": torch.tensor([1.0001, 0.12499, -0.01111])}
    after = {"weight": before["weight"].to(getattr(torch, dtype)).float()}
    with pytest.raises(RuntimeError, match="beyond dtype conversion"):
        acceptance.changed_tensors(before, after)


def test_real_tensor_update_passes_but_invalid_tensor_fails(acceptance):
    torch = pytest.importorskip("torch")
    before = {"weight": torch.tensor([1.0, 2.0])}
    assert acceptance.changed_tensors(before, {"weight": torch.tensor([1.01, 2.0])}) == ["weight"]
    with pytest.raises(RuntimeError, match="Invalid final tensor"):
        acceptance.changed_tensors(before, {"weight": torch.tensor([float("nan"), 2.0])})


def test_child_uses_public_training_port_with_unmodified_config(acceptance, monkeypatch, tmp_path):
    from omegaconf import OmegaConf

    from alphahebe.improvement_service import api

    config = {"model": {"path": "model"}, "trainer": {"total_training_steps": 2}}
    OmegaConf.save(OmegaConf.create(config), tmp_path / "training-config.yaml")
    calls = []
    monkeypatch.setattr(acceptance, "verify_prepared", lambda output: calls.append(output))
    monkeypatch.setattr(acceptance, "installed_providers", lambda: None)
    monkeypatch.setattr(acceptance, "admit_gpu", lambda gpu: None)
    monkeypatch.setattr(acceptance.os, "getppid", lambda: 1234)
    monkeypatch.setattr(acceptance.os, "getpgrp", lambda: 1234)
    monkeypatch.setattr(acceptance.os, "getsid", lambda pid: 1234)
    for key, value in {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        api,
        "run_off_policy",
        lambda value: calls.append(OmegaConf.to_container(value)),
        raising=False,
    )
    acceptance.child(tmp_path)
    assert calls == [tmp_path, config]


def test_stale_checkpoint_cannot_count_as_this_attempt(acceptance, monkeypatch, tmp_path):
    monkeypatch.setattr(acceptance, "verify_prepared", lambda output: None)
    monkeypatch.setattr(
        acceptance, "installed_providers", lambda: pytest.fail("No provider dispatch")
    )
    (tmp_path / "checkpoints").mkdir()
    with pytest.raises(RuntimeError, match="cannot resume"):
        acceptance.run(tmp_path, "0")


def test_private_child_cannot_select_an_unadmitted_cpu_route(acceptance, monkeypatch, tmp_path):
    monkeypatch.setattr(acceptance, "verify_prepared", lambda output: None)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(RuntimeError, match="admitted one-rank"):
        acceptance.child(tmp_path)


def test_detached_torch_worker_refuses_before_provider_or_device(acceptance, monkeypatch, tmp_path):
    monkeypatch.setattr(acceptance, "verify_prepared", lambda output: None)
    for key, value in {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(acceptance.os, "getppid", lambda: 1234)
    monkeypatch.setattr(acceptance.os, "getpgrp", lambda: 5678)
    monkeypatch.setattr(acceptance, "installed_providers", lambda: pytest.fail("No allocation"))
    with pytest.raises(RuntimeError, match="coordinator process group"):
        acceptance.child(tmp_path)


def test_prepare_writes_real_four_row_fixture_without_trainer(acceptance, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pyarrow")
    pytest.importorskip("verl")
    import pyarrow.parquet as pq
    from omegaconf import OmegaConf

    class NoTrainer:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "verl.trainer.sft_trainer":
                raise AssertionError("Preparation must not import the training entry")
            return None

    monkeypatch.setattr(sys, "meta_path", [NoTrainer(), *sys.meta_path])
    output = tmp_path / "fixture"
    report = acceptance.prepare(output)
    assert report["status"] == "prepared" and report["training_executed"] is False
    assert report["gpu_acceptance"] is False and report["rows"] == 4
    assert len(pq.read_table(output / "train.parquet")) == 4
    config = OmegaConf.load(output / "training-config.yaml")
    assert config.trainer.total_training_steps == config.trainer.total_epochs == 2
    assert config.trainer.resume_mode == "disable" and config.model.lora_rank == 0
    assert "hf_model" in config.checkpoint.save_contents
    assert not (output / "checkpoints").exists()
    assert acceptance.verify_prepared(output) == report
    with pytest.raises(FileExistsError):
        acceptance.prepare(output)

"""LoRA export keeps native updates and never replaces the trainer's evidence."""

import json
from pathlib import Path

import pytest

from alphahebe.backends.verl.checkpoints.lora_export import (
    _export_paths,
    _load_exact_adapters,
    _read_adapters,
    _state_layout,
    export_lora_checkpoint,
)
from alphahebe.integrations.bindings.huggingface import capture_checkpoint


def _write_state(directory, state, *, sharded=False):
    safetensors = pytest.importorskip("safetensors.torch")
    if not sharded:
        safetensors.save_file(state, directory / "model.safetensors")
        return
    items = sorted(state.items())
    mapping = {}
    for index, name in enumerate(("weights-a.safetensors", "weights-b.safetensors")):
        part = dict(items[index::2])
        safetensors.save_file(part, directory / name)
        mapping.update(dict.fromkeys(part, name))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


@pytest.fixture
def raw_export(tmp_path):
    torch = pytest.importorskip("torch")
    directory = tmp_path / "trainer"
    directory.mkdir()
    state = {
        "base_model.model.layer.base_layer.weight": torch.zeros(3, 3),
        "base_model.model.layer.lora_A.default.weight": torch.ones(2, 3),
        "base_model.model.layer.lora_B.default.weight": torch.ones(3, 2),
    }
    return directory, state


@pytest.mark.parametrize("sharded", [False, True])
def test_reads_native_peft_names_from_single_or_indexed_shards(raw_export, sharded):
    directory, state = raw_export
    _write_state(directory, state, sharded=sharded)
    adapters = _read_adapters(directory)
    assert set(adapters) == {
        "base_model.model.layer.lora_A.weight",
        "base_model.model.layer.lora_B.weight",
    }
    assert adapters["base_model.model.layer.lora_A.weight"].shape == (2, 3)


def test_accepts_canonical_adapter_keys_without_default_name(raw_export):
    directory, state = raw_export
    _write_state(directory, {key.replace(".default.", "."): value for key, value in state.items()})
    assert len(_read_adapters(directory)) == 2


@pytest.mark.parametrize("kind", ["unsupported", "duplicate", "modules_to_save", "absent"])
def test_rejects_unsupported_or_ambiguous_adapter_states(raw_export, kind):
    directory, state = raw_export
    if kind == "unsupported":
        state["base_model.model.layer.lora_A.other.weight"] = state.pop(
            "base_model.model.layer.lora_A.default.weight"
        )
    elif kind == "duplicate":
        state["base_model.model.layer.lora_A.weight"] = state[
            "base_model.model.layer.lora_A.default.weight"
        ].clone()
    elif kind == "modules_to_save":
        state["base_model.model.head.modules_to_save.default.weight"] = state[
            "base_model.model.layer.base_layer.weight"
        ].clone()
    else:
        state = {key: value for key, value in state.items() if "lora_" not in key}
    _write_state(directory, state)
    with pytest.raises(ValueError, match="LoRA"):
        _read_adapters(directory)


@pytest.mark.parametrize("kind", ["missing", "wrong_shard", "unlisted", "traversal"])
def test_index_must_attest_every_shard_and_tensor(raw_export, kind):
    directory, state = raw_export
    _write_state(directory, state, sharded=True)
    path = directory / "model.safetensors.index.json"
    index = json.loads(path.read_text())
    key = next(iter(index["weight_map"]))
    if kind == "missing":
        index["weight_map"][key] = "absent.safetensors"
    elif kind == "wrong_shard":
        index["weight_map"][key] = "weights-b.safetensors"
    elif kind == "unlisted":
        del index["weight_map"][key]
    else:
        index["weight_map"][key] = "../foreign.safetensors"
    path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="checkpoint"):
        _state_layout(directory)


def test_symlink_shards_are_not_followed(raw_export, tmp_path):
    directory, state = raw_export
    _write_state(directory, state)
    original = directory / "model.safetensors"
    moved = tmp_path / "foreign.safetensors"
    original.rename(moved)
    original.symlink_to(moved)
    with pytest.raises(ValueError, match="symlink-free"):
        _state_layout(directory)


@pytest.mark.parametrize("kind", ["outside", "existing", "source", "baseline", "symlink"])
def test_paths_must_be_new_and_task_owned_without_baseline_overlap(tmp_path, kind):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    task = tmp_path / "job"
    source = task / "trainer"
    source.mkdir(parents=True)
    destination = task / "export"
    if kind == "outside":
        destination = tmp_path / "outside"
    elif kind == "existing":
        destination.mkdir()
    elif kind == "source":
        destination = source / "child"
    elif kind == "baseline":
        baseline = source
    else:
        alias = task / "alias"
        alias.symlink_to(source, target_is_directory=True)
        source = alias
    with pytest.raises(ValueError, match="LoRA export"):
        _export_paths(baseline, source, destination, task)
    assert source.is_dir()


@pytest.fixture
def tiny_lora(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    # This fixture is CPU-only. Do not seed CUDA generators after composition
    # tests have temporarily changed the visible-device configuration.
    torch.random.default_generator.manual_seed(31)
    baseline = tmp_path / "baseline"
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=8,
            n_layer=1,
            n_head=2,
            bos_token_id=1,
            eos_token_id=2,
        )
    ).to(torch.bfloat16)
    model.save_pretrained(baseline, safe_serialization=True)
    (baseline / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    (baseline / "tokenizer.model").write_bytes(b"preserve-unusual-tokenizer-format")
    (baseline / "preprocessor_config.json").write_text('{"fixture": true}')
    checkpoint = capture_checkpoint(baseline)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=2, lora_alpha=4, target_modules="all-linear", bias="none", task_type="CAUSAL_LM"
        ),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(mean=0, std=0.2)
    model.eval()
    task = tmp_path / "job"
    source = task / "trainer"
    source.mkdir(parents=True)
    return checkpoint, model, source, task


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("publication", [False, True])
def test_real_export_reloads_native_weights_with_trained_updates(
    tiny_lora, sharded, publication, monkeypatch
):
    import torch
    from transformers import GPT2LMHeadModel

    from alphahebe.backends.verl.checkpoints import lora_export

    checkpoint, trained, source, task = tiny_lora
    state = {key: value.detach().clone() for key, value in trained.state_dict().items()}
    _write_state(source, state, sharded=sharded)
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    ids = torch.tensor([[1, 8, 4]])
    with torch.no_grad():
        expected = trained(ids).logits
    captured = []

    def publish(directory):
        checkpoint = capture_checkpoint(directory)
        captured.append(checkpoint)
        return checkpoint

    monkeypatch.setattr(lora_export, "capture_checkpoint", publish)
    export = lora_export.publish_lora_checkpoint if publication else export_lora_checkpoint
    result = export(checkpoint, source, task / "merged", task_root=task, lora=(2, 4))
    assert len(captured) == 1
    if publication:
        assert result is captured[0]
        result = result.resolve_directory()
    reloaded = GPT2LMHeadModel.from_pretrained(result, torch_dtype=torch.bfloat16).eval()
    baseline = GPT2LMHeadModel.from_pretrained(
        checkpoint.directory, torch_dtype=torch.bfloat16
    ).eval()
    with torch.no_grad():
        actual, previous = reloaded(ids).logits, baseline(ids).logits
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.003)
    assert not torch.equal(actual, previous)
    assert not any("lora_" in key or key.startswith("base_model.") for key in _state_layout(result))
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}
    assert (result / "config.json").read_bytes() == (
        Path(checkpoint.directory) / "config.json"
    ).read_bytes()
    assert (result / "tokenizer.model").read_bytes() == b"preserve-unusual-tokenizer-format"
    assert (result / "preprocessor_config.json").read_text() == '{"fixture": true}'
    checkpoint.verify()


@pytest.mark.parametrize("kind", ["missing", "shape", "nan", "unexpected", "dtype"])
def test_actual_peft_model_requires_every_exact_adapter(tiny_lora, kind):
    import torch
    from peft import get_peft_model_state_dict

    _, trained, _, _ = tiny_lora
    adapters = {
        name: value.clone()
        for name, value in get_peft_model_state_dict(trained, save_embedding_layers=False).items()
    }
    key = next(iter(adapters))
    if kind == "missing":
        del adapters[key]
    elif kind == "shape":
        adapters[key] = torch.ones(100, 100)
    elif kind == "nan":
        adapters[key].fill_(float("nan"))
    elif kind == "dtype":
        adapters[key] = adapters[key].to(torch.int32)
    else:
        adapters["base_model.model.wrong.lora_A.weight"] = adapters[key].clone()
    with pytest.raises(ValueError, match="LoRA"):
        _load_exact_adapters(trained, adapters)


def test_missing_adapter_leaves_source_and_destination_untouched(tiny_lora):
    checkpoint, trained, source, task = tiny_lora
    state = {key: value.detach().clone() for key, value in trained.state_dict().items()}
    del state[next(key for key in state if "lora_A" in key)]
    _write_state(source, state)
    original = (source / "model.safetensors").read_bytes()
    with pytest.raises(ValueError, match="missing="):
        export_lora_checkpoint(checkpoint, source, task / "merged", task_root=task, lora=(2, 4))
    assert not (task / "merged").exists()
    assert (source / "model.safetensors").read_bytes() == original
    checkpoint.verify()


def test_failed_plain_reload_preserves_trainer_evidence(tiny_lora, monkeypatch):
    from alphahebe.backends.verl.checkpoints import lora_export

    checkpoint, trained, source, task = tiny_lora
    state = {key: value.detach().clone() for key, value in trained.state_dict().items()}
    _write_state(source, state)
    original = (source / "model.safetensors").read_bytes()
    load = lora_export._load_plain_model

    def fail_candidate_reload(architecture, directory):
        if directory == task / "merged":
            raise RuntimeError("fixture invalid plain checkpoint")
        return load(architecture, directory)

    monkeypatch.setattr(lora_export, "_load_plain_model", fail_candidate_reload)
    with pytest.raises(RuntimeError, match="invalid plain checkpoint"):
        export_lora_checkpoint(checkpoint, source, task / "merged", task_root=task, lora=(2, 4))
    assert (task / "merged").is_dir()
    assert (source / "model.safetensors").read_bytes() == original
    checkpoint.verify()

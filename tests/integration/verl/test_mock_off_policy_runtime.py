"""Run owned recipes through native fit/data wiring with CPU-only compute doubles.

The recipes, dynamic dataset hooks, loaders, loss hooks, native fit loop and
metrics logger run unchanged. Model allocation, distributed state and GPU batch
execution are the mocked boundaries; these tests do not certify GPU updates.
"""

# ruff: noqa: E402 -- Optional native runtime guards precede dependent imports.

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("hydra")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict
from verl.trainer import sft_trainer as native
from verl.utils import config as native_config
from verl.utils import device as native_device
from verl.utils import distributed
from verl.utils import tensordict_utils as tu
from verl.workers import engine_workers

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.backends.verl.offline.off_policy import main_entry
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


class ComputeFailure(RuntimeError):
    pass


class TokenizerDouble:
    pad_token_id = 0

    def __len__(self):
        return 32

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize
        prompt = [1] + [4] * len(messages[0]["content"]) + [2]
        return (
            prompt if add_generation_prompt else prompt + [5] * len(messages[-1]["content"]) + [0]
        )


def _recipe(name, data_path):
    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        return compose(
            config_name=name,
            overrides=[
                "model.path=operator-checkpoint",
                f"data.train_files={data_path}",
                "data.train_batch_size=2",
                "data.micro_batch_size_per_gpu=2",
                "data.max_length=32",
                "data.num_workers=0",
                "data.use_dynamic_bsz=false",
                "optim.lr=0.037",
                "trainer.total_epochs=2",
                "trainer.total_training_steps=2",
                "trainer.device=cpu",
                "trainer.logger=[file]",
                "trainer.save_freq=1",
                "trainer.resume_mode=disable",
            ],
        )


def _sft_data(path):
    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("mock-round", policy, ("task",), 1, 4, 1.0, 29)
    turns = (TokenTurn((1, 2), (3,), (1,)), TokenTurn((1, 2, 3, 9, 8), (4, 5), (1, 0)))
    sample = TrainingSample("mock-round", "task", 0, policy, turns, 1.0, True)
    selected = SFTDataset(TrainingBatch(plan, (sample,)), SFTSelection("all_valid"), "d" * 64)
    path.write_text(json.dumps(selected.to_dict()))


@pytest.fixture
def mock_native_allocation(monkeypatch, tmp_path):
    from alphahebe.backends.verl.runtime import provenance

    observed = SimpleNamespace(distributed=[], workers=[], batches=[], saved=[], profiled=[])
    observed.admissions = []
    observed.model_rng_samples = []
    # These are CPU native-loop contracts, not a claim that a wheel satisfies
    # the real clean-Git training guard. Its entry-point tests remain separate.
    monkeypatch.setattr(
        provenance, "verify_runtime", lambda: observed.admissions.append("mock-admitted")
    )
    observed.metrics = tmp_path / "native-metrics.jsonl"
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", str(observed.metrics))
    monkeypatch.setattr(
        distributed, "initialize_global_process_group", lambda: observed.distributed.append("open")
    )
    monkeypatch.setattr(
        distributed, "destroy_global_process_group", lambda: observed.distributed.append("close")
    )
    monkeypatch.setattr(
        native, "destroy_global_process_group", lambda: observed.distributed.append("close")
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(native_device, "get_platform", lambda: SimpleNamespace(device_name="cpu"))
    monkeypatch.setattr(native, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    monkeypatch.setattr(native, "aggressive_empty_cache", lambda **kwargs: None)

    convert = native_config.omega_conf_to_dataclass

    def model_config_boundary(config, *args, **kwargs):
        if config.get("_target_") == "verl.workers.config.HFModelConfig":
            observed.model_path = config.path
            observed.model_rng_samples.append(
                (random.random(), float(np.random.random()), torch.rand(4).tolist())
            )
            return SimpleNamespace(tokenizer=TokenizerDouble(), processor=None)
        return convert(config, *args, **kwargs)

    monkeypatch.setattr(native_config, "omega_conf_to_dataclass", model_config_boundary)

    class EngineDouble:
        def initialize(self):
            pass

        def get_data_parallel_rank(self):
            return 0

        def get_data_parallel_size(self):
            return 1

        def get_data_parallel_group(self):
            return None

        def is_mp_src_rank_with_outputs(self):
            return True

    def allocate_worker(self, config):
        self.config = config
        self.engine = EngineDouble()
        self.loss_fn = None
        self.parameter = torch.tensor(-0.25, requires_grad=True)
        observed.workers.append(self)

    def compute_batch(self, data):
        if getattr(observed, "fail_compute", False):
            raise ComputeFailure("native compute failed")
        observed.batches.append(
            {
                "ids": [row.tolist() for row in data["input_ids"].unbind()],
                "masks": [row.tolist() for row in data["loss_mask"].unbind()],
                "pairs": data["pair_id"].tolist() if "pair_id" in data else None,
                "global_batch_size": tu.get(data, "global_batch_size"),
            }
        )
        tu.assign_non_tensor(
            data, dp_size=1, batch_num_tokens=int(data["loss_mask"].values().sum().item())
        )
        logps = torch.nested.as_nested_tensor(
            [self.parameter.expand(row.numel()) for row in data["input_ids"].unbind()],
            layout=torch.jagged,
        )
        loss, _ = self.loss_fn(model_output={"log_probs": logps}, data=data)
        loss.backward()
        gradient = self.parameter.grad.detach().item()
        lr = self.config.optimizer_config.lr
        metrics = {"loss": loss.detach().item(), "grad_norm": abs(gradient), "lr": lr}
        with torch.no_grad():
            self.parameter -= lr * self.parameter.grad
            self.parameter.grad = None
        return tu.get_tensordict({}, non_tensor_dict={"metrics": metrics})

    def checkpoint_boundary(self):
        self.ckpt_handler = SimpleNamespace(
            load_checkpoint=lambda: 0,
            save_checkpoint=lambda *, step: observed.saved.append(step),
        )

    monkeypatch.setattr(engine_workers.TrainingWorker, "__init__", allocate_worker)
    monkeypatch.setattr(engine_workers.TrainingWorker, "train_batch", compute_batch)
    monkeypatch.setattr(
        engine_workers.TrainingWorker, "step_profile", lambda self: observed.profiled.append(1)
    )
    monkeypatch.setattr(native.SFTTrainer, "_build_ckpt_handler", checkpoint_boundary)
    yield observed
    assert observed.admissions, "the CPU double must still enter native source admission"


def test_dpo_seed_controls_model_initialization_and_actual_sampler(
    tmp_path, mock_native_allocation
):
    from alphahebe.backends.verl.offline.dpo import build_dpo_trainer

    path = tmp_path / "seed-preferences.parquet"
    pd.DataFrame(
        {"prompt": [f"q{i}" for i in range(16)], "chosen": ["yes"] * 16, "rejected": ["no"] * 16}
    ).to_parquet(path)
    observed = mock_native_allocation
    original_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    snapshots = []
    try:
        for seed in (179, 179, 180):
            # Perturb ambient RNGs to prove setup reinitializes each owner.
            random.seed(998)
            np.random.seed(998)
            torch.manual_seed(998)
            config = _recipe("dpo", path)
            config.trainer.seed = seed
            config.alphahebe.dpo.reference_free = True
            trainer = build_dpo_trainer(config)
            trainer.train_sampler.set_epoch(0)
            first = list(trainer.train_sampler)
            trainer.train_sampler.set_epoch(1)
            second = list(trainer.train_sampler)
            assert sorted(first) == sorted(second) == list(range(16))
            assert first != second
            assert observed.workers[-1].config.engine_config.seed == seed
            snapshots.append((observed.model_rng_samples[-1], first, second))
    finally:
        random.setstate(original_rng[0])
        np.random.set_state(original_rng[1])
        torch.set_rng_state(original_rng[2])
    assert snapshots[0] == snapshots[1]
    assert all(a != b for a, b in zip(snapshots[0], snapshots[2], strict=True))
    assert all(a != b for a, b in zip(snapshots[0][0], snapshots[2][0], strict=True))


@pytest.mark.parametrize("entrypoint", ["hebe", "core"])
def test_mock_sft_runs_native_recipe_dataset_loss_fit_and_metrics(
    tmp_path, mock_native_allocation, entrypoint
):
    path = tmp_path / "selected.json"
    _sft_data(path)
    config = _recipe("sft", path)
    config.data.custom_cls.path = "pkg://alphahebe.backends.verl.offline.sft_dataset"
    config.data.custom_cls.name = "NativeTokenDataset"

    call = (
        main_entry
        if entrypoint == "hebe"
        else pytest.importorskip("alphacore_cli.off_policy").main_entry
    )
    call(config)

    observed = mock_native_allocation
    assert observed.distributed == ["open", "close"]
    assert observed.model_path == "operator-checkpoint"
    assert len(observed.workers) == 1
    assert observed.workers[0].config.optimizer_config.total_training_steps == 2
    assert observed.saved == [1, 2]
    assert len(observed.batches) == len(observed.profiled) == 2
    for batch in observed.batches:
        actual = sorted(zip(batch["ids"], batch["masks"], strict=True), key=lambda row: len(row[0]))
        assert actual == [([1, 2, 3], [0, 0, 1]), ([1, 2, 3, 9, 8, 4, 5], [0, 0, 0, 0, 0, 1, 0])]
    metrics = [json.loads(line) for line in observed.metrics.read_text().splitlines()]
    assert [row["step"] for row in metrics] == [1, 2]
    assert metrics[0]["data"]["train/loss"] == pytest.approx(0.25)
    assert metrics[1]["data"]["train/loss"] < metrics[0]["data"]["train/loss"]
    assert all(row["data"]["train/lr"] == pytest.approx(0.037) for row in metrics)
    assert all(row["data"]["train/global_tokens"] == 10 for row in metrics)


@pytest.mark.parametrize("fail_compute", [False, True])
def test_mock_dpo_uses_custom_preference_fields_and_owns_cleanup(
    tmp_path, mock_native_allocation, fail_compute
):
    path = tmp_path / "preferences.parquet"
    pd.DataFrame(
        {"request": ["q0", "q1"], "preferred": ["yes", "okay"], "alternative": ["no", "bad"]}
    ).to_parquet(path)
    config = _recipe("dpo", path)
    config.data.prompt_key = "request"
    config.data.chosen_key = "preferred"
    config.data.rejected_key = "alternative"
    config.alphahebe.dpo.reference_free = True
    config.alphahebe.dpo.beta = 0.37
    observed = mock_native_allocation
    observed.fail_compute = fail_compute

    if fail_compute:
        with pytest.raises(ComputeFailure, match="native compute"):
            main_entry(config)
        assert not observed.saved
    else:
        main_entry(config)
        assert config.data.require_reference_logps is False
        assert config.data.validate_reference_metadata is False
        assert observed.saved == [1, 2]
        assert len(observed.batches) == 2
        for batch in observed.batches:
            assert batch["pairs"][0] == batch["pairs"][1]
            assert batch["pairs"][2] == batch["pairs"][3]
            assert batch["global_batch_size"] == 2
        metrics = [json.loads(line) for line in observed.metrics.read_text().splitlines()]
        assert [row["step"] for row in metrics] == [1, 2]
        # Each preferred answer has one more token than its alternative, so the
        # initial reference-free margin is -0.25 at caller beta=0.37.
        expected = torch.log1p(torch.exp(torch.tensor(0.37 * 0.25))).item()
        assert metrics[0]["data"]["train/loss"] == pytest.approx(expected)
        assert all(row["data"]["train/grad_norm"] > 0 for row in metrics)
        assert metrics[1]["data"]["train/loss"] < metrics[0]["data"]["train/loss"]
    assert observed.distributed == ["open", "close"]
    assert observed.model_path == "operator-checkpoint"
    assert len(observed.workers) == 1


def test_mock_dpo_rejects_torn_pair_batch_before_fit(tmp_path, mock_native_allocation):
    path = tmp_path / "preferences.parquet"
    pd.DataFrame(
        {"prompt": ["q0", "q1"], "chosen": ["yes", "okay"], "rejected": ["no", "bad"]}
    ).to_parquet(path)
    config = _recipe("dpo", path)
    config.alphahebe.dpo.reference_free = True
    config.data.micro_batch_size_per_gpu = 3
    with pytest.raises(ValueError, match="positive even"):
        main_entry(config)
    assert mock_native_allocation.distributed == ["open", "close"]
    assert not mock_native_allocation.batches


@pytest.mark.parametrize("namespace", ["alphaapollo", "alphahebe"])
@pytest.mark.parametrize(
    "entrypoint", ["main_entry", "core_main_entry", "run_dpo", "build_dpo_trainer"]
)
def test_public_dpo_entries_preserve_requested_objective_and_reference_policy(
    tmp_path, mock_native_allocation, namespace, entrypoint
):
    """Exercise the native fit loop and actual loss; only allocation/compute is doubled."""
    from alphahebe.backends.verl.offline import dpo

    path = tmp_path / "preferences.parquet"
    pd.DataFrame(
        {"prompt": ["q0", "q1"], "chosen": ["yes", "okay"], "rejected": ["no", "bad"]}
    ).to_parquet(path)
    config = _recipe("dpo", path)
    config.alphahebe.dpo.beta = 0.7
    config.alphahebe.dpo.label_smoothing = 0.2
    config.alphahebe.dpo.reference_free = True
    if namespace == "alphaapollo":
        with open_dict(config):
            config.alphaapollo = config.alphahebe
            config.alphaapollo.desired_beta = 0.7
            config.alphaapollo.desired_smoothing = 0.2
            config.alphaapollo.dpo.beta = "${..desired_beta}"
            config.alphaapollo.dpo.label_smoothing = "${oc.select:missing,${..desired_smoothing}}"
            config.alphahebe = {"desired_beta": 0.1, "desired_smoothing": 0.0}
    before = OmegaConf.to_container(config, resolve=False)

    if entrypoint == "main_entry":
        main_entry(config)
    elif entrypoint == "core_main_entry":
        pytest.importorskip("alphacore_cli.off_policy").main_entry(config)
    elif entrypoint == "run_dpo":
        dpo.run_dpo(config)
    else:
        trainer = dpo.build_dpo_trainer(config)
        assert trainer.config.data.require_reference_logps is False
        assert trainer.config.data.validate_reference_metadata is False
        trainer.fit()

    observed = mock_native_allocation
    assert observed.distributed == ([] if entrypoint == "build_dpo_trainer" else ["open", "close"])
    assert observed.saved == [1, 2]
    assert len(observed.batches) == 2
    metrics = [json.loads(line) for line in observed.metrics.read_text().splitlines()]
    # Preferred completions have one more token: the initial policy margin is -0.25.
    logit = torch.tensor(-0.25 * 0.7)
    expected = -torch.nn.functional.logsigmoid(logit) * 0.8
    expected -= torch.nn.functional.logsigmoid(-logit) * 0.2
    assert metrics[0]["data"]["train/loss"] == pytest.approx(expected.item())
    assert metrics[1]["data"]["train/loss"] < metrics[0]["data"]["train/loss"]
    assert all(row["data"]["train/grad_norm"] > 0 for row in metrics)
    if namespace == "alphaapollo":
        assert OmegaConf.to_container(config, resolve=False) == before


def test_mock_sft_compute_failure_propagates_to_its_owned_launcher(
    tmp_path, mock_native_allocation
):
    """Native run_sft lacks an in-process finally; torchrun/job cleanup is tested separately."""
    path = tmp_path / "selected.json"
    _sft_data(path)
    config = _recipe("sft", path)
    config.data.custom_cls.path = "pkg://alphahebe.backends.verl.offline.sft_dataset"
    config.data.custom_cls.name = "NativeTokenDataset"
    mock_native_allocation.fail_compute = True
    with pytest.raises(ComputeFailure, match="native compute"):
        main_entry(config)
    assert not mock_native_allocation.saved

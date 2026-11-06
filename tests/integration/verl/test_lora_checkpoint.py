"""LoRA-only FSDP2 exports must never materialize the frozen base on a GPU."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")


class _Config:
    def save_pretrained(self, path):
        (Path(path) / "config.json").write_text("{}")


class _AdapterModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Module()
        self.proj.base = torch.nn.Linear(1024, 1024, bias=False)
        self.proj.base.requires_grad_(False)
        self.proj.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(1024, 8, bias=False)})
        self.proj.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(8, 1024, bias=False)})
        self.config = _Config()
        self.peft_config = {"default": SimpleNamespace(r=8, lora_alpha=16, task_type="CAUSAL_LM")}


def _save_worker(rank, directory, rendezvous):
    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard
    from torch.distributed.tensor import DTensor
    from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager

    from alphahebe.backends.verl.lora_checkpoint import save_lora_checkpoint

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2)
    torch.manual_seed(23)
    model = _AdapterModel().cuda()
    expected = {
        key: value.detach().cpu().clone()
        for key, value in model.named_parameters()
        if value.requires_grad
    }
    fully_shard(model, mesh=init_device_mesh("cuda", (2,)), offload_policy=CPUOffloadPolicy())
    original = DTensor.redistribute
    gathered = []

    def guarded(self, *args, **kwargs):
        if tuple(self.shape) == (1024, 1024):
            raise AssertionError("Frozen base weight was gathered during adapter checkpoint")
        gathered.append(list(self.shape))
        return original(self, *args, **kwargs)

    DTensor.redistribute = guarded
    try:
        with pytest.raises(AssertionError, match="Frozen base weight was gathered"):
            get_model_state_dict(
                model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
            )
        gathered.clear()
        manager = FSDPCheckpointManager(
            model, None, checkpoint_config={"save_contents": ["hf_model"]}
        )
        save_lora_checkpoint(manager, directory, 1, None)
        assert gathered
        if rank == 0:
            saved = load_file(str(Path(directory) / "huggingface/model.safetensors"))
            assert set(saved) == set(expected)
            assert all(torch.equal(saved[key], value) for key, value in expected.items())
            assert manager.previous_saved_paths == [directory]
            (Path(directory) / "collective-proof.json").write_text(
                json.dumps(
                    {
                        "gathered_shapes": gathered,
                        "adapter_tensors": len(saved),
                        "frozen_base_gathered": False,
                    }
                )
            )
    finally:
        DTensor.redistribute = original
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="requires two CUDA devices for FSDP2 collectives"
)
def test_fsdp2_cpu_offloaded_adapter_export_never_gathers_frozen_base(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(Path(__file__).resolve()),
            str(tmp_path / "checkpoint"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    proof = json.loads((tmp_path / "checkpoint/collective-proof.json").read_text())
    assert proof["adapter_tensors"] == 2
    assert not proof["frozen_base_gathered"]


def test_adapter_export_rejects_additional_trainable_base_weights(tmp_path):
    from alphahebe.backends.verl.lora_checkpoint import save_lora_checkpoint

    model = _AdapterModel()
    model.proj.base.requires_grad_(True)
    with pytest.raises(ValueError, match="only default LoRA A/B"):
        save_lora_checkpoint(SimpleNamespace(model=model), str(tmp_path), 1, None)


if __name__ == "__main__":
    _save_worker(int(os.environ["RANK"]), sys.argv[1], "env://")

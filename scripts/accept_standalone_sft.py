"""Prepare a portable tiny fixture; separately accept real one-GPU native SFT.

Preparation never invokes a trainer. The run mode is a one-shot Linux acceptance
probe through the public service, not a CPU trainer or a resume implementation.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[1] / "configs/acceptance/standalone-sft-tiny-cuda.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(root):
    return {
        str(path.relative_to(root)): digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def offline_environment():
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
    )


def create_model(directory, seed):
    """Same provider-neutral tiny constructor as the sampling fixture; no sampling."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocabulary = {
        word: n
        for n, word in enumerate(
            [
                "<pad>",
                "<unk>",
                "<eos>",
                "user",
                "assistant",
                "system",
                "red",
                "blue",
                "choose",
                "color",
            ]
        )
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template=(
            "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant {% endif %}"
        ),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(vocabulary),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                pad_token_id=0,
                eos_token_id=2,
                bos_token_id=None,
                tie_word_embeddings=False,
            )
        )
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    return tokenizer


def compose_config(profile):
    from hydra import compose, initialize_config_module

    from alphahebe.improvement_service.api import training_config_resource

    resource = training_config_resource("off_policy")
    if resource != "pkg://alphahebe.backends.verl.configs":
        raise RuntimeError("Unexpected public SFT configuration resource")
    with initialize_config_module(config_module=resource.removeprefix("pkg://"), version_base=None):
        config = compose(config_name="sft", overrides=profile["overrides"])
    if (
        config.trainer.total_training_steps,
        config.trainer.total_epochs,
        config.data.train_batch_size,
        config.data.micro_batch_size_per_gpu,
        config.data.max_length,
        config.trainer.resume_mode,
        config.model.lora_rank,
    ) != (2, 2, 4, 2, 64, "disable", 0):
        raise ValueError("This acceptance profile requires two steps and no resume/LoRA")
    return config


def prepare(output, profile_path=PROFILE):
    offline_environment()
    profile = json.loads(profile_path.read_text())
    if (
        profile["schema"] != "alphahebe.standalone-sft-acceptance.v1"
        or profile["model_seed"] != 19
        or profile["timeout_seconds"] != 600
        or profile["rows"] != ["red", "blue", "red", "blue"]
    ):
        raise ValueError("Not the declared tiny SFT acceptance profile")
    config = compose_config(profile)
    output.mkdir(parents=True, exist_ok=False)
    (output / "profile.json").write_bytes(profile_path.read_bytes())
    tokenizer = create_model(output / "model", profile["model_seed"])
    rows = [
        {
            "messages": [
                {"role": "user", "content": "choose " + color},
                {"role": "assistant", "content": color},
            ]
        }
        for color in profile["rows"]
    ]
    lengths = [len(tokenizer.apply_chat_template(row["messages"])) for row in rows]
    if not all(0 < length <= config.data.max_length for length in lengths):
        raise ValueError("Fixture does not fit its declared token bound")
    import pyarrow as pa
    import pyarrow.parquet as pq
    from omegaconf import OmegaConf

    pq.write_table(pa.Table.from_pylist(rows), output / "train.parquet")
    if pq.read_table(output / "train.parquet").to_pylist() != rows:
        raise RuntimeError("Prepared training rows did not round-trip")
    from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

    dataset = MultiTurnSFTDataset(
        parquet_files=[str(output / "train.parquet")], tokenizer=tokenizer, config=config.data
    )
    supervision = [int(dataset[index]["loss_mask"].sum().item()) for index in range(len(dataset))]
    if len(dataset) != 4 or not all(0 < count <= 64 for count in supervision):
        raise ValueError("Pinned SFT dataset must supervise all four bounded rows")
    OmegaConf.save(config, output / "training-config.yaml", resolve=True)
    from alphahebe.integrations.bindings.huggingface import capture_checkpoint

    checkpoint = capture_checkpoint(output / "model")
    report = {
        "status": "prepared",
        "profile": profile["name"],
        "files": files(output),
        "model_checkpoint": json.loads(json.dumps(asdict(checkpoint))),
        "rows": len(rows),
        "supervised_tokens": supervision,
        "token_lengths": lengths,
        "training_executed": False,
        "gpu_acceptance": False,
        "script_sha256": digest(__file__),
        "dependencies": {
            name: metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "tokenizers",
                "pyarrow",
                "hydra-core",
                "omegaconf",
            )
        },
    }
    (output / "prepared.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify_prepared(output):
    report = json.loads((output / "prepared.json").read_text())
    if report["status"] != "prepared" or report["script_sha256"] != digest(__file__):
        raise RuntimeError("Prepared fixture belongs to another script revision")
    published_weights = {}
    if "model_checkpoint" in report:
        from alphahebe.artifacts.model import ModelCheckpoint
        from alphahebe.integrations.bindings.huggingface import resolve_checkpoint

        checkpoint = replace(
            ModelCheckpoint.from_dict(report["model_checkpoint"]),
            directory=str((output / "model").absolute()),
        )
        resolve_checkpoint(checkpoint)
        published_weights = {
            "model/" + item.path: item.sha256
            for item in checkpoint.files
            if item.path.endswith(".safetensors")
        }
    for name, expected in report["files"].items():
        observed = (
            published_weights.get(name) if name.endswith(".safetensors") else digest(output / name)
        )
        if observed != expected:
            raise RuntimeError(f"Prepared input changed: {name}")
    return report


def record_members(distribution, name):
    measured = {}
    for member in distribution.files or ():
        if member.hash is None:
            if str(member).startswith(name + "/") and str(member).endswith(".py"):
                raise RuntimeError(f"Unrecorded provider module: {member}")
            continue
        raw = distribution.locate_file(member).read_bytes()
        actual = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
        if member.hash.mode != "sha256" or actual != member.hash.value or member.size != len(raw):
            raise RuntimeError(f"Installed provider RECORD mismatch: {name}/{member}")
        measured[str(member)] = hashlib.sha256(raw).hexdigest()
    if not measured:
        raise RuntimeError(f"Installed provider has no measured RECORD: {name}")
    return measured


def installed_providers():
    result = {}
    for forbidden in ("alphaapollo", "alphadiana"):
        if importlib.util.find_spec(forbidden) is not None:
            raise RuntimeError(f"Standalone profile must not install {forbidden}")
    for name in ("alphacore", "alphahebe"):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        distribution = metadata.distribution(name)
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        if (
            not origin.is_relative_to(Path(sys.prefix).resolve())
            or "site-packages" not in origin.parts
            or direct.get("dir_info", {}).get("editable")
        ):
            raise RuntimeError(f"{name} must be an independently installed wheel")
        archive_sha = direct.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not isinstance(archive_sha, str) or not re.fullmatch("[0-9a-f]{64}", archive_sha):
            raise RuntimeError(f"{name} must retain its exact installed wheel archive hash")
        measured = record_members(distribution, name)
        result[name] = {
            "version": distribution.version,
            "origin": str(origin),
            "wheel_sha256": archive_sha,
            "metadata_sha256": hashlib.sha256(
                distribution.read_text("METADATA").encode()
            ).hexdigest(),
            "record_sha256": hashlib.sha256(distribution.read_text("RECORD").encode()).hexdigest(),
            "installed_files": measured,
        }
    return result


def admit_gpu(gpu):
    from alphahebe._internal.cuda_devices import cuda_devices

    try:
        devices = cuda_devices(gpu)
    except ValueError as error:
        raise RuntimeError("Run requires Linux and one explicit GPU index or full UUID") from error
    if sys.platform != "linux" or len(devices) != 1:
        raise RuntimeError("Run requires Linux and one explicit GPU index or full UUID")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one explicitly selected CUDA GPU is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The declared native profile requires BF16 support")
    return {
        "visible_device": gpu,
        "name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
    }


def changed_tensors(before, after):
    """A dtype conversion alone must never count as an optimizer update."""
    import torch

    if before.keys() != after.keys():
        raise RuntimeError("Reloaded checkpoint tensor keys changed")
    changed = []
    for name, value in after.items():
        original = before[name]
        if value.shape != original.shape or not torch.isfinite(value).all():
            raise RuntimeError(f"Invalid final tensor: {name}")
        # Native model weights start FP32 and mixed precision is BF16. Also
        # exclude an FP16-only conversion so changing serialization cannot pass.
        equivalents = [
            original.to(dtype).to(value.dtype)
            for dtype in (original.dtype, torch.bfloat16, torch.float16)
        ]
        if not any(torch.equal(value, candidate) for candidate in equivalents):
            changed.append(name)
    if not changed:
        raise RuntimeError("No weight update beyond dtype conversion was observed")
    return changed


def validate_checkpoint(output):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    final = output / "checkpoints/global_step_2/huggingface"
    before = load_file(output / "model/model.safetensors")
    after = load_file(final / "model.safetensors")
    changed = changed_tensors(before, after)
    model = AutoModelForCausalLM.from_pretrained(final, local_files_only=True, torch_dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(final, local_files_only=True)
    initial = AutoTokenizer.from_pretrained(output / "model", local_files_only=True)
    if (
        tokenizer.get_vocab() != initial.get_vocab()
        or tokenizer.chat_template != initial.chat_template
    ):
        raise RuntimeError("Saved tokenizer contract changed")
    for name, value in model.state_dict().items():
        if not torch.equal(value, after[name].to(value.dtype)):
            raise RuntimeError("Fresh model reload differs from saved tensors")
    with torch.inference_mode():
        inputs = tokenizer("user choose red assistant", return_tensors="pt")
        logits = model(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
        ).logits
    if not torch.isfinite(logits).all():
        raise RuntimeError("Freshly reloaded model has nonfinite logits")
    return {
        "checkpoint": str(final),
        "changed_tensors": changed,
        "checkpoint_files": files(final),
        "fresh_reload": True,
    }


def child(output):
    verify_prepared(output)
    if any(
        os.environ.get(name) != value
        for name, value in {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}.items()
    ):
        raise RuntimeError("Internal child requires the admitted one-rank torchrun launch")
    group = {"pid": os.getpid(), "parent": os.getppid(), "group": os.getpgrp()}
    if group["group"] != group["parent"] or os.getsid(0) != group["group"]:
        raise RuntimeError("Torch worker must remain in its owned coordinator process group")
    providers = installed_providers()
    admit_gpu(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    from omegaconf import OmegaConf

    from alphahebe.improvement_service.api import run_off_policy

    (output / "trainer-provider.json").write_text(
        json.dumps({"providers": providers, **group}, indent=2) + "\n"
    )

    # This public entry performs the real pinned-source admission before trainer
    # imports/device/distributed setup. Do not replace it with run_sft directly.
    run_off_policy(OmegaConf.load(output / "training-config.yaml"))


def owned_phase(command, output, phase, timeout, report):
    from alphacore.execution.process_group import stop_process_group

    if sys.platform != "linux":
        raise RuntimeError("Owned training/reload execution requires Linux waitid ownership")
    env = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    env["PYTHONNOUSERSITE"] = "1"
    if phase == "reload":
        env["CUDA_VISIBLE_DEVICES"] = ""
    with (output / (phase + ".log")).open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=output,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        report[phase + "_started"] = True
        report[phase + "_pid"] = process.pid
        error = None
        try:
            deadline = time.monotonic() + timeout
            while os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(command, timeout)
                time.sleep(0.02)
        except BaseException as caught:
            error = caught
        finally:
            # WNOWAIT leaves this exact leader owned even after a normal or
            # nonzero exit. Stop remaining descendants before reaping it.
            try:
                stop_process_group(process)
            except BaseException as caught:
                report[phase + "_cleanup_error"] = repr(caught)
                error = error or caught
            finally:
                code = process.wait(timeout=10)
                report[phase + "_returncode"] = code
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    report[phase + "_cleanup_confirmed"] = True
                    break
                time.sleep(0.02)
        if error is not None:
            raise error
    if code != 0 or not report.get(phase + "_cleanup_confirmed"):
        raise RuntimeError(f"{phase} child failed or its group remains; inspect {phase}.log")


def reload_child(output):
    offline_environment()
    verify_prepared(output)
    providers = installed_providers()
    result = validate_checkpoint(output)
    result.update(providers=providers, pid=os.getpid())
    (output / "reload-report.json").write_text(json.dumps(result, indent=2) + "\n")


def run(output, gpu):
    started = time.monotonic()
    offline_environment()
    verify_prepared(output)
    if (output / "checkpoints").exists() or (output / "run-attempt.json").exists():
        raise RuntimeError("One-shot acceptance cannot resume or reuse checkpoint output")
    providers = installed_providers()
    device = admit_gpu(gpu)
    from alphahebe.backends.verl.runtime.provenance import preflight_training, verify_runtime

    runtime = verify_runtime()
    # Explicit prerequisite probe: actual FlashAttention/trainer imports, not an
    # assertion that an untested CUDA/PyTorch/FlashAttention version is compatible.
    preflight_training("sft")
    report = {
        "status": "failed",
        "providers": providers,
        "device": device,
        "runtime": runtime,
        "training_executed": False,
        "cleanup_confirmed": False,
    }
    with (output / "run-attempt.json").open("x") as record:
        json.dump({"script_sha256": digest(__file__), "resume_supported": False}, record)
    command = [
        sys.executable,
        "-I",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=1",
        "--run-path",
        "--start-method=spawn",
        str(Path(__file__).resolve()),
        "_child",
        str(output),
    ]
    report["command"] = command
    try:
        owned_phase(command, output, "training", 600, report)
        report["training_executed"] = True
        trainer = json.loads((output / "trainer-provider.json").read_text())
        if (
            trainer["providers"] != providers
            or trainer["parent"] != report["training_pid"]
            or trainer["group"] != report["training_pid"]
        ):
            raise RuntimeError("Actual trainer worker has different provider identities")
        reload_command = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "_reload",
            str(output),
        ]
        report["reload_command"] = reload_command
        owned_phase(reload_command, output, "reload", 60, report)
        reloaded = json.loads((output / "reload-report.json").read_text())
        if reloaded["providers"] != providers or reloaded["pid"] == os.getpid():
            raise RuntimeError("Fresh reload process has different provider identities")
        report.update(reloaded)
        report["cleanup_confirmed"] = True
        verify_prepared(output)
        if verify_runtime() != runtime or installed_providers() != providers:
            raise RuntimeError("Runtime identity changed during training")
        report["status"] = "passed"
        return report
    except BaseException as error:
        report["error"] = repr(error)
        raise
    finally:
        report["seconds"] = round(time.monotonic() - started, 3)
        report["training_executed"] = report.get("training_started", False)
        report["logs"] = {
            name: digest(output / name)
            for name in ("training.log", "reload.log")
            if (output / name).is_file()
        }
        (output / "run-report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "_child", "_reload"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.mode == "prepare":
        print(json.dumps(prepare(output), indent=2))
    elif args.mode == "run":
        if args.gpu is None:
            parser.error("run requires --gpu with one explicitly selected CUDA index or full UUID")
        print(json.dumps(run(output, args.gpu), indent=2))
    elif args.mode == "_child":
        child(output)
    else:
        reload_child(output)


if __name__ == "__main__":
    main()

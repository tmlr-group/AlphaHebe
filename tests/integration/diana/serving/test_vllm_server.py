"""Owned-server API profiles and process arguments without starting a GPU process."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.serving import vllm_server


@pytest.fixture
def settings():
    return {
        "inference_python": sys.executable,
        "max_model_len": 128,
        "max_model_calls": 4,
        "timeout": 10,
        "startup_timeout": 10,
        "gpu_memory_utilization": 0.35,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_parallel_size", True),
        ("tensor_parallel_size", 0),
        ("tensor_parallel_size", "2"),
        ("vllm_version", "0.25.0"),
        ("vllm_version", None),
        ("vllm_version", ["0.19.0"]),
        ("tool_call_parser", ""),
        ("tool_call_parser", "module.Parser"),
        ("tool_call_parser", None),
        ("inference_library_path", ""),
        ("inference_library_path", 1),
        ("inference_dtype", "float16"),
        ("inference_dtype", None),
        ("inference_dtype", ["float32"]),
    ],
)
def test_invalid_runtime_options_fail_before_process(settings, field, value):
    with pytest.raises(ValueError, match=field):
        vllm_server.CheckpointServer(None, {**settings, field: value})


def test_server_validates_checkpoint_format_before_runtime_probe(settings, tmp_path, monkeypatch):
    from alphahebe.artifacts.model import ModelCheckpoint

    for name in ("weights", "tokenizer", "template"):
        (tmp_path / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        tmp_path, format="unsupported", tokenizer_files=("tokenizer",), template_files=("template",)
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid checkpoint reached the inference runtime")

    monkeypatch.setattr(vllm_server.subprocess, "check_output", forbidden)
    with pytest.raises(ValueError, match="full Hugging Face"):
        vllm_server.CheckpointServer(checkpoint, settings).start()


def _runtime(monkeypatch, runtime_version):
    calls = SimpleNamespace(commands=[], probes=[], checks=[], stops=[])
    checkpoint = SimpleNamespace(
        directory="/owned/model",
        policy=SimpleNamespace(weights_digest="a" * 64),
        resolve_directory=lambda: calls.checks.append("resolve"),
    )

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            assert address == ("127.0.0.1", 0)

        def getsockname(self):
            return "127.0.0.1", 17001

    class Process:
        terminated = False

        def __init__(self, args, **kwargs):
            calls.commands.append((args, kwargs))

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True
            calls.stops.append("terminate")

        def wait(self, timeout):
            calls.stops.append("wait")

    class Client:
        def __init__(self, **kwargs):
            assert kwargs == {"trust_env": False, "timeout": 2}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, **kwargs):
            assert url == "http://127.0.0.1:17001/v1/models"
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"data": [{"id": "hebe-" + "a" * 64}]},
            )

    def probe(args, **kwargs):
        calls.probes.append((args, kwargs))
        return runtime_version

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    monkeypatch.setattr(vllm_server.socket, "socket", Socket)
    monkeypatch.setattr(vllm_server.subprocess, "check_output", probe)
    monkeypatch.setattr(vllm_server.subprocess, "Popen", Process)
    monkeypatch.setattr(vllm_server.httpx, "Client", Client)
    monkeypatch.setattr(vllm_server, "resolve_checkpoint", lambda value: value.resolve_directory())
    return checkpoint, calls


@pytest.mark.parametrize("profile", ["0.12.0", "0.19.0", "0.19.1", "0.21.0", "0.24.0"])
def test_server_launch_reads_selected_profile_parser_gpus_and_library_path(
    settings, monkeypatch, profile
):
    modern = profile != "0.12.0"
    checkpoint, calls = _runtime(monkeypatch, profile)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    if modern:
        settings.update(
            vllm_version=profile, tool_call_parser="qwen3_coder", tensor_parallel_size=2
        )
    settings["inference_library_path"] = "/owned/cuda/lib:/owned/torch/lib"
    server = vllm_server.CheckpointServer(checkpoint, settings)
    server.start()
    try:
        args, kwargs = calls.commands[0]
        assert args[args.index("--tensor-parallel-size") + 1] == ("2" if modern else "1")
        assert args[args.index("--tool-call-parser") + 1] == ("qwen3_coder" if modern else "hermes")
        assert ("--disable-log-requests" in args) is (not modern)
        assert "--enable-log-requests" not in args
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "3,7"
        assert kwargs["env"]["PATH"] == str(Path(sys.executable).parent) + ":/usr/bin:/bin"
        assert kwargs["env"]["LD_LIBRARY_PATH"] == settings["inference_library_path"]
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert calls.probes[0][0][0] == sys.executable
        assert len(calls.checks) == 2
    finally:
        server.close()
    assert calls.stops == ["terminate", "wait"]
    assert server.log is None


def test_version_mismatch_rejected_before_launch(settings, monkeypatch):
    checkpoint, calls = _runtime(monkeypatch, "0.24.0")
    settings["vllm_version"] = "0.19.0"
    server = vllm_server.CheckpointServer(checkpoint, settings)
    with pytest.raises(ValueError, match="requested vLLM 0.19.0, found 0.24.0"):
        server.start()
    assert not calls.commands
    assert server.log is None


def test_float32_serving_uses_explicit_precision_backend(settings, monkeypatch):
    checkpoint, calls = _runtime(monkeypatch, "0.19.1")
    settings.update(vllm_version="0.19.1", inference_dtype="float32")
    server = vllm_server.CheckpointServer(checkpoint, settings)
    server.start()
    try:
        command, kwargs = calls.commands[0]
        assert command[command.index("--dtype") + 1] == "float32"
        assert command[command.index("--attention-backend") + 1] == "FLEX_ATTENTION"
        assert kwargs["env"]["VLLM_ATTENTION_BACKEND"] == "FLEX_ATTENTION"
        assert kwargs["env"]["NVIDIA_TF32_OVERRIDE"] == "0"
    finally:
        server.close()


def test_float32_gated_delta_net_is_rejected_before_process(settings):
    with pytest.raises(ValueError, match="Gated DeltaNet"):
        vllm_server.CheckpointServer(
            None, {**settings, "inference_dtype": "float32", "gdn_prefill_backend": "triton"}
        )


def test_parallelism_cannot_exceed_confined_devices(settings, monkeypatch):
    checkpoint, calls = _runtime(monkeypatch, "0.19.0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    server = vllm_server.CheckpointServer(
        checkpoint, {**settings, "vllm_version": "0.19.0", "tensor_parallel_size": 2}
    )
    with pytest.raises(ValueError, match="visible GPU"):
        server.start()
    assert not calls.commands


def test_launch_failure_closes_owned_log(settings, monkeypatch):
    checkpoint, calls = _runtime(monkeypatch, "0.12.0")

    def fail(*args, **kwargs):
        raise OSError("cannot launch")

    monkeypatch.setattr(vllm_server.subprocess, "Popen", fail)
    server = vllm_server.CheckpointServer(checkpoint, settings)
    with pytest.raises(OSError, match="cannot launch"):
        server.start()
    assert server.log is None
    assert not calls.commands


@pytest.mark.parametrize("release", ["0.19.1", "0.24.0"])
def test_torch_gdn_selects_verified_fp32_worker(settings, monkeypatch, release):
    checkpoint, calls = _runtime(monkeypatch, release)
    settings.update(vllm_version=release, inference_dtype="float32", gdn_prefill_backend="torch")
    server = vllm_server.CheckpointServer(checkpoint, settings)
    server.start()
    try:
        command, kwargs = calls.commands[0]
        assert command[command.index("--gdn-prefill-backend") + 1] == "triton"
        assert command[command.index("--worker-cls") + 1].endswith(".FP32GDNWorker")
        assert command[command.index("--block-size") + 1] == "512"
        assert kwargs["env"]["TRITON_F32_DEFAULT"] == "ieee"
    finally:
        server.close()


def test_prefetch_and_prefill_controls_reach_owned_server(settings, monkeypatch):
    checkpoint, calls = _runtime(monkeypatch, "0.24.0")
    settings.update(
        vllm_version="0.24.0",
        inference_offload={"group_size": 2, "num_in_group": 1, "prefetch_step": 1},
        prefill_token_budget=64,
    )
    server = vllm_server.CheckpointServer(checkpoint, settings)
    server.start()
    try:
        command, _ = calls.commands[0]
        assert command[command.index("--offload-backend") + 1] == "prefetch"
        assert command[command.index("--offload-group-size") + 1] == "2"
        assert command[command.index("--max-num-batched-tokens") + 1] == "64"
        assert "--enable-chunked-prefill" in command
        assert command[command.index("--max-model-len") + 1] == "128"
    finally:
        server.close()


@pytest.mark.parametrize(
    "offload",
    [
        None,
        {},
        {"group_size": 2},
        {"group_size": True, "num_in_group": 1, "prefetch_step": 1},
        {"group_size": 2, "num_in_group": 3, "prefetch_step": 1},
        {"group_size": 2, "num_in_group": 1, "prefetch_step": 0},
    ],
)
def test_invalid_prefetch_settings_reject_before_launch(settings, offload):
    with pytest.raises(ValueError):
        vllm_server.CheckpointServer(
            None, {**settings, "vllm_version": "0.24.0", "inference_offload": offload}
        )


@pytest.mark.parametrize("budget", [True, 0, 129, float("inf")])
def test_invalid_prefill_budget_rejects_before_launch(settings, budget):
    with pytest.raises(ValueError, match="prefill_token_budget"):
        vllm_server.CheckpointServer(None, {**settings, "prefill_token_budget": budget})


@pytest.mark.parametrize("profile,dtype", [("0.19.0", "float32"), ("0.19.1", "bfloat16")])
def test_torch_gdn_rejects_unverified_profiles(settings, profile, dtype):
    with pytest.raises(ValueError, match="Torch GDN"):
        vllm_server.CheckpointServer(
            None,
            {
                **settings,
                "vllm_version": profile,
                "inference_dtype": dtype,
                "gdn_prefill_backend": "torch",
            },
        )

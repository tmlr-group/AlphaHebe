"""The application facade delegates to one existing execution/history authority."""

import hashlib
import importlib
import inspect
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import alphahebe
from alphahebe.improvement_service import api


def test_cold_service_and_resource_queries_import_no_optional_provider():
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys;sys.path.insert(0,sys.argv[1]);\n"
            + """
import importlib.abc
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'torch','verl','ray','megatron','transformers','alphadiana','alphaapollo'
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.improvement_service import api
assert api.IMPROVEMENT_SERVICE_API_VERSION == 1
assert api.training_config_resource('off_policy') == 'pkg://alphahebe.backends.verl.configs'
assert api.training_config_resource('hf') == 'pkg://alphahebe.backends.verl.configs'
assert api.training_config_resource('native') == 'pkg://alphahebe.integrations.apollo.on_policy.configs'
assert not any(
    name.startswith(('alphahebe.backends.', 'alphahebe.integrations.apollo.'))
    for name in sys.modules
)
for name in (
    'run_off_policy', 'run_hf_training', 'run_apple_metal_sft',
    'run_native_training', 'run_pretraining',
):
    assert callable(getattr(api, name))
""",
            root,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    ("public", "module", "attribute"),
    [
        ("run_off_policy", "alphahebe.backends.verl.off_policy", "main_entry"),
        ("run_hf_training", "alphahebe.backends.verl.hf_training", "run_hf_training"),
        ("run_apple_metal_sft", "alphahebe.backends.huggingface.sft", "run_request"),
        ("run_native_training", "alphahebe.integrations.apollo.training", "run_native_training"),
        ("run_pretraining", "alphahebe.backends.megatron.main_pretrain", "main_entry"),
        ("NumericJobs", "alphahebe.workflows.jobs", "NumericJobs"),
        ("run_pipeline", "alphahebe.workflows.fixed.runtime", "run_pipeline"),
        ("RunRepository", "alphahebe.runs", "RunRepository"),
        ("RunHistory", "alphahebe.runs.history", "RunHistory"),
    ],
)
def test_service_operations_are_the_existing_callable_with_unchanged_signature(
    public, module, attribute
):
    direct = getattr(importlib.import_module(module), attribute)
    exposed = getattr(api, public)
    assert exposed is direct
    assert inspect.signature(exposed) == inspect.signature(direct)


def test_unavailable_service_operations_are_not_silently_substituted():
    with pytest.raises(AttributeError):
        _ = api.continue_training
    with pytest.raises(AttributeError):
        _ = api.unknown_method
    with pytest.raises(ValueError, match="Unknown training profile"):
        api.training_config_resource("cpu_sft_fallback")


@pytest.mark.parametrize(
    ("lora", "message"),
    [([65, 8], "LoRA rank"), (None, "no larger than 16777216 bytes")],
)
def test_apple_metal_sft_rejects_unbounded_inputs(tmp_path, monkeypatch, lora, message):
    from alphahebe.backends.huggingface import sft

    batch = tmp_path / "batch.json"
    with batch.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    monkeypatch.setattr(sft.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(sft.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        sft.ModelCheckpoint, "from_dict", lambda _: SimpleNamespace(verify=lambda: baseline)
    )
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=message):
        api.run_apple_metal_sft(
            {
                "checkpoint": {},
                "batch_path": str(batch.resolve()),
                "batch_sha256": "0" * 64,
                "output_dir": str(output),
                "total_steps": 1,
                "learning_rate": 0.01,
                "max_sequence_length": 8,
                "seed": 0,
                "lora": lora,
            }
        )
    assert not output.exists()


def test_read_reconcile_cancel_reopen_preserves_one_original_job_without_dispatch(
    tmp_path, monkeypatch
):
    from alphahebe.workflows import jobs as owner

    monkeypatch.setattr(
        owner.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected dispatch")
    )
    repository = api.RunRepository(tmp_path / "records")
    repository.create_run("run", {"purpose": "service-contract"})
    jobs = api.NumericJobs(repository, tmp_path / "jobs")
    directory = jobs.root / hashlib.sha256(b"job").hexdigest()
    reservation = repository.reserve_job(
        job_id="job",
        run_id="run",
        request_digest="b" * 64,
        plan_digest="c" * 64,
        inputs={"directory": str(directory)},
        implementation={"fixture": "owned-no-dispatch"},
    )
    assert jobs.status("job") == reservation.job
    assert repository.get_job("job").state == "pending"
    assert jobs.reconcile("job").state == "uncertain"
    cancelling = jobs.cancel("job")
    assert cancelling.state == "cancelling"
    reopened = api.NumericJobs(api.RunRepository(repository.root), jobs.root)
    assert reopened.status("job") == cancelling
    assert reopened.status("job").job_id == reservation.job.job_id
    assert reopened.status("job").request_digest == reservation.job.request_digest
    assert reopened.status("job").cleanup_confirmed is False
    assert len(repository.list_jobs("run")) == 1
    with pytest.raises(RuntimeError):
        reopened.result("job")


def test_training_admission_exception_remains_exact_through_public_port(monkeypatch):
    from alphahebe.backends.verl import provenance

    failure = RuntimeError("unapproved native source")

    def refuse():
        raise failure

    monkeypatch.setattr(provenance, "verify_runtime", refuse)
    for operation in (api.run_hf_training, api.run_native_training):
        with pytest.raises(RuntimeError) as caught:
            operation(object())
        assert caught.value is failure

"""Constructed CLI reconstruction pins source-executor and pipeline-leaf identities."""

import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from alphacore_cli.improvement.replay import main as replay_main

from alphahebe.integrations.diana.harnesses import pi_source_target
from alphahebe.integrations.diana.runtime import replay
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.runs.records import TrialExecution
from alphahebe.workflows.fixed.task import factory_identity
from tests.integration.diana.harnesses.test_pi_source_target import envelope, materializer, target


def target_model():
    config = asdict(target())
    return {
        "provider": config.pop("provider"),
        "model": config.pop("model"),
        "api_key_env": config.pop("api_key_env"),
        "base_url": config.pop("base_url"),
        "backend": "pi",
        "options": config,
    }


def leaf_identity(executor_identity):
    return {
        "envelope": envelope().public_identity(),
        "executor": executor_identity,
        "binding": factory_identity(
            "alphahebe.workflows.fixed.tasks.pi_native_program:pi_native_source_executor"
        ),
        "model_identity_binding": factory_identity(
            "alphahebe.workflows.fixed.tasks.pi_native_program:pi_source_model_identity"
        ),
        "projection": factory_identity(
            "alphahebe.workflows.fixed.tasks.pi_native_program:pi_source_training_projection"
        ),
        "target_model": target_model(),
        "authority": "search",
        "candidate_id": "candidate",
        "public_input": {},
        "training_guidance": {},
    }


@pytest.mark.parametrize("change", ["target", "dataset", "binding", "executor"])
def test_pipeline_source_replay_refuses_tampered_nested_authority(change):
    executor = SimpleNamespace(identity={"source_executor": "pi_native_source"}, target=target())
    recorded = leaf_identity(executor.identity)
    requested = envelope()
    if change == "target":
        recorded["target_model"]["model"] = "other"
    elif change == "dataset":
        requested = envelope(benchmark_config={"task": {"id": "different"}, "authority": "search"})
    elif change == "binding":
        recorded["binding"]["sha256"] = "f" * 64
    else:
        recorded["executor"] = {"source_executor": "other"}
    with pytest.raises(ValueError):
        replay._PipelineSourceReplay(executor, recorded, requested)


def test_source_cli_reconstructs_nested_leaf_without_trusted_source_fallback(
    tmp_path, monkeypatch, capsys
):
    source = materializer()
    policy = asdict(source.policy)
    policy["allowed_selectors"] = [asdict(selector) for selector in source.policy.allowed_selectors]
    executor_identity = {
        "source_executor": "pi_native_source",
        "source_revision": source.revision,
        "source_policy": policy,
        "source_harness": {"entrypoint": "harness.mjs"},
        "execution_context": "public",
    }
    recorded = leaf_identity(executor_identity)
    original = TrialExecution("original", "run", "version", "complete", recorded)
    repository = SimpleNamespace(get_execution=lambda _: original)
    monkeypatch.setattr(replay, "RunRepository", lambda _: repository)
    calls = []

    def create(output, configured, **kwargs):
        calls.append((output, configured, kwargs))
        return SimpleNamespace(identity=copy.deepcopy(executor_identity), target=target())

    monkeypatch.setattr(pi_source_target, "PiSourceTargetDianaExecutor", create)
    seen = []

    def linked(repo, execution, executor, *, idempotency_key):
        seen.append((repo, execution, executor, idempotency_key))
        assert canonical_bytes(executor.identity) == canonical_bytes(
            {
                key: value
                for key, value in recorded.items()
                if key not in {"authority", "candidate_id"}
            }
        )
        return TrialExecution(
            "linked",
            "run",
            "version",
            "complete",
            original.envelope,
            replay_of_execution_id="original",
        )

    monkeypatch.setattr(replay, "replay_execution", linked)
    settings = tmp_path / "evaluation.json"
    settings.write_text(json.dumps(asdict(envelope())))
    model = tmp_path / "target.json"
    model.write_text(json.dumps(asdict(target())))
    assert (
        replay_main(
            [
                str(tmp_path / "history"),
                "original",
                str(settings),
                "--output",
                str(tmp_path / "new"),
                "--key",
                "one",
                "--target-config",
                str(model),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["replay_of_execution_id"] == "original"
    assert calls[0][2]["materializer"].revision == source.revision
    assert calls[0][2]["harness"].entrypoint == "harness.mjs"
    assert seen[0][3] == "one" and repository.get_execution("original") == original


def test_aggregate_batch_replay_names_leaf_requirement(tmp_path, monkeypatch):
    original = SimpleNamespace(envelope={"batch": {"split": "train"}})
    monkeypatch.setattr(
        replay, "RunRepository", lambda _: SimpleNamespace(get_execution=lambda _: original)
    )
    with pytest.raises(ValueError, match="select a leaf"):
        replay_main(
            [
                str(tmp_path),
                "batch",
                "not-read.json",
                "--output",
                str(tmp_path / "new"),
                "--key",
                "one",
            ]
        )

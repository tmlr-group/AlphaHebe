"""Frozen configuration and scientific-budget guards for automatic recovery."""

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.optimization import automatic_recovery as recovery
from alphahebe.integrations.diana.optimization.identity_transition import (
    bind_public_recovery,
    validate_continuation_identity,
)
from alphahebe.runs.search_journal import SearchJournal


def test_recovery_uses_original_config_and_never_rewrites_its_plan(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.optimization import optimize

    config = {"method": "meta_harness", "acceptance": {"promotion": "disabled"}, "max_trials": 10}
    identity = {"config_digest": digest(config), "search": {"runtime": {"original": True}}}
    SearchJournal(tmp_path / "native/private/search-calls.json", identity)
    write_json(tmp_path / "execution-plan.json", {"route": "native", "configuration": config})
    write_json(tmp_path / "resolved-plan.json", {"original_budget": 30})
    frozen = (tmp_path / "execution-plan.json").read_bytes()
    selected, calls = [], []
    monkeypatch.setattr(recovery, "select_original_runtime", lambda value: selected.append(value))

    def run(saved, output, **kwargs):
        calls.append((saved, output, kwargs))
        return {"complete": True}

    monkeypatch.setattr(optimize, "run", run)
    result = recovery.run_recovery(tmp_path)
    assert calls == [(config, tmp_path / "native", {"resume": True, "recover": True})]
    assert selected == [{"original": True}]
    assert result["plan_digest"] == digest({"original_budget": 30})
    assert (tmp_path / "execution-plan.json").read_bytes() == frozen
    with pytest.raises(ValueError, match="already complete"):
        recovery.run_recovery(tmp_path)


def test_modified_execution_plan_cannot_be_recovered(tmp_path, monkeypatch):
    config = {"method": "meta_harness", "acceptance": {"promotion": "disabled"}, "seed": 0}
    SearchJournal(tmp_path / "native/private/search-calls.json", {"config_digest": digest(config)})
    config["seed"] = 1
    write_json(tmp_path / "execution-plan.json", {"route": "native", "configuration": config})
    monkeypatch.setattr(
        recovery, "select_original_runtime", lambda *_: pytest.fail("provider selected")
    )
    with pytest.raises(ValueError, match="exact original"):
        recovery.run_recovery(tmp_path)


def test_same_identity_continuation_rejects_type_changes():
    old = {"seed": 0}
    new = {"seed": False}
    binding = {
        "schema": "alphahebe.diana.same-identity-continuation.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    with pytest.raises(ValueError, match="differs"):
        validate_continuation_identity(old, new, binding)


def test_later_code_epoch_keeps_original_transition_and_all_history(tmp_path):
    old = {"search": {"implementation": {"code_digest": "a" * 64}}}
    search = SearchJournal(tmp_path / "search-calls.json", old)
    search.call({"kind": "search"}, lambda: {"status": "failed"})
    method = SearchJournal(tmp_path / "method-calls.json", old)
    method.call({"kind": "proposal"}, lambda: {"saved": True})
    before = {
        name: (tmp_path / name).read_bytes() for name in ["search-calls.json", "method-calls.json"]
    }
    for code in ["b", "c"]:
        new = {"search": {"implementation": {"code_digest": code * 64}}}
        binding = {
            "schema": "alphahebe.diana.code-transition.v1",
            "old_identity_digest": digest(old),
            "new_identity_digest": digest(new),
        }
        bind_public_recovery(tmp_path, old, new, binding)
        if code == "b":
            original = (tmp_path / "code-transition-v1.json").read_bytes()
    assert (tmp_path / "code-transition-v1.json").read_bytes() == original
    assert len(list(tmp_path.glob("code-transition-v1*.json"))) == 2
    assert all((tmp_path / name).read_bytes() == content for name, content in before.items())


@pytest.mark.parametrize("approval", ["../../approval-old.json", "", "/tmp/approval-old.json"])
def test_recovery_approval_cannot_select_external_or_implicit_trust(monkeypatch, approval):
    from alphahebe.integrations.diana.runtime.provenance import _approved_runtime

    monkeypatch.setenv("HEBE_DIANA_RECOVERY_APPROVAL", approval)
    with pytest.raises(RuntimeError, match="Invalid explicit"):
        _approved_runtime()


@pytest.mark.parametrize("immutable_envelope", [False, True])
def test_existing_v1_continuation_is_reused_without_dispatch(tmp_path, immutable_envelope):
    from types import SimpleNamespace

    from alphahebe._internal.immutable import freeze_mapping
    from alphahebe.integrations.diana.optimization.automatic_recovery import registered_recoveries

    old = {"search": {"implementation": {"code_digest": "a" * 64}}}
    new = {"search": {"implementation": {"code_digest": "b" * 64}}}
    binding = {
        "original_execution_id": "original",
        "transition": {
            "schema": "alphahebe.diana.code-transition.v1",
            "old_identity_digest": digest(old),
            "new_identity_digest": digest(new),
        },
    }
    write_json(
        tmp_path / "math-recovery-v1.json",
        {
            "old_identity": old,
            "new_identity": new,
            "binding": binding,
        },
    )
    original = SimpleNamespace(
        execution_id="original",
        run_id="run",
        status="failed",
        envelope={"candidate_id": "baseline"},
    )
    linked = SimpleNamespace(
        execution_id="linked",
        replay_of_execution_id="original",
        status="complete",
        envelope={**new["search"], "authority": "search", "candidate_id": "baseline"},
    )
    if immutable_envelope:
        linked.envelope = freeze_mapping(linked.envelope)
    original_record = (tmp_path / "math-recovery-v1.json").read_bytes()
    repository = SimpleNamespace(
        get_execution=lambda _: original, list_executions=lambda _: [linked]
    )
    assert registered_recoveries(tmp_path, old, repository=repository, run_id="run") == [
        {
            "candidate_id": "baseline",
            "original_execution_id": "original",
            "linked_execution_id": "linked",
        }
    ]
    assert (tmp_path / "math-recovery-v1.json").read_bytes() == original_record
    expected_envelope = linked.envelope
    linked.envelope = freeze_mapping(
        {**new["search"], "authority": "search", "candidate_id": "baseline", "seed": 1}
    )
    with pytest.raises(ValueError, match="completed linked execution"):
        registered_recoveries(tmp_path, old, repository=repository, run_id="run")
    linked.envelope = expected_envelope
    linked.status = "pending"
    with pytest.raises(ValueError, match="completed linked execution"):
        registered_recoveries(tmp_path, old, repository=repository, run_id="run")

import copy

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.optimization.identity_transition import validate_code_transition


def test_code_transition_is_bound_and_rejects_other_changes():
    old = {"search": {"implementation": {"code_digest": "a" * 64}, "model": "frozen", "seed": 0}}
    new = copy.deepcopy(old)
    new["search"]["implementation"]["code_digest"] = "b" * 64
    binding = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    validate_code_transition(old, new, binding)
    changed = copy.deepcopy(new)
    changed["search"]["model"] = "different"
    with pytest.raises(ValueError, match="binding mismatch"):
        validate_code_transition(old, changed, binding)
    binding["new_identity_digest"] = digest(changed)
    with pytest.raises(ValueError, match="non-code change"):
        validate_code_transition(old, changed, binding)
    binding["new_identity_digest"] = digest(old)
    with pytest.raises(ValueError, match="distinct implementation"):
        validate_code_transition(old, old, binding)


def test_transition_rejects_json_type_changes_even_when_python_values_compare_equal():
    old = {"search": {"implementation": {"code_digest": "a" * 64}, "seed": 0}}
    new = {"search": {"implementation": {"code_digest": "b" * 64}, "seed": False}}
    binding = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    with pytest.raises(ValueError, match="non-code change"):
        validate_code_transition(old, new, binding)


def test_transition_keeps_journal_and_budget_bound_to_original_identity(tmp_path):
    from alphahebe.runs.budget import RunBudget, RunBudgetLedger
    from alphahebe.runs.search_journal import SearchJournal

    old = {"search": {"implementation": {"code_digest": "a" * 64}}}
    new = {"search": {"implementation": {"code_digest": "b" * 64}}}
    binding = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    journal_path = tmp_path / "calls.json"
    budget_path = tmp_path / "budget.json"
    budget = RunBudget(proposer_calls=2)
    ledger = RunBudgetLedger(budget_path, budget, old)
    journal = SearchJournal(journal_path, old)
    ledger.reserve("proposer_calls")
    assert journal.call({"kind": "proposal"}, lambda: {"candidate": "saved"}) == {
        "candidate": "saved"
    }
    with pytest.raises(RuntimeError, match="preflight interrupted"):
        journal.call(
            {"kind": "candidate_effect"},
            lambda: (_ for _ in ()).throw(RuntimeError("preflight interrupted")),
        )
    before = budget_path.read_bytes()
    validate_code_transition(old, new, binding)
    ledger = RunBudgetLedger(budget_path, budget, old, resume=True)
    journal = SearchJournal(journal_path, old, resume=True)
    assert journal.call({"kind": "proposal"}, lambda: pytest.fail("proposal repeated")) == {
        "candidate": "saved"
    }
    request = {"kind": "candidate_effect"}
    assert journal.call(
        request,
        lambda: pytest.fail("pending effect repeated as ordinary dispatch"),
        reconcile=lambda recorded: {"request": recorded, "result": {"reason": None}},
    ) == {"reason": None}
    journal.finish()
    assert ledger.snapshot()["reserved"]["proposer_calls"] == 1
    assert budget_path.read_bytes() == before
    with pytest.raises(ValueError, match="identity changed"):
        SearchJournal(journal_path, new, resume=True)
    with pytest.raises(ValueError, match="identity changed"):
        RunBudgetLedger(budget_path, budget, new, resume=True)

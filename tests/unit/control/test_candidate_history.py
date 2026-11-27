"""Actual Python candidate execution through canonical proposal and history paths."""

import hashlib
import subprocess
import sys
from dataclasses import dataclass

import pytest

from alphahebe.integrations.bindings.source import SourceMutationPolicy, SourceSelector, SourceTree
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.optimization.lifecycle.proposal.history import CandidateHistory
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs import IdempotencyConflict, RunRepository
from alphahebe.runs.history import RunHistory
from alphahebe.runs.restoration import fork_version, materialize_version, restore_version
from alphahebe.runs.search_journal import SearchJournal

REVISION = "a" * 40
TOKEN = "public-constructed-fixture-token"


@dataclass
class ScriptedSession:
    script: object
    calls: int = 0

    @property
    def identity(self):
        return {"backend": "public-constructed-session", "version": 1}

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.calls += 1
        self.script({tool.name: tool.handler for tool in tools})
        return OptimizerSessionResult("done", {}, (), self.identity)


class PythonCollector:
    """Run the committed public Python bytes, not a candidate-ID score lookup."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.calls = []

    def collect(self, version, candidate_id, *, timeout_s=None):
        tree = self.adapter.read_config(version)
        code = tree.files["solver.py"]
        self.calls.append((version.version_id, candidate_id, hashlib.sha256(code).hexdigest()))
        completed = subprocess.run(
            [sys.executable, "-I", "-c", code.decode()],
            check=True,
            text=True,
            capture_output=True,
            timeout=min(timeout_s, 3) if timeout_s is not None else 3,
        )
        score = float(completed.stdout.strip())
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="complete",
            artifact_digest=version.artifact_digest,
            evaluator_digest="public-python-numeric-v1",
            execution_digest=hashlib.sha256(
                version.artifact_digest.encode() + completed.stdout.encode()
            ).hexdigest(),
            score=score,
            rewards=(score,),
            successes=(score > 0,),
            trajectory_refs=(f"public-python://{candidate_id}",),
        )


def make_adapter(repository, run_id):
    policy = SourceMutationPolicy(frozenset({SourceSelector("solver.py", "replace_file")}))
    adapter = SourceArtifactAdapter(
        repository, run_id, revision=REVISION, policy=policy, method_id="public-python"
    )
    return adapter, policy


def seed(repository, adapter, run_id):
    repository.create_run(run_id, {"kind": "public-constructed-python"})
    return adapter.seed(SourceTree(REVISION, {"solver.py": b"print(0)\n"}))


def diagnose(tools):
    evidence = tools["read_evidence"]({"candidate_id": "baseline"})
    return tools["record_diagnosis"](
        {
            "candidate_id": "baseline",
            "evidence_ids": evidence["evidence_ids"],
            "finding": "The executed program returned zero.",
            "hypothesis": "Changing the numeric computation changes the measured output.",
            "proposed_change": "Change only solver.py.",
            "validation_plan": "Execute the actual candidate and compare its output.",
        }
    )["diagnosis_id"]


def propose(tools, code):
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    diagnosis = diagnose(tools)
    return tools["propose_candidate"](
        {
            "parent_id": "baseline",
            "files": {"solver.py": code},
            "diagnosis_id": diagnosis,
            "rationale": "Test the changed public Python computation.",
        }
    )["candidate_id"]


def build_controller(repository, adapter, baseline, policy, script, *, journals=None, resume=False):
    session = ScriptedSession(script)
    collector = PythonCollector(adapter)
    envelopes = {
        authority: {
            "runtime": "public-python-subprocess-v1",
            "model": "no-model",
            "task_scope": ["public-numeric-output"],
            "repeats": 1,
            "scorer": "public-python-numeric-v1",
        }
        for authority in ("search", "promotion")
    }
    wrappers = []
    for authority in ("search", "promotion"):
        wrapped = RepositoryEvidenceCollector(
            collector,
            repository,
            run_id=baseline.run_id,
            authority=authority,
            envelope=envelopes[authority],
        )
        if journals is not None:
            wrapped = JournalEvidenceCollector(
                wrapped,
                SearchJournal(journals / f"{authority}.json", {"fixture": "public"}, resume=resume),
                repository,
                baseline.run_id,
                authority,
                access_token=TOKEN if authority == "promotion" else None,
            )
        wrappers.append(wrapped)
    journal = (
        SearchJournal(journals / "method.json", {"fixture": "public"}, resume=resume)
        if journals is not None
        else None
    )
    optimizer = AgentWorkflowOptimizer(
        method="gepa",
        session=session,
        artifact_adapter=SourceFileAdapter(adapter.materializer),
        objective="Increase the public numeric program output",
        journal=journal,
        feedback=lambda measured: {
            "per_task": {"public-numeric-output": measured.score},
            "evidence_ids": [measured.candidate_id],
            "examples": [
                {
                    "task_id": "public-numeric-output",
                    "input": "Execute solver.py.",
                    "output": str(measured.score),
                    "score": measured.score,
                }
            ],
        },
        feedback_identity={"schema": "public-numeric-feedback-v1"},
    )
    controller = WorkflowOptimizationController(
        optimizer,
        adapter,
        budget=TrialBudget(4),
        mutation_policy=policy,
        search_collector=wrappers[0],
        promotion_collector=wrappers[1],
        repository=repository,
        run_id=baseline.run_id,
    )
    return controller, session, collector


@pytest.fixture
def setup(tmp_path):
    repository = RunRepository(tmp_path / "history", protected_access_token=TOKEN)
    adapter, policy = make_adapter(repository, "public")
    baseline = seed(repository, adapter, "public")
    return repository, adapter, policy, baseline


def success_script(code="print(1)\n"):
    def script(tools):
        name = propose(tools, code)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["finish"]({"candidate_id": name, "reason": "Actual execution improved the output."})

    return script


def test_proposed_unmeasured_code_is_canonical_before_tool_returns(setup):
    repository, adapter, policy, baseline = setup
    observed = []

    def script(tools):
        name = propose(tools, "print(9)\n")
        versions = repository.list_versions("public")
        assert len(versions) == 2
        child = versions[-1]
        assert child.mutation["candidate_id"] == name
        assert adapter.read_config(child).files["solver.py"] == b"print(9)\n"
        assert not any(
            execution.artifact_version_id == child.version_id
            for execution in repository.list_executions("public")
        )
        observed.append(child.version_id)
        # Intentionally stop without evaluating the outstanding proposal.

    controller, _, collector = build_controller(repository, adapter, baseline, policy, script)
    result = controller.run(baseline)
    assert not result.promoted and observed
    assert len(collector.calls) == 1
    assert repository.load_payload(observed[0])
    assert repository.current_version("public") == baseline.version_id


def test_selected_version_reuses_proposal_and_actual_code_is_executed(setup):
    repository, adapter, policy, baseline = setup
    controller, _, collector = build_controller(
        repository, adapter, baseline, policy, success_script()
    )
    result = controller.run(baseline)
    assert result.promoted
    versions = repository.list_versions("public")
    assert len(versions) == 2
    assert result.selected_version == versions[-1]
    assert repository.current_version("public") == result.selected_version.version_id
    assert len(collector.calls) == 4  # two search and two independent promotion calls
    assert {row[0] for row in collector.calls} == {version.version_id for version in versions}
    executions = repository.list_executions("public")
    child_executions = [
        row for row in executions if row.artifact_version_id == result.selected_version.version_id
    ]
    assert len(child_executions) == 2
    promotion = next(row for row in executions if row.envelope["authority"] == "promotion")
    with pytest.raises(PermissionError):
        repository.load_execution_evidence(promotion.execution_id)
    public_view = RunHistory(repository).inspect("public")
    assert any(row["evidence_state"] == "protected" for row in public_view["measurements"])
    assert adapter.read_config(result.selected_version).files["solver.py"] == b"print(1)\n"


@pytest.mark.parametrize("code", ["print(0 + 0)\n", "raise RuntimeError('public-failure')\n"])
def test_rejected_or_failed_execution_does_not_erase_candidate(setup, code):
    repository, adapter, policy, baseline = setup

    def script(tools):
        name = propose(tools, code)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["finish"]({"candidate_id": "baseline", "reason": "No valid improvement."})

    controller, _, collector = build_controller(repository, adapter, baseline, policy, script)
    result = controller.run(baseline)
    assert not result.promoted
    versions = repository.list_versions("public")
    assert len(versions) == 2
    assert adapter.read_config(versions[-1]).files["solver.py"] == code.encode()
    saved = [
        row
        for row in repository.list_executions("public")
        if row.artifact_version_id == versions[-1].version_id
    ]
    assert len(saved) == 1
    assert saved[0].status == ("failed" if code.startswith("raise") else "complete")
    state = RunHistory(repository).version(versions[-1].version_id)["search_state"]
    assert state["state"] == ("failed" if code.startswith("raise") else "evaluated")
    assert len(collector.calls) == 2
    assert repository.current_version("public") == baseline.version_id


def test_registered_aliases_are_idempotent_and_keep_merge_and_revision_lineage(setup):
    repository, adapter, policy, baseline = setup
    registry = CandidateHistory(repository, "public", adapter, baseline, policy)
    tree = adapter.read_config(baseline)
    first = SourceTree(REVISION, {"solver.py": b"print(1)\n"})
    one = registry.register(first, candidate_id="one", parent_ids=("baseline",))
    assert registry.register(first, candidate_id="one", parent_ids=("baseline",)) == one
    two = registry.register(
        SourceTree(REVISION, {"solver.py": b"print(2)\n"}),
        candidate_id="two",
        parent_ids=("baseline",),
    )
    merged = registry.register(
        SourceTree(REVISION, {"solver.py": b"print(3)\n"}),
        candidate_id="merged",
        parent_ids=("one", "two"),
    )
    assert merged.parent_version_ids == (one.version_id, two.version_id)
    repaired = registry.register(
        SourceTree(REVISION, {"solver.py": b"print(4)\n"}),
        candidate_id="repair",
        parent_ids=("baseline",),
        repair_of="one",
    )
    assert repaired.parent_version_ids == (baseline.version_id,)
    assert repaired.mutation["repair_of"] == one.version_id
    with pytest.raises(ValueError, match="changed"):
        registry.resolve(tree, "one")
    with pytest.raises(IdempotencyConflict):
        registry.register(tree, candidate_id="one", parent_ids=("baseline",))
    assert len(repository.list_versions("public")) == 5


def test_restore_then_fork_old_bytes_and_continue_without_copying_scores(setup, tmp_path):
    repository, adapter, policy, baseline = setup
    controller, _, collector = build_controller(
        repository, adapter, baseline, policy, success_script()
    )
    result = controller.run(baseline)
    target = materialize_version(
        repository, result.selected_version.version_id, tmp_path / "selected"
    )
    prior_calls = len(collector.calls)
    prior_executions = repository.list_executions("public")
    restore_version(
        repository,
        run_id="public",
        version_id=baseline.version_id,
        destination=target,
        expected_previous_version_id=result.selected_version.version_id,
        reason="Inspect historical baseline",
        idempotency_key="restore-baseline",
    )
    assert (target / "solver.py").read_bytes() == b"print(0)\n"
    assert len(collector.calls) == prior_calls
    assert repository.list_executions("public") == prior_executions
    fork = fork_version(
        repository,
        baseline.version_id,
        new_run_id="continued",
        reason="Independent continuation from historical baseline",
        idempotency_key="continue",
    )
    assert repository.load_payload(fork.version_id) == repository.load_payload(baseline.version_id)
    assert not repository.list_executions("continued")
    fresh_adapter, fresh_policy = make_adapter(repository, "continued")
    continued, _, actual = build_controller(
        repository, fresh_adapter, fork, fresh_policy, success_script("print(2)\n")
    )
    next_result = continued.run(fork)
    assert next_result.promoted and len(actual.calls) == 4
    assert repository.current_version("public") == baseline.version_id
    assert repository.current_version("continued") == next_result.selected_version.version_id
    assert repository.list_executions("public") == prior_executions


def test_completed_journal_replay_does_not_register_or_execute_twice(setup, tmp_path):
    repository, adapter, policy, baseline = setup
    journals = tmp_path / "journals"
    journals.mkdir()
    first, _, actual = build_controller(
        repository, adapter, baseline, policy, success_script(), journals=journals
    )
    result = first.run(baseline)
    assert result.promoted
    versions = repository.list_versions("public")
    executions = repository.list_executions("public")

    def no_new_session(tools):
        raise AssertionError("completed optimizer must not call a new session")

    replay, session, no_actual_calls = build_controller(
        repository, adapter, baseline, policy, no_new_session, journals=journals, resume=True
    )
    restored = replay.run(baseline)
    assert restored.selected_version == result.selected_version
    assert repository.list_versions("public") == versions
    assert repository.list_executions("public") == executions
    assert session.calls == 0 and not no_actual_calls.calls
    assert len(actual.calls) == 4

    repository.record_selection(
        run_id="public",
        selected_version_id=baseline.version_id,
        expected_previous_version_id=result.selected_version.version_id,
        reason="Manual historical artifact choice",
        idempotency_key="manual-after-completion",
    )
    after_restore, _, no_calls = build_controller(
        repository, adapter, baseline, policy, no_new_session, journals=journals, resume=True
    )
    after_restore.run(baseline)
    assert repository.current_version("public") == baseline.version_id
    assert not no_calls.calls
    assert repository.list_executions("public") == executions


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        None,
        {"parent_id": [], "files": {}, "diagnosis_id": "missing", "rationale": "why"},
    ],
)
def test_malformed_candidate_is_logged_and_session_can_continue(setup, arguments):
    repository, adapter, policy, baseline = setup
    rejections = []

    def script(tools):
        rejections.append(tools["propose_candidate"](arguments))
        success_script()(tools)

    controller, _, actual = build_controller(repository, adapter, baseline, policy, script)
    result = controller.run(baseline)
    assert rejections[0]["status"] == "rejected"
    assert result.promoted and len(actual.calls) == 4
    rejected = [
        row for row in repository.list_attempts("public") if row.method_id == "candidate-validation"
    ]
    assert len(rejected) == 1
    assert rejected[0].status == "rejected"
    assert rejected[0].parent_version_ids == (baseline.version_id,)
    assert rejected[0].proposal["request_digest"]

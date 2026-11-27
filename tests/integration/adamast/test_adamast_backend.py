"""Optional AdaMAST custom-harness adapter tests."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import alphahebe.integrations.adamast.backend as adapter_module
from alphahebe.integrations.adamast.backend import (
    AdaMastBackendConfig,
    AdaMastDiagnosisBackend,
)
from alphahebe.optimization.evidence import DiagnosticTrace


def _trace(trace_id: str) -> DiagnosticTrace:
    return DiagnosticTrace(
        problem_id=trace_id,
        task=f"public task {trace_id}",
        raw_trajectory=f"[USER] task {trace_id}\n[ASSISTANT] result",
        metadata={"source_identity": trace_id},
    )


@dataclass
class _GenerationTrace:
    problem_id: str
    task: str
    raw_trajectory: str
    metadata: dict[str, Any]


class _Diagnosis:
    def __init__(self, trace_id: str, *, none_apply: bool = False) -> None:
        self._trace_id = trace_id
        self._none_apply = none_apply

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self._trace_id,
            "failure_modes": (
                []
                if self._none_apply
                else [
                    {
                        "code": "MAST-1",
                        "evidence": "[ASSISTANT] result",
                        "confidence": "high",
                    }
                ]
            ),
            "none_apply": self._none_apply,
            "judge_metadata": {"judge": "selection", "model": "test-model"},
        }


class _Judge:
    def __init__(self, *, failures: set[str], none_apply: set[str]) -> None:
        self._failures = failures
        self._none_apply = none_apply

    def judge(self, trace: dict[str, Any]) -> _Diagnosis:
        trace_id = trace["problem_id"]
        if trace_id in self._failures:
            raise RuntimeError(f"provider failed for {trace_id}")
        return _Diagnosis(trace_id, none_apply=trace_id in self._none_apply)


class _Api:
    GenerationTrace = _GenerationTrace

    def __init__(
        self,
        *,
        judge_failures: set[str] | None = None,
        none_apply: set[str] | None = None,
        setup_error: Exception | None = None,
        end_error: Exception | None = None,
        generation_action: str = "started",
    ) -> None:
        self.judge_failures = judge_failures or set()
        self.none_apply = none_apply or set()
        self.setup_error = setup_error
        self.end_error = end_error
        self.generation_action = generation_action
        self.starts: list[dict[str, Any]] = []
        self.recorded: list[_GenerationTrace] = []
        self.end_calls = 0

    def start_session(self, **kwargs: Any) -> Any:
        self.starts.append(kwargs)
        number = len(self.starts)
        taxonomy_id = "mast-v1" if number == 1 else f"taxonomy-v{number}"
        return SimpleNamespace(
            delivery=SimpleNamespace(
                taxonomy_id=taxonomy_id,
                taxonomy={
                    "schema_version": 1,
                    "status": "accepted",
                    "codes": [
                        {
                            "id": "MAST-1",
                            "name": "Wrong conclusion",
                            "description": "The conclusion contradicts observed evidence.",
                            "category": "A",
                        }
                    ],
                },
                runtime_protocol="Observe -> Correlate -> Map -> Decide",
            )
        )

    def create_judge(self, taxonomy: dict[str, Any], **kwargs: Any) -> _Judge:
        assert taxonomy["codes"][0]["id"] == "MAST-1"
        assert kwargs == {
            "provider": "openai",
            "model": "test-model",
            "mode": "default",
            "max_trace_chars": 6000,
            "max_output_tokens": 8192,
        }
        if self.setup_error is not None:
            raise self.setup_error
        return _Judge(failures=self.judge_failures, none_apply=self.none_apply)

    def record_trace(self, session: Any, trace: _GenerationTrace) -> int:
        assert session.delivery.taxonomy_id
        self.recorded.append(trace)
        return len(self.recorded)

    def end_session(self, session: Any) -> Any:
        assert session.delivery.taxonomy_id
        self.end_calls += 1
        if self.end_error is not None:
            raise self.end_error
        return SimpleNamespace(
            persisted_traces=len(self.recorded),
            integrated_traces=0,
            generation=SimpleNamespace(
                action=self.generation_action,
                reason="generation started in background",
                taxonomy_id=None,
            ),
            refinement=SimpleNamespace(
                action="none",
                reason="taxonomy refinement not applicable",
                taxonomy_id=None,
            ),
        )


def _enabled() -> AdaMastBackendConfig:
    return AdaMastBackendConfig(
        enabled=True,
        provider="openai",
        model="test-model",
    )


def test_callers_cannot_mutate_the_taxonomy_pinned_to_the_iteration(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    with AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).iteration("one") as iteration:
        document = iteration.taxonomy
        document["codes"][0]["id"] = "changed"
        assert iteration.taxonomy["codes"][0]["id"] == "MAST-1"
        iteration.diagnose([_trace("one")])
    assert iteration.result.status == "complete"


def test_long_task_omitted_from_trajectory_is_not_silently_truncated(tmp_path, monkeypatch):
    from dataclasses import replace

    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    trace = replace(_trace("one"), task="public condition " * 40)
    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration("one", [trace])
    assert result.status == "partial"
    assert "public task would be truncated" in result.backend_metadata["errors"]["trace:one"]


def test_backend_is_disabled_and_dependency_free_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        adapter_module,
        "_load_adamast_api",
        lambda: pytest.fail("disabled backend must not import AdaMAST"),
    )

    result = AdaMastDiagnosisBackend(tmp_path / "state", AdaMastBackendConfig()).run_iteration(
        "iteration-1", [_trace("one")]
    )

    assert result.status == "unavailable"
    assert result.reason == "AdaMAST diagnosis is disabled"
    assert result.failed_trace_ids == ("one",)
    assert not (tmp_path / "state").exists()


def test_backend_module_import_does_not_load_optional_adamast() -> None:
    script = """
import sys
import alphahebe.integrations.adamast.backend
assert 'adamast' not in sys.modules
print('OK')
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"


def test_enabled_backend_requires_explicit_provider_and_model() -> None:
    with pytest.raises(ValueError, match="provider/model require enabled=True"):
        AdaMastBackendConfig(provider="openai")
    with pytest.raises(ValueError, match="non-empty provider"):
        AdaMastBackendConfig(enabled=True, model="test-model")
    with pytest.raises(ValueError, match="non-empty model"):
        AdaMastBackendConfig(enabled=True, provider="openai")
    with pytest.raises(ValueError, match="unsupported AdaMAST provider"):
        AdaMastBackendConfig(enabled=True, provider="unknown", model="test-model")


def test_complete_iteration_pins_taxonomy_and_persists_upstream_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api(none_apply={"success"})
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    state = tmp_path / "state"
    backend = AdaMastDiagnosisBackend(state, _enabled())

    result = backend.run_iteration(
        "iteration-1",
        [_trace("failure"), _trace("success")],
    )

    assert result.status == "complete"
    assert result.taxonomy is not None
    assert result.taxonomy.taxonomy_id == "mast-v1"
    assert result.taxonomy.iteration_id == "iteration-1"
    assert result.taxonomy.artifact_ref == "iterations/iteration-1/taxonomy-used.json"
    assert [diagnosis.trace_id for diagnosis in result.diagnoses] == [
        "failure",
        "success",
    ]
    assert result.diagnoses[0].failure_modes[0]["code"] == "MAST-1"
    assert result.diagnoses[1].none_apply is True
    assert [trace.problem_id for trace in api.recorded] == ["failure", "success"]
    assert api.end_calls == 1
    assert api.starts[0]["dashboard"] is False
    assert api.starts[0]["adamast_model"] == "test-model"
    assert api.starts[0]["trace_output"] == state / "program"
    assert result.backend_metadata["lifecycle"]["generation"]["action"] == "started"

    run_path = state / result.artifacts["run"]
    taxonomy_path = state / result.artifacts["taxonomy"]
    protocol_path = state / result.artifacts["runtime_protocol"]
    assert json.loads(run_path.read_text(encoding="utf-8"))["status"] == "complete"
    assert json.loads(taxonomy_path.read_text(encoding="utf-8"))["codes"][0]["id"] == "MAST-1"
    assert sha256(taxonomy_path.read_bytes()).hexdigest() == result.taxonomy.content_sha256
    assert protocol_path.read_text(encoding="utf-8").startswith("Observe -> Correlate")
    assert json.loads((state / result.artifacts["rejected_judgments"]).read_text()) == {
        "schema_version": 1,
        "taxonomy_sha256": result.taxonomy.content_sha256,
        "rejections": [],
    }


def test_each_iteration_pins_the_taxonomy_delivered_at_its_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    backend = AdaMastDiagnosisBackend(tmp_path / "state", _enabled())

    first = backend.run_iteration("iteration-1", [_trace("one")])
    second = backend.run_iteration("iteration-2", [_trace("two")])

    assert first.taxonomy is not None and first.taxonomy.taxonomy_id == "mast-v1"
    assert second.taxonomy is not None and second.taxonomy.taxonomy_id == "taxonomy-v2"
    assert first.taxonomy.iteration_id == "iteration-1"
    assert second.taxonomy.iteration_id == "iteration-2"


def test_one_judge_failure_is_partial_but_all_traces_reach_adamast_learning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api(judge_failures={"bad"})
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)

    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration(
        "iteration-1", [_trace("good"), _trace("bad")]
    )

    assert result.status == "partial"
    assert [diagnosis.trace_id for diagnosis in result.diagnoses] == ["good"]
    assert result.failed_trace_ids == ("bad",)
    assert "trace:bad" in result.backend_metadata["errors"]
    assert [trace.problem_id for trace in api.recorded] == ["good", "bad"]
    assert api.end_calls == 1


@pytest.mark.parametrize("large_payload", [False, True])
def test_rejected_payload_is_bounded_redacted_and_never_reused(
    tmp_path, monkeypatch, large_payload
):
    """Constructed rejection; subsequent provider failure must not reuse it."""
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    original = _Diagnosis.to_dict

    def response(trace):
        trace_id = trace["problem_id"]
        if trace_id == "network-error":
            raise RuntimeError("provider unavailable at /private/var/folders/test/cache")
        value = original(_Diagnosis(trace_id))
        if trace_id == "bad-quote":
            value["failure_modes"][0]["evidence"] = "The model paraphrased the result."
            value["judge_metadata"]["debug"] = (
                "Bearer dummy-private-bearer /home/private/config /Users/test/private/config "
                "/private/tmp/diagnosis-fixture sk-dummyfixturecredential"
            )
            if large_payload:
                value["judge_metadata"]["padding"] = "x" * 20000
        return SimpleNamespace(to_dict=lambda: value)

    monkeypatch.setattr(_Judge, "judge", lambda self, trace: response(trace))
    state = tmp_path / "state"
    traces = [_trace(name) for name in ("good", "bad-quote", "network-error")]
    result = AdaMastDiagnosisBackend(state, _enabled()).run_iteration("one", traces)
    assert result.status == "partial"
    assert [item.trace_id for item in result.diagnoses] == ["good"]
    assert result.failed_trace_ids == ("bad-quote", "network-error")
    document = json.loads((state / result.artifacts["rejected_judgments"]).read_text())
    assert document["taxonomy_sha256"] == result.taxonomy.content_sha256
    assert len(document["rejections"]) == 1
    rejected = document["rejections"][0]
    assert rejected["trace_id"] == "bad-quote"
    assert rejected["trace_sha256"] == adapter_module._trace_set_sha256((traces[1],))
    assert "does not occur" in rejected["reason"]
    assert "The model paraphrased the result." in rejected["payload_text"]
    assert len(rejected["payload_text"]) <= adapter_module._REJECTED_PAYLOAD_CHARS
    assert rejected["payload_truncated"] is large_payload
    assert "dummy-private-bearer" not in rejected["payload_text"]
    assert "/home/private/config" not in rejected["payload_text"]
    assert "/Users/test/private/config" not in rejected["payload_text"]
    assert "/private/tmp/diagnosis-fixture" not in rejected["payload_text"]
    assert (
        "/private/var/folders/test/cache"
        not in result.backend_metadata["errors"]["trace:network-error"]
    )
    assert "sk-dummyfixturecredential" not in rejected["payload_text"]
    assert api.end_calls == 1


def test_judge_setup_failure_ends_empty_session_and_reports_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api(
        setup_error=RuntimeError(
            "OPENAI_API_KEY missing api_key=private-value at /home/private/config"
        )
    )
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)

    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration(
        "iteration-1", [_trace("one")]
    )

    assert result.status == "unavailable"
    assert result.failed_trace_ids == ("one",)
    assert api.recorded == []
    assert api.end_calls == 1
    assert (tmp_path / "state/iterations/iteration-1/diagnosis-run.json").exists()
    assert "private-value" not in result.reason
    assert "/home/private" not in result.reason


def test_missing_optional_dependency_reports_unavailable_without_writing_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> None:
        raise RuntimeError("install the optional dependency")

    monkeypatch.setattr(adapter_module, "_load_adamast_api", unavailable)

    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration(
        "iteration-1", [_trace("one")]
    )

    assert result.status == "unavailable"
    assert "optional dependency" in result.reason
    assert not (tmp_path / "state").exists()


def test_mismatched_adamast_version_is_refused_before_import_or_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adapter_module, "version", lambda _package: "0.3.0")
    monkeypatch.setattr(
        adapter_module,
        "import_module",
        lambda _name: pytest.fail("a mismatched AdaMAST must not be imported"),
    )

    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration(
        "iteration-1", [_trace("one")]
    )

    assert result.status == "unavailable"
    assert "0.2.2.2 is required, but 0.3.0 is installed" in result.reason
    assert not (tmp_path / "state").exists()


def test_session_finalization_failure_cannot_look_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api(end_error=RuntimeError("worker failed"))
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)

    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration(
        "iteration-1", [_trace("one")]
    )

    assert result.status == "partial"
    assert result.failed_trace_ids == ()
    assert "session finalization failed" in result.reason
    assert "stage:end_session" in result.backend_metadata["errors"]


def test_failed_upstream_taxonomy_transition_cannot_look_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api(generation_action="failed")
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)

    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration(
        "iteration-1", [_trace("one")]
    )

    assert result.status == "partial"
    assert result.failed_trace_ids == ()
    assert "AdaMAST lifecycle failed" in result.reason


def test_existing_iteration_is_not_overwritten_or_reexecuted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    backend = AdaMastDiagnosisBackend(tmp_path / "state", _enabled())
    backend.run_iteration("iteration-1", [_trace("one")])

    repeated = backend.run_iteration("iteration-1", [_trace("one")])

    assert repeated.status == "unavailable"
    assert "already exists" in repeated.reason
    assert len(api.starts) == 1


def test_invalid_input_fails_before_optional_backend_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        adapter_module,
        "_load_adamast_api",
        lambda: pytest.fail("invalid input must fail before dependency loading"),
    )
    backend = AdaMastDiagnosisBackend(tmp_path / "state", _enabled())

    with pytest.raises(ValueError, match="iteration_id"):
        backend.run_iteration("../escape", [_trace("one")])
    with pytest.raises(ValueError, match="unique problem IDs"):
        backend.run_iteration("iteration-1", [_trace("one"), _trace("one")])


def test_optional_extra_pins_the_api_version_used_by_the_adapter() -> None:
    import sys

    if sys.version_info < (3, 11):
        pytest.skip("tomllib requires Python 3.11")
    import tomllib

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))

    assert project["project"]["optional-dependencies"]["adamast"] == ["adamast==0.2.2.2"]


def test_incumbent_and_candidate_share_one_session_and_taxonomy(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    backend = AdaMastDiagnosisBackend(tmp_path / "state", _enabled())
    with backend.iteration("comparison-1") as iteration:
        iteration.diagnose([_trace("incumbent")])
        pinned = iteration.snapshot
        assert api.end_calls == 0
        iteration.diagnose([_trace("candidate")])
        assert iteration.snapshot is pinned
    assert iteration.result.status == "complete"
    assert len(api.starts) == api.end_calls == 1
    assert len(iteration.result.diagnoses) == 2


def test_imported_taxonomy_is_frozen_with_full_codebook(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    document = api.start_session().delivery.taxonomy
    document.update(taxonomy_id="experiment-accepted", codebook={"learned_rules": ["rule"]})
    path = tmp_path / "taxonomy.json"
    path.write_text(json.dumps(document))
    config = replace(_enabled(), freeze=True, taxonomy_path=path)
    backend = AdaMastDiagnosisBackend(tmp_path / "state", config)
    path.write_text("changed after capture")
    result = backend.run_iteration("one", [_trace("one")])
    assert result.status == "complete"
    assert result.taxonomy.taxonomy_id == "experiment-accepted"
    snapshot = json.loads((tmp_path / "state" / result.artifacts["taxonomy"]).read_text())
    assert snapshot == document


def test_inherit_is_passed_to_upstream_selection(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    config = replace(_enabled(), inherit="taxonomy-existing")
    AdaMastDiagnosisBackend(tmp_path / "state", config).run_iteration("one", [_trace("one")])
    assert api.starts[0]["inherit"] == "taxonomy-existing"


def test_exception_in_mutation_finalizes_session_and_preserves_partial_report(
    tmp_path, monkeypatch
):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    backend = AdaMastDiagnosisBackend(tmp_path / "state", _enabled())
    with pytest.raises(RuntimeError, match="mutation failed"):
        with backend.iteration("one") as iteration:
            iteration.diagnose([_trace("one")])
            raise RuntimeError("mutation failed")
    assert api.end_calls == 1
    assert iteration.result.status == "partial"
    assert not (tmp_path / "state/iterations/.active.lock").exists()


def test_truncated_input_is_partial_without_a_judge_call(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    trace = replace(_trace("one"), raw_trajectory="x" * 7000)
    result = AdaMastDiagnosisBackend(tmp_path / "state", _enabled()).run_iteration("one", [trace])
    assert result.status == "partial"
    assert "max_trace_chars" in result.backend_metadata["errors"]["trace:one"]
    assert len(api.recorded) == 1


def test_reservation_io_failure_is_an_optional_backend_fallback(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    state = tmp_path / "state"
    state.write_text("not a directory")
    result = AdaMastDiagnosisBackend(state, _enabled()).run_iteration("one", [_trace("one")])
    assert result.status == "unavailable"
    assert "reservation failed" in result.reason
    assert api.starts == []


@pytest.mark.parametrize("caller_fails", [False, True])
def test_publication_failure_preserves_caller_result_and_releases_reservation(
    tmp_path, monkeypatch, caller_fails
):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)

    def fail_publish(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(adapter_module, "_publish_iteration", fail_publish)
    backend = AdaMastDiagnosisBackend(tmp_path / "state", _enabled())
    if caller_fails:
        with pytest.raises(RuntimeError, match="original mutation failure"):
            with backend.iteration("one") as iteration:
                iteration.diagnose([_trace("one")])
                raise RuntimeError("original mutation failure")
    else:
        with backend.iteration("one") as iteration:
            iteration.diagnose([_trace("one")])
    assert iteration.result.status == "partial"
    assert "persistence failed" in iteration.result.reason
    assert not iteration.result.artifacts
    assert api.end_calls == 1
    assert not (tmp_path / "state/iterations/.active.lock").exists()


def test_released_api_keeps_codebook_evidence_and_two_batch_summary(tmp_path, monkeypatch):
    """Real released lifecycle/judge/parser; only the text provider is a stub."""
    native = pytest.importorskip("adamast.judges.contract")
    from alphahebe.optimization.evidence.summary import summarize_diagnosis

    document = {
        "schema_version": 1,
        "taxonomy_id": "constructed-contract-test",
        "status": "accepted",
        "codes": [
            {
                "id": "C.1",
                "name": "Contradiction",
                "category": "C",
                "description": "The recorded conclusion contradicts an observed condition.",
            }
        ],
        "codebook": {"rules": ["A taxonomy example is not runtime evidence."]},
    }
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(json.dumps(document))
    prompts = []

    class Provider:
        model = "no-network-contract-test"

        def complete(self, prompt, **kwargs):
            prompts.append(prompt)
            return json.dumps(
                {
                    "failure_modes": [
                        {
                            "code": "C.1",
                            "evidence": "[ASSISTANT] result",
                            "confidence": "high",
                            "severity": "moderate",
                        }
                    ],
                    "none_apply": False,
                }
            )

    monkeypatch.setenv("OPENAI_API_KEY", "dummy-no-network")
    monkeypatch.setattr(native, "create_provider", lambda *args, **kwargs: Provider())
    config = AdaMastBackendConfig(
        enabled=True,
        provider="openai",
        model=Provider.model,
        freeze=True,
        taxonomy_path=taxonomy_path,
    )
    backend = AdaMastDiagnosisBackend(tmp_path / "state", config)
    with backend.iteration("one") as iteration:
        first = (_trace("first-a"), _trace("first-b"))
        iteration.diagnose(first)
        summary = summarize_diagnosis(iteration.report(), first, iteration.taxonomy)
        assert summary.code_ids == ("C.1",)
        iteration.diagnose((_trace("second-a"), _trace("second-b")))
    assert iteration.result.status == "complete", iteration.result.reason
    assert len(iteration.result.diagnoses) == len(prompts) == 4
    assert all("A taxonomy example is not runtime evidence." in prompt for prompt in prompts)
    assert all("permission to paraphrase does NOT apply" in prompt for prompt in prompts)
    assert all("ONE contiguous, verbatim substring" in prompt for prompt in prompts)
    assert iteration.result.backend_metadata["usage"]["judge_calls"] == 4
    assert iteration.result.backend_metadata["usage"]["prompt_tokens"] is None


@pytest.mark.parametrize("value", ["false", "true", None, 0, 1])
def test_provider_rejects_coercible_none_apply_before_upstream_can_hide_it(value):
    provider = SimpleNamespace(
        model="stub",
        complete=lambda *args, **kwargs: json.dumps(
            {
                "failure_modes": [],
                "none_apply": value,
            }
        ),
    )
    wrapped = adapter_module._EvidenceProvider(provider, {})
    with pytest.raises(ValueError, match="JSON boolean"):
        wrapped.complete("trace", response_format="json")
    assert wrapped.calls == 1


@pytest.mark.parametrize(
    "provider,model,endpoint,allowed",
    [
        ("openai", "test-model", None, True),
        ("anthropic", "claude-test", None, True),
        ("bedrock", "us.anthropic.test", None, True),
        ("openai", "claude-test", "http://local.invalid/v1", True),
        ("anthropic", "claude-test", "http://local.invalid/v1", False),
        ("openai", "claude-test", None, False),
        ("google", "gemini-test", None, False),
    ],
)
def test_adaptive_sessions_cannot_silently_choose_another_provider(
    monkeypatch, provider, model, endpoint, allowed
):
    if endpoint is None:
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    options = dict(enabled=True, provider=provider, model=model)
    if allowed:
        assert AdaMastBackendConfig(**options).provider == provider
    else:
        with pytest.raises(ValueError, match="runtime learning would use"):
            AdaMastBackendConfig(**options)
    assert AdaMastBackendConfig(**options, freeze=True).provider == provider


def test_long_metadata_cannot_silently_truncate_the_judged_trajectory(tmp_path, monkeypatch):
    api = _Api()
    monkeypatch.setattr(adapter_module, "_load_adamast_api", lambda: api)
    trace = replace(_trace("one"), metadata={"mas_name": "x" * 6000})
    result = AdaMastDiagnosisBackend(tmp_path, _enabled()).run_iteration("one", [trace])
    assert result.status == "partial"
    assert not result.diagnoses
    assert result.failed_trace_ids == ("one",)
    assert "max_trace_chars" in result.backend_metadata["errors"]["trace:one"]

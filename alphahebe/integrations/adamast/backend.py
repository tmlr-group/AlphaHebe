"""Optional AdaMAST custom-harness adapter for one AlphaHebe iteration.

This module is application composition: it may depend on both AlphaHebe's
provider-neutral diagnosis records and AdaMAST's concrete session API.  The
dependency is loaded only after an explicitly enabled backend starts a run.

Module map:

- configuration and the lazy public-API binding;
- one visible start, judge, record, end lifecycle;
- strict projection of upstream deliveries and diagnoses;
- atomic, iteration-scoped result artifacts.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from alphahebe.integrations.adamast.redaction import redact_diagnostic_text
from alphahebe.integrations.adamast.validation import (
    load_accepted_taxonomy,
    taxonomy_codes,
    validate_judgment,
)
from alphahebe.optimization.evidence.diagnostics import (
    DiagnosisRun,
    DiagnosticTrace,
    TaxonomySnapshot,
    TraceDiagnosis,
)

ADAMAST_VERSION = "0.2.2.2"
_ITERATION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SUPPORTED_PROVIDERS = frozenset({"anthropic", "bedrock", "google", "openai"})
_REJECTED_PAYLOAD_CHARS = 16384


# ---- Configuration and lazy upstream binding ---------------------------------


@dataclass(frozen=True, slots=True)
class AdaMastBackendConfig:
    """Explicit opt-in and upstream lifecycle controls for AdaMAST."""

    enabled: bool = False
    provider: str | None = None
    model: str | None = None
    max_trace_chars: int = 6000
    max_output_tokens: int = 8192
    max_retries: int = 3
    generation_threshold: int = 5
    generation_stops: bool = False
    k_init: int = 10
    k: int = 20
    refinement_stops: bool = False
    advanced_refinement: bool = False
    freeze: bool = False
    taxonomy_path: Path | str | None = None
    inherit: str | None = None

    def __post_init__(self) -> None:
        if self.taxonomy_path is not None and self.inherit is not None:
            raise ValueError("taxonomy_path and inherit are mutually exclusive")
        if self.inherit is not None and (
            not isinstance(self.inherit, str) or not self.inherit.strip()
        ):
            raise ValueError("inherit must be a non-empty taxonomy ID")
        if self.taxonomy_path is not None:
            if not self.freeze:
                raise ValueError("imported taxonomy requires freeze=True for reproducible judging")
            load_accepted_taxonomy(self.taxonomy_path)
        for name in (
            "enabled",
            "generation_stops",
            "refinement_stops",
            "advanced_refinement",
            "freeze",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean")
        for name in (
            "max_trace_chars",
            "max_output_tokens",
            "max_retries",
            "generation_threshold",
            "k_init",
            "k",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        if not self.enabled:
            if self.provider is not None or self.model is not None:
                raise ValueError(
                    "provider/model require enabled=True; disabled diagnosis cannot accept them"
                )
            return
        for name in ("provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"enabled AdaMAST diagnosis requires a non-empty {name}")
            normalized = value.strip().lower() if name == "provider" else value.strip()
            object.__setattr__(self, name, normalized)
        if self.provider not in _SUPPORTED_PROVIDERS:
            choices = ", ".join(sorted(_SUPPORTED_PROVIDERS))
            raise ValueError(
                f"unsupported AdaMAST provider {self.provider!r}; choose one of: {choices}"
            )
        if not self.freeze:
            _validate_runtime_provider(self.provider, self.model)


def _validate_runtime_provider(provider: str, model: str) -> None:
    """Refuse routing conflicts in the pinned release's public session API.

    Unlike create_judge, start_session has no provider argument. The 0.2.2.2
    runtime learner selects transport from model name and OPENAI_BASE_URL.
    Validate that contract without changing upstream generation/refinement.
    """
    name = model.lower()
    bedrock = name.startswith(("bedrock/", "anthropic.")) or (
        name.startswith(("us.", "eu.", "apac.", "ap-", "global.")) and "anthropic" in name
    )
    native_provider = (
        "openai"
        if os.environ.get("OPENAI_BASE_URL")
        else "bedrock"
        if bedrock
        else "anthropic"
        if model.startswith("claude")
        else "openai"
    )
    if provider != native_provider:
        raise ValueError(
            f"AdaMAST runtime learning would use {native_provider}, not configured {provider}; "
            "use freeze=True for judge-only mode or align the model/endpoint/provider"
        )


@dataclass(frozen=True, slots=True)
class _AdaMastApi:
    GenerationTrace: Callable[..., Any]
    start_session: Callable[..., Any]
    create_judge: Callable[..., Any]
    record_trace: Callable[..., Any]
    end_session: Callable[..., Any]


# ---- One AlphaHebe-iteration lifecycle ----------------------------------------


class AdaMastDiagnosisBackend:
    """Run the released AdaMAST lifecycle without exposing its types to core."""

    def __init__(self, state_directory: Path | str, config: AdaMastBackendConfig) -> None:
        self._state_directory = Path(state_directory).expanduser().resolve()
        self._config = config
        # Capture the content at construction so edits during an iteration cannot
        # alter its comparison basis. The complete codebook stays in the snapshot.
        self._imported = (
            load_accepted_taxonomy(config.taxonomy_path)
            if config.taxonomy_path is not None
            else None
        )

    @property
    def imported_taxonomy_sha256(self) -> str | None:
        """Identity of the imported document captured at construction."""
        return sha256(_json_text(self._imported).encode()).hexdigest() if self._imported else None

    def run_iteration(
        self,
        iteration_id: str,
        traces: Sequence[DiagnosticTrace],
    ) -> DiagnosisRun:
        prepared = _validate_traces(traces)
        with self.iteration(iteration_id) as iteration:
            iteration.diagnose(prepared)
        return iteration.result

    @contextmanager
    def iteration(self, iteration_id: str):
        """Pin once, diagnose incumbent and candidate batches, then finalize.

        Exceptions in the caller's optimization are never suppressed. Session
        cleanup and an explicit partial result still happen in the finally path.
        """
        _validate_iteration_id(iteration_id)
        iteration = AdaMastIteration(self, iteration_id)
        try:
            iteration.start()
            yield iteration
        except BaseException:
            iteration.errors["stage:caller"] = "caller did not finish the optimization iteration"
            raise
        finally:
            iteration.finish()


class AdaMastIteration:
    """One reserved taxonomy snapshot shared by all batches in an iteration."""

    def __init__(self, backend: AdaMastDiagnosisBackend, iteration_id: str) -> None:
        self.backend = backend
        self.iteration_id = iteration_id
        self.api: _AdaMastApi | None = None
        self.session: Any = None
        self.judge: Any = None
        self._taxonomy: Mapping[str, Any] | None = None
        self.snapshot: TaxonomySnapshot | None = None
        self.runtime_protocol = ""
        self.traces: list[DiagnosticTrace] = []
        self.diagnoses: list[TraceDiagnosis] = []
        self.failed: list[str] = []
        self.errors: dict[str, str] = {}
        self.rejected_judgments: list[dict[str, Any]] = []
        self.transition: Mapping[str, Any] = {}
        self.unavailable_reason: str | None = None
        self._reservation: Path | None = None
        self._finished = False
        self._started_at = time.monotonic()
        self.result: DiagnosisRun
        self.directory = backend._state_directory / "iterations" / iteration_id

    @property
    def taxonomy(self) -> Mapping[str, Any] | None:
        """Return an isolated document; callers cannot mutate the pinned snapshot."""
        return json.loads(_json_text(self._taxonomy)) if self._taxonomy is not None else None

    def start(self) -> None:
        config = self.backend._config
        if not config.enabled:
            self.unavailable_reason = "AdaMAST diagnosis is disabled"
            return
        try:
            self.api = _load_adamast_api()
        except Exception as exc:  # noqa: BLE001 - optional dependency boundary
            self.unavailable_reason = _error_text("AdaMAST is unavailable", exc)
            return
        # A program has one active comparison at a time. Reserving at program
        # scope also protects different iteration IDs sharing upstream counters.
        reservation = self.directory.parent / ".active.lock"
        try:
            self.directory.parent.mkdir(parents=True, exist_ok=True)
            reservation.mkdir()
        except FileExistsError:
            self.unavailable_reason = "diagnosis iteration is already running or reserved"
            return
        except OSError as exc:
            self.unavailable_reason = _error_text("diagnosis reservation failed", exc)
            return
        self._reservation = reservation
        if self.directory.exists():
            self.unavailable_reason = f"diagnosis iteration {self.iteration_id!r} already exists"
            return
        try:
            selection = {"inherit": config.inherit} if config.inherit is not None else {}
            self.session = self.api.start_session(
                **selection,
                trace_output=self.backend._state_directory / "program",
                store_dir=self.backend._state_directory / "taxonomy-store",
                trace_root=self.backend._state_directory / "traces",
                session_id=self.iteration_id,
                max_retries=config.max_retries,
                generation_threshold=config.generation_threshold,
                generation_stops=config.generation_stops,
                adamast_model=config.model,
                k_init=config.k_init,
                k=config.k,
                refinement_stops=config.refinement_stops,
                advanced_refinement=config.advanced_refinement,
                freeze=config.freeze,
                dashboard=False,
            )
            self._taxonomy = self.backend._imported or _taxonomy_document(self.session)
            taxonomy_codes(self.taxonomy)
            self.runtime_protocol = _runtime_protocol(self.session)
            taxonomy_id = (
                str(self.taxonomy.get("taxonomy_id") or "imported")
                if self.backend._imported is not None
                else _taxonomy_id(self.session)
            )
            self.snapshot = _taxonomy_snapshot(
                self.iteration_id,
                taxonomy_id=taxonomy_id,
                taxonomy=self.taxonomy,
                artifact_ref=f"iterations/{self.iteration_id}/taxonomy-used.json",
            )
            self.judge = self.api.create_judge(
                self.taxonomy,
                provider=config.provider,
                model=config.model,
                mode="default",
                max_trace_chars=config.max_trace_chars,
                max_output_tokens=config.max_output_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - session/judge boundary
            self.unavailable_reason = _error_text("judge setup failed", exc)
            self.errors["stage:judge_setup"] = self.unavailable_reason

    def diagnose(self, traces: Sequence[DiagnosticTrace]) -> tuple[TraceDiagnosis, ...]:
        if self._finished:
            raise RuntimeError("diagnosis iteration is already finished")
        prepared = _validate_traces(traces)
        existing = {trace.problem_id for trace in self.traces}
        if existing.intersection(trace.problem_id for trace in prepared):
            raise ValueError("diagnostic traces must have unique problem IDs across batches")
        self.traces.extend(prepared)
        if self.judge is None:
            self.failed.extend(trace.problem_id for trace in prepared)
            return ()
        batch: list[TraceDiagnosis] = []
        for trace in prepared:
            payload = None
            try:
                assert self.api is not None and self.taxonomy is not None
                self.api.record_trace(
                    self.session, self.api.GenerationTrace(**trace.to_adamast_record())
                )
                # The upstream default silently samples the head/tail. Refuse
                # to declare a sampled observation a complete trace diagnosis.
                required_chars = (
                    len(trace.raw_trajectory)
                    + min(len(trace.task), 400)
                    + len(trace.problem_id)
                    # The pinned formatter also emits MAS/LLM metadata before
                    # assigning the remaining character budget to the trajectory.
                    + len(str(trace.metadata.get("mas_name") or ""))
                    + len(str(trace.metadata.get("llm_name") or ""))
                    + 150
                )
                if required_chars > self.backend._config.max_trace_chars:
                    raise ValueError("trace exceeds max_trace_chars; increase the explicit budget")
                if (
                    len(trace.task) > 400
                    and trace.task not in trace.raw_trajectory
                    and json.dumps(trace.task, ensure_ascii=False) not in trace.raw_trajectory
                ):
                    raise ValueError(
                        "long public task would be truncated; include it in raw_trajectory"
                    )
                payload = _judge_payload(self.judge, trace)
                diagnosis = validate_judgment(payload, trace, self.taxonomy)
                self.diagnoses.append(diagnosis)
                batch.append(diagnosis)
            except Exception as exc:  # noqa: BLE001 - preserve other traces
                self.failed.append(trace.problem_id)
                self.errors[f"trace:{trace.problem_id}"] = _error_text("judge failed", exc)
                if payload is not None:
                    # Debugging evidence only: rejected output never enters a
                    # TraceDiagnosis or the context consumed by mutation.
                    rendered = redact_diagnostic_text(_json_text(payload))
                    self.rejected_judgments.append(
                        {
                            "trace_id": trace.problem_id,
                            "trace_sha256": _trace_set_sha256((trace,)),
                            "reason": self.errors[f"trace:{trace.problem_id}"],
                            "payload_text": rendered[:_REJECTED_PAYLOAD_CHARS],
                            "payload_truncated": len(rendered) > _REJECTED_PAYLOAD_CHARS,
                        }
                    )
        return tuple(batch)

    def report(self) -> DiagnosisRun:
        config = self.backend._config
        lifecycle_failed = _lifecycle_failed(self.transition)
        status = (
            "unavailable"
            if self.unavailable_reason
            else "partial"
            if self.failed or self.errors or lifecycle_failed
            else "complete"
        )
        reason = self.unavailable_reason or (
            f"diagnosed and recorded all {len(self.traces)} traces"
            if status == "complete"
            else "diagnosis incomplete; inspect errors and lifecycle"
        )
        if "stage:end_session" in self.errors:
            reason = self.errors["stage:end_session"]
        elif lifecycle_failed:
            reason = "AdaMAST lifecycle failed; inspect the recorded transition"
        if "stage:publish" in self.errors:
            reason = self.errors["stage:publish"]
        metadata = dict(
            _backend_metadata(
                config,
                trace_count=len(self.traces),
                trace_set_sha256=_trace_set_sha256(self.traces),
                runtime_protocol=self.runtime_protocol,
                transition=self.transition,
                errors=self.errors,
            )
        )
        provider = getattr(self.judge, "provider", None)
        metadata["judge_prompt_contract_sha256"] = getattr(provider, "context_sha256", None)
        metadata["usage"] = {
            "wall_seconds": time.monotonic() - self._started_at,
            "judge_calls": getattr(provider, "calls", None),
            "judge_wall_seconds": getattr(provider, "wall_seconds", None),
            "prompt_tokens": None,
            "completion_tokens": None,
            "cost_usd": None,
            "note": "AdaMAST TextProvider returns text only; token/currency usage is unavailable. "
            "Iteration wall time includes caller work between diagnosis batches.",
        }
        return DiagnosisRun(
            iteration_id=self.iteration_id,
            status=status,
            reason=reason,
            taxonomy=self.snapshot,
            diagnoses=tuple(self.diagnoses),
            failed_trace_ids=tuple(self.failed),
            artifacts=(
                _artifact_refs(self.iteration_id)
                if self.snapshot and "stage:publish" not in self.errors
                else {}
            ),
            backend_metadata=metadata,
        )

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            if not self.traces:
                self.errors["stage:empty"] = "no traces were diagnosed"
            if self.session is not None and self.api is not None:
                try:
                    self.transition = _end_session(self.api, self.session)
                except Exception as exc:  # noqa: BLE001 - preserve diagnosis artifacts
                    self.errors["stage:end_session"] = _error_text(
                        "session finalization failed", exc
                    )
            self.result = self.report()
            if self.snapshot is not None and self.taxonomy is not None:
                try:
                    _publish_iteration(
                        self.directory,
                        self.result,
                        taxonomy=self.taxonomy,
                        runtime_protocol=self.runtime_protocol,
                        rejected_judgments=self.rejected_judgments,
                    )
                except OSError as exc:
                    # Optional diagnosis must not erase a completed optimization
                    # result or mask an exception from the caller's work.
                    self.errors["stage:publish"] = _error_text("diagnosis persistence failed", exc)
                    self.result = self.report()
        finally:
            if self._reservation is not None:
                try:
                    self._reservation.rmdir()
                except OSError as exc:
                    self.errors["stage:cleanup"] = _error_text(
                        "diagnosis reservation cleanup failed", exc
                    )
                    self.result = replace(self.report(), status="partial")


# ---- Upstream contract projection ---------------------------------------------


def _load_adamast_api() -> _AdaMastApi:
    try:
        installed = version("adamast")
    except PackageNotFoundError as exc:
        raise RuntimeError("install the 'adamast' extra to enable diagnosis") from exc
    if installed != ADAMAST_VERSION:
        raise RuntimeError(f"AdaMAST {ADAMAST_VERSION} is required, but {installed} is installed")

    module = import_module("adamast")

    def create_judge(taxonomy: Mapping[str, Any], **options: Any) -> Any:
        native = module.create_judge(taxonomy, **options)
        # AdaMAST 0.2.2.2's selection catalog omits the document-level
        # agreement codebook. Its public provider seam lets us deliver that
        # measured context without copying the judge or learning algorithm.
        provider = _EvidenceProvider(native.provider, taxonomy.get("codebook", {}))
        return module.SelectionTraceJudge(
            taxonomy,
            provider,
            max_trace_chars=options["max_trace_chars"],
        )

    return _AdaMastApi(
        GenerationTrace=module.GenerationTrace,
        start_session=module.start_session,
        create_judge=create_judge,
        record_trace=module.record_trace,
        end_session=module.end_session,
    )


class _EvidenceProvider:
    """Supply exact-quote requirements and the agreement codebook to the judge."""

    def __init__(self, provider: Any, codebook: object) -> None:
        self._provider = provider
        self.model = provider.model
        self.calls = 0
        self.wall_seconds = 0.0
        self._context = (
            "\nHarness evidence contract (stricter than the generic instructions above):\n"
            "The earlier permission to paraphrase does NOT apply in this harness. "
            "Each evidence value must be ONE contiguous, verbatim substring of the "
            "execution trace, from ONE event. Prefer a short excerpt (at most 400 "
            "characters). Include the exact exported event anchor plus newline when "
            "needed to make a repeated quote unique. Preserve whitespace, punctuation "
            "and JSON text exactly; JSON-escape the value only as needed for valid output. "
            "Do not add quote delimiters, ellipses, explanation, or combine separate "
            "spans. For example, if the trace contains '[branch=0 step=solve iteration=1 "
            "turn=0 event=model_response]\\nTotal is 17.', that exact span is a valid "
            "evidence value; 'the solver said 17' is not. This example and taxonomy "
            "examples are not observations from the current execution.\n"
            "Agreement codebook (taxonomy interpretation only):\n"
            + json.dumps(codebook, ensure_ascii=False, sort_keys=True)
        )
        self.context_sha256 = sha256(self._context.encode()).hexdigest()

    def complete(self, prompt: str, **kwargs: Any) -> str:
        started = time.monotonic()
        self.calls += 1
        try:
            response = self._provider.complete(prompt + self._context, **kwargs)
            # Upstream coerces none_apply with bool(...), so the string "false"
            # would otherwise become a clean negative with no warning.
            payload = json.loads(response)
            if not isinstance(payload, dict) or type(payload.get("none_apply")) is not bool:
                raise ValueError("selection judge requires a JSON boolean none_apply")
            return response
        finally:
            self.wall_seconds += time.monotonic() - started


def _validate_iteration_id(iteration_id: object) -> None:
    if not isinstance(iteration_id, str) or not _ITERATION_ID.fullmatch(iteration_id):
        raise ValueError(
            "iteration_id must start with an alphanumeric character and contain only "
            "letters, digits, '.', '_', or '-' (maximum 128 characters)"
        )


def _validate_traces(traces: Sequence[DiagnosticTrace]) -> tuple[DiagnosticTrace, ...]:
    if isinstance(traces, (str, bytes)) or not isinstance(traces, Sequence):
        raise TypeError("traces must be a sequence of DiagnosticTrace records")
    prepared = tuple(traces)
    if not prepared:
        raise ValueError("at least one diagnostic trace is required")
    for index, trace in enumerate(prepared):
        if not isinstance(trace, DiagnosticTrace):
            raise TypeError(f"traces[{index}] must be a DiagnosticTrace")
    trace_ids = [trace.problem_id for trace in prepared]
    if len(trace_ids) != len(set(trace_ids)):
        raise ValueError("diagnostic traces must have unique problem IDs")
    return prepared


def _taxonomy_document(session: Any) -> Mapping[str, Any]:
    taxonomy = getattr(getattr(session, "delivery", None), "taxonomy", None)
    if not isinstance(taxonomy, Mapping):
        raise TypeError("AdaMAST session delivery has no taxonomy mapping")
    # Round-trip once at the boundary: the snapshot must remain readable without
    # an AdaMAST object graph or custom encoder.
    document = json.loads(json.dumps(dict(taxonomy), allow_nan=False))
    if not isinstance(document, dict):  # pragma: no cover - JSON root is fixed above
        raise TypeError("AdaMAST taxonomy must be a JSON object")
    return document


def _taxonomy_id(session: Any) -> str:
    taxonomy_id = getattr(getattr(session, "delivery", None), "taxonomy_id", None)
    if not isinstance(taxonomy_id, str) or not taxonomy_id.strip():
        raise ValueError("AdaMAST session delivery has no taxonomy ID")
    return taxonomy_id


def _runtime_protocol(session: Any) -> str:
    protocol = getattr(getattr(session, "delivery", None), "runtime_protocol", None)
    if not isinstance(protocol, str) or not protocol.strip():
        raise ValueError("AdaMAST session delivery has no runtime protocol")
    return protocol


def _taxonomy_snapshot(
    iteration_id: str,
    *,
    taxonomy_id: str,
    taxonomy: Mapping[str, Any],
    artifact_ref: str,
) -> TaxonomySnapshot:
    payload = _json_text(taxonomy).encode("utf-8")
    return TaxonomySnapshot(
        taxonomy_id=taxonomy_id,
        iteration_id=iteration_id,
        content_sha256=sha256(payload).hexdigest(),
        artifact_ref=artifact_ref,
    )


def _judge_payload(
    judge: Any,
    trace: DiagnosticTrace,
) -> Mapping[str, Any]:
    native = judge.judge(trace.to_adamast_record())
    to_dict = getattr(native, "to_dict", None)
    if not callable(to_dict):
        raise TypeError("AdaMAST judge result has no to_dict() method")
    payload = to_dict()
    if not isinstance(payload, Mapping):
        raise TypeError("AdaMAST judge result must serialize to a mapping")
    return json.loads(_json_text(payload))


def _end_session(api: _AdaMastApi, session: Any) -> Mapping[str, Any]:
    ended = api.end_session(session)
    return {
        "persisted_traces": int(getattr(ended, "persisted_traces", 0)),
        "integrated_traces": int(getattr(ended, "integrated_traces", 0)),
        "generation": _transition(getattr(ended, "generation", None)),
        "refinement": _transition(getattr(ended, "refinement", None)),
    }


def _transition(value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    record: dict[str, Any] = {}
    for name in ("action", "reason", "taxonomy_id"):
        item = getattr(value, name, None)
        if item is not None:
            record[name] = str(item)
    return record


def _lifecycle_failed(transition: Mapping[str, Any]) -> bool:
    return any(
        isinstance(item, Mapping) and item.get("action") == "failed"
        for item in (
            transition.get("generation"),
            transition.get("refinement"),
        )
    )


# ---- Durable iteration artifacts ----------------------------------------------


def _backend_metadata(
    config: AdaMastBackendConfig,
    *,
    trace_count: int,
    trace_set_sha256: str,
    runtime_protocol: str,
    transition: Mapping[str, Any],
    errors: Mapping[str, str],
) -> Mapping[str, Any]:
    return {
        "backend": "adamast",
        "backend_version": ADAMAST_VERSION,
        "provider": config.provider,
        "model": config.model,
        "endpoint_sha256": (
            sha256(os.environ["OPENAI_BASE_URL"].encode()).hexdigest()
            if config.provider == "openai" and os.environ.get("OPENAI_BASE_URL")
            else None
        ),
        "trace_count": trace_count,
        "trace_set_sha256": trace_set_sha256,
        "runtime_protocol_sha256": (
            sha256(runtime_protocol.encode("utf-8")).hexdigest() if runtime_protocol else None
        ),
        "lifecycle": dict(transition),
        "errors": dict(errors),
        "options": {
            "max_trace_chars": config.max_trace_chars,
            "max_output_tokens": config.max_output_tokens,
            "max_retries": config.max_retries,
            "generation_threshold": config.generation_threshold,
            "generation_stops": config.generation_stops,
            "k_init": config.k_init,
            "k": config.k,
            "refinement_stops": config.refinement_stops,
            "advanced_refinement": config.advanced_refinement,
            "freeze": config.freeze,
            "taxonomy_mode": "file" if config.taxonomy_path is not None else "session",
            "inherit": config.inherit,
        },
    }


def _artifact_refs(iteration_id: str) -> Mapping[str, str]:
    root = f"iterations/{iteration_id}"
    return {
        "run": f"{root}/diagnosis-run.json",
        "taxonomy": f"{root}/taxonomy-used.json",
        "runtime_protocol": f"{root}/runtime-protocol.txt",
        "rejected_judgments": f"{root}/rejected-judgments.json",
    }


def _publish_iteration(
    target: Path,
    result: DiagnosisRun,
    *,
    taxonomy: Mapping[str, Any],
    runtime_protocol: str,
    rejected_judgments: Sequence[Mapping[str, Any]],
) -> DiagnosisRun:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        (staging / "taxonomy-used.json").write_text(_json_text(taxonomy), encoding="utf-8")
        (staging / "runtime-protocol.txt").write_text(
            runtime_protocol.rstrip() + "\n", encoding="utf-8"
        )
        (staging / "rejected-judgments.json").write_text(
            _json_text(
                {
                    "schema_version": 1,
                    "taxonomy_sha256": result.taxonomy.content_sha256,
                    "rejections": list(rejected_judgments),
                }
            ),
            encoding="utf-8",
        )
        (staging / "diagnosis-run.json").write_text(
            _json_text(result.to_record()), encoding="utf-8"
        )
        os.replace(staging, target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return result


def _json_text(value: Mapping[str, Any]) -> str:
    return (
        json.dumps(
            dict(value),
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


def _error_text(prefix: str, error: Exception) -> str:
    detail = redact_diagnostic_text(str(error)).strip()
    if not detail:
        detail = type(error).__name__
    return f"{prefix}: {type(error).__name__}: {detail}"


def _trace_set_sha256(traces: Sequence[DiagnosticTrace]) -> str:
    digest = sha256()
    for trace in traces:
        digest.update(_json_text(trace.to_adamast_record()).encode("utf-8"))
    return digest.hexdigest()


__all__ = [
    "ADAMAST_VERSION",
    "AdaMastBackendConfig",
    "AdaMastDiagnosisBackend",
]

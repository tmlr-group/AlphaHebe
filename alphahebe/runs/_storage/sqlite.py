"""SQLite implementation of AlphaHebe's durable run repository."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from alphahebe.artifacts import ArtifactPayload, ArtifactVersion
from alphahebe.artifacts.version import ARTIFACT_VERSION_SCHEMA
from alphahebe.runs._storage.blobs import BlobIntegrityError, ContentAddressedBlobStore
from alphahebe.runs._storage.inspection import copy_stable_database
from alphahebe.runs.jobs import (
    JOB_RECORD_SCHEMA,
    TERMINAL_JOB_STATES,
    JobRecord,
    JobReservation,
)
from alphahebe.runs.records import (
    PROMOTION_DECISION_SCHEMA,
    PROPOSAL_ATTEMPT_SCHEMA,
    RUN_REPOSITORY_SCHEMA,
    TRIAL_EXECUTION_SCHEMA,
    ExecutionReservation,
    MethodCheckpointRecord,
    PromotionDecision,
    ProposalAttempt,
    ReproductionReport,
    ReproductionStatus,
    RunRecord,
    TrialExecution,
)

_HISTORY_COLUMNS = {
    "runs": "run_id, manifest_json, schema_version, sequence",
    "lifecycle_events": "sequence, run_id, event_type, record_id, payload_json",
    "proposal_attempts": (
        "attempt_id, run_id, method_id, status, parent_ids_json, proposal_json, diagnostics_json, "
        "rejection_reason, method_candidate_id, method_checkpoint_ref, schema_version, sequence"
    ),
    "artifact_versions": (
        "version_id, run_id, attempt_id, parent_ids_json, artifact_ref, artifact_digest, "
        "artifact_kind, provider, media_type, payload_schema_version, codec, codec_version, "
        "metadata_json, mutation_json, schema_version, sequence"
    ),
    "trial_executions": (
        "execution_id, run_id, version_id, status, envelope_json, replay_of_id, evidence_ref, "
        "protected_evidence_ref, runtime_checkpoint_ref, trajectory_refs_json, cost_json, error, "
        "reproduction_json, schema_version, sequence"
    ),
    "promotion_decisions": (
        "decision_id, run_id, incumbent_execution_id, candidate_execution_id, "
        "selected_version_id, outcome, reason, protected_evidence_ref, schema_version, sequence"
    ),
}


class RepositoryError(RuntimeError):
    """Base error for an invalid or unavailable repository operation."""


class IntegrityError(RepositoryError):
    """Stored content or metadata failed an integrity check."""


class IdempotencyConflict(RepositoryError):
    """An idempotency key was reused for a different request."""


class UnknownRecordError(RepositoryError):
    """A requested canonical record does not exist."""


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            _json_value(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("repository metadata must be finite JSON data") from exc


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _digest(domain: str, value: object) -> str:
    encoded = f"{domain}\0{_canonical_json(value)}".encode()
    return hashlib.sha256(encoded).hexdigest()


def _stable_id(prefix: str, domain: str, value: object) -> str:
    return f"{prefix}-{_digest(domain, value)[:24]}"


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty")


def _expect_schema(actual: str, expected: str, record: str) -> None:
    if actual != expected:
        raise IntegrityError(f"unsupported {record} schema {actual!r}; expected {expected!r}")


def _idempotency_scope(record_type: str, run_id: str) -> str:
    """Keep caller-provided stable keys independent across optimization runs."""

    return f"{record_type}:{run_id}"


class RunRepository:
    """SQLite metadata and content-addressed blobs behind one canonical API."""

    def __init__(
        self,
        root: str | Path,
        *,
        protected_access_token: str | None = None,
    ) -> None:
        if protected_access_token is not None:
            _require_text(protected_access_token, "protected_access_token")
        self._configure_storage(root, read_only=False)
        self._initialize(protected_access_token)

    @classmethod
    @contextmanager
    def open_existing_protected(
        cls, root: str | Path, *, access_token: str
    ) -> Iterator[RunRepository]:
        """Inspect one authorized ledger snapshot without updating its files."""
        _require_text(access_token, "access_token")
        repository = cls.__new__(cls)
        repository._configure_storage(root, read_only=True)
        with ExitStack() as resources:
            workspace = Path(
                resources.enter_context(tempfile.TemporaryDirectory(prefix="alphahebe-history-"))
            )
            try:
                database = copy_stable_database(repository.database_path, workspace)
                connection = resources.enter_context(
                    closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True))
                )
                connection.row_factory = sqlite3.Row
                metadata = dict(
                    connection.execute(
                        "SELECT key, value FROM repository_metadata "
                        "WHERE key IN ('schema', 'protected_access_sha256')"
                    ).fetchall()
                )
                _expect_schema(metadata.get("schema", ""), RUN_REPOSITORY_SCHEMA, "repository")
                repository._bind_protected_access(
                    metadata.get("protected_access_sha256"),
                    hashlib.sha256(access_token.encode()).hexdigest(),
                )
                tables = {
                    row["name"]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                missing = _HISTORY_COLUMNS.keys() - tables
                if missing:
                    raise IntegrityError(
                        f"run repository is missing history tables: {', '.join(sorted(missing))}"
                    )
                for table, columns in _HISTORY_COLUMNS.items():
                    connection.execute(f"SELECT {columns} FROM {table} LIMIT 0")
            except PermissionError:
                raise
            except (OSError, sqlite3.Error) as exc:
                raise RepositoryError(
                    "protected evidence requires a stable, initialized run repository"
                ) from exc
            repository._read_connection = connection
            try:
                yield repository
            finally:
                repository._read_connection = None

    def _configure_storage(self, root: str | Path, *, read_only: bool) -> None:
        self.root = Path(root).resolve()
        self.database_path = self.root / "run.sqlite3"
        self.blob_root = self.root / "blobs" / "sha256"
        self._read_only = read_only
        self._read_connection: sqlite3.Connection | None = None
        self._protected_access_digest: bytes | None = None
        self._io_lock = threading.RLock()
        self._blobs = ContentAddressedBlobStore(self.blob_root, create=not read_only)

    def create_run(
        self,
        run_id: str,
        manifest: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> RunRecord:
        _require_text(run_id, "run_id")
        manifest_json = _canonical_json(dict(manifest))
        request = {"run_id": run_id, "manifest": json.loads(manifest_json)}
        key = idempotency_key or f"create-run:{run_id}"
        scope = _idempotency_scope("run", run_id)
        with self._transaction() as connection:
            existing = self._idempotent_record(connection, scope, key, request)
            if existing is not None:
                return self.get_run(existing, connection=connection)
            sequence = self._append_event(
                connection, run_id, "run.created", run_id, {"manifest": request["manifest"]}
            )
            try:
                connection.execute(
                    "INSERT INTO runs(run_id, manifest_json, schema_version, sequence) "
                    "VALUES (?, ?, ?, ?)",
                    (run_id, manifest_json, RUN_REPOSITORY_SCHEMA, sequence),
                )
            except sqlite3.IntegrityError as exc:
                raise IdempotencyConflict(f"run {run_id!r} already exists") from exc
            self._remember_idempotency(connection, scope, key, request, run_id)
        return RunRecord(run_id, json.loads(manifest_json), sequence=sequence)

    def get_run(
        self,
        run_id: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> RunRecord:
        with self._connection_or_existing(connection) as active:
            row = active.execute(
                "SELECT run_id, manifest_json, schema_version, sequence FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown run {run_id!r}")
        _expect_schema(row["schema_version"], RUN_REPOSITORY_SCHEMA, "run")
        return RunRecord(
            run_id=row["run_id"],
            manifest=json.loads(row["manifest_json"]),
            schema_version=row["schema_version"],
            sequence=row["sequence"],
        )

    def reserve_job(
        self,
        *,
        job_id: str,
        run_id: str,
        request_digest: str,
        plan_digest: str,
        inputs: Mapping[str, Any],
        implementation: Mapping[str, Any],
    ) -> JobReservation:
        """Commit an operation before dispatch; duplicates only reconcile.

        The first presentation's plan digest is retained. An equivalent request
        may have a different rationale/plan digest, but its full resolved inputs
        and implementation binding must still match. A reused display ID or
        request digest cannot alias different operational inputs.
        """
        candidate = JobRecord(
            job_id=job_id,
            run_id=run_id,
            request_digest=request_digest,
            plan_digest=plan_digest,
            inputs=json.loads(_canonical_json(inputs)),
            implementation=json.loads(_canonical_json(implementation)),
        )
        with self._transaction() as connection:
            self.get_run(run_id, connection=connection)
            rows = connection.execute(
                "SELECT job_id FROM jobs WHERE job_id = ? OR (run_id = ? AND request_digest = ?)",
                (job_id, run_id, request_digest),
            ).fetchall()
            if rows:
                if len(rows) != 1 or rows[0]["job_id"] != job_id:
                    raise IdempotencyConflict("job identity is already bound to another request")
                existing = self.get_job(job_id, connection=connection)
                for name in ("run_id", "request_digest", "inputs", "implementation"):
                    if getattr(existing, name) != getattr(candidate, name):
                        raise IdempotencyConflict(f"job {job_id!r} has conflicting {name}")
                return JobReservation(existing, created=False)
            sequence = self._append_event(
                connection, run_id, "job.reserved", job_id, asdict(candidate)
            )
            candidate = replace(candidate, sequence=sequence)
            connection.execute(
                "INSERT INTO jobs(job_id, run_id, request_digest, record_json) VALUES (?, ?, ?, ?)",
                (job_id, run_id, request_digest, _canonical_json(asdict(candidate))),
            )
        return JobReservation(candidate, created=True)

    def get_job(self, job_id: str, *, connection: sqlite3.Connection | None = None) -> JobRecord:
        """Read without acquiring a worker, dispatching, or inferring cleanup."""
        with self._connection_or_existing(connection) as active:
            row = active.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown job {job_id!r}")
        try:
            value = json.loads(row["record_json"])
            _expect_schema(value.get("schema_version"), JOB_RECORD_SCHEMA, "job")
            job = JobRecord(**value)
        except (TypeError, ValueError, AttributeError) as exc:
            raise IntegrityError(f"invalid stored job {job_id!r}") from exc
        if (job.job_id, job.run_id, job.request_digest) != (
            row["job_id"],
            row["run_id"],
            row["request_digest"],
        ):
            raise IntegrityError("stored job identity differs from its repository index")
        return job

    def list_jobs(self, run_id: str) -> tuple[JobRecord, ...]:
        with self._connection() as connection:
            self.get_run(run_id, connection=connection)
            rows = connection.execute(
                "SELECT job_id FROM jobs WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
            return tuple(self.get_job(row["job_id"], connection=connection) for row in rows)

    def record_job_dispatch(
        self, job_id: str, dispatch_id: str, *, implementation: Mapping[str, Any]
    ) -> JobRecord:
        """Persist owner identity before external effects, never authorize retry.

        Calling this method again reads the original dispatch. Only the caller
        that created the reservation may attempt its one initial dispatch.
        """
        _require_text(dispatch_id, "dispatch_id")
        with self._transaction() as connection:
            job = self.get_job(job_id, connection=connection)
            if job.implementation != json.loads(_canonical_json(implementation)):
                raise IntegrityError("job implementation identity changed; execution refused")
            if job.dispatch_id is not None:
                if job.dispatch_id != dispatch_id:
                    raise IdempotencyConflict("job already has a different dispatch owner")
                return job
            if job.state != "pending" or job.cancel_requested:
                raise RepositoryError("job is not eligible for its initial dispatch")
            return self._save_job(
                connection, replace(job, state="running", dispatch_id=dispatch_id), "job.dispatched"
            )

    def request_job_cancel(self, job_id: str) -> JobRecord:
        """Persist intent only; the execution owner must confirm cleanup."""
        with self._transaction() as connection:
            job = self.get_job(job_id, connection=connection)
            if job.state in TERMINAL_JOB_STATES or job.cancel_requested:
                return job
            return self._save_job(
                connection,
                replace(job, state="cancelling", cancel_requested=True),
                "job.cancel_requested",
            )

    def record_job_uncertain(
        self, job_id: str, *, dispatch_id: str | None, error: str
    ) -> JobRecord:
        """Preserve ambiguous ownership or incomplete cleanup without redispatch."""
        with self._transaction() as connection:
            job = self.get_job(job_id, connection=connection)
            self._require_job_owner(job, dispatch_id)
            if job.state in TERMINAL_JOB_STATES:
                return job
            candidate = replace(job, state="uncertain", error=error)
            if candidate == job:
                return job
            return self._save_job(connection, candidate, "job.uncertain")

    def finish_job(
        self,
        job_id: str,
        *,
        dispatch_id: str | None,
        state: str,
        receipt: Mapping[str, Any],
        cleanup_confirmed: bool,
        error: str | None = None,
    ) -> JobRecord:
        """Bind one immutable owned completion receipt; no fabricated usage.

        A definitive non-start may finish failed/cancelled with no dispatch.
        Unknown acknowledgement or unconfirmed cleanup must remain uncertain.
        Receipt content and referenced measurement validation are the adapter's
        responsibility; storage does not turn exit status into a promotion.
        """
        if state not in TERMINAL_JOB_STATES:
            raise ValueError("finish_job requires a terminal state")
        with self._transaction() as connection:
            job = self.get_job(job_id, connection=connection)
            self._require_job_owner(job, dispatch_id)
            candidate = replace(
                job,
                state=state,
                receipt=json.loads(_canonical_json(receipt)),
                cleanup_confirmed=cleanup_confirmed,
                error=error,
            )
            if job.state in TERMINAL_JOB_STATES:
                if candidate != job:
                    raise IdempotencyConflict("job already has a different terminal receipt")
                return job
            return self._save_job(connection, candidate, "job.finished")

    @staticmethod
    def _require_job_owner(job: JobRecord, dispatch_id: str | None) -> None:
        if job.dispatch_id != dispatch_id:
            raise IdempotencyConflict("job dispatch owner does not match")

    def _save_job(
        self, connection: sqlite3.Connection, job: JobRecord, event_type: str
    ) -> JobRecord:
        sequence = self._append_event(connection, job.run_id, event_type, job.job_id, asdict(job))
        job = replace(job, sequence=sequence)
        connection.execute(
            "UPDATE jobs SET record_json = ? WHERE job_id = ?",
            (_canonical_json(asdict(job)), job.job_id),
        )
        return job

    def record_attempt(
        self,
        *,
        run_id: str,
        method_id: str,
        status: str,
        parent_version_ids: Sequence[str] = (),
        proposal: Mapping[str, Any] | None = None,
        diagnostics: Mapping[str, Any] | None = None,
        rejection_reason: str | None = None,
        method_candidate_id: str | None = None,
        method_checkpoint_ref: str | None = None,
        idempotency_key: str,
    ) -> ProposalAttempt:
        _require_text(idempotency_key, "idempotency_key")
        values = {
            "run_id": run_id,
            "method_id": method_id,
            "status": status,
            "parent_version_ids": list(parent_version_ids),
            "proposal": dict(proposal or {}),
            "diagnostics": dict(diagnostics or {}),
            "rejection_reason": rejection_reason,
            "method_candidate_id": method_candidate_id,
            "method_checkpoint_ref": method_checkpoint_ref,
        }
        attempt_id = _stable_id("attempt", "proposal-attempt", {**values, "key": idempotency_key})
        candidate = ProposalAttempt(
            attempt_id=attempt_id,
            run_id=run_id,
            method_id=method_id,
            status=status,  # type: ignore[arg-type]
            parent_version_ids=tuple(parent_version_ids),
            proposal=values["proposal"],
            diagnostics=values["diagnostics"],
            rejection_reason=rejection_reason,
            method_candidate_id=method_candidate_id,
            method_checkpoint_ref=method_checkpoint_ref,
        )
        request = asdict(candidate)
        request.pop("sequence")
        scope = _idempotency_scope("proposal_attempt", run_id)
        with self._transaction() as connection:
            self.get_run(run_id, connection=connection)
            existing = self._idempotent_record(connection, scope, idempotency_key, request)
            if existing is not None:
                return self.get_attempt(existing, connection=connection)
            self._require_versions(connection, run_id, parent_version_ids)
            sequence = self._append_event(
                connection, run_id, "proposal.recorded", attempt_id, request
            )
            connection.execute(
                """
                INSERT INTO proposal_attempts(
                    attempt_id, run_id, method_id, status, parent_ids_json,
                    proposal_json, diagnostics_json, rejection_reason,
                    method_candidate_id, method_checkpoint_ref, schema_version, sequence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt_id,
                    run_id,
                    method_id,
                    status,
                    _canonical_json(list(parent_version_ids)),
                    _canonical_json(values["proposal"]),
                    _canonical_json(values["diagnostics"]),
                    rejection_reason,
                    method_candidate_id,
                    method_checkpoint_ref,
                    candidate.schema_version,
                    sequence,
                ),
            )
            self._remember_idempotency(connection, scope, idempotency_key, request, attempt_id)
        return self.get_attempt(attempt_id)

    def get_attempt(
        self,
        attempt_id: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> ProposalAttempt:
        with self._connection_or_existing(connection) as active:
            row = active.execute(
                "SELECT * FROM proposal_attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown proposal attempt {attempt_id!r}")
        _expect_schema(row["schema_version"], PROPOSAL_ATTEMPT_SCHEMA, "proposal attempt")
        return ProposalAttempt(
            attempt_id=row["attempt_id"],
            run_id=row["run_id"],
            method_id=row["method_id"],
            status=row["status"],
            parent_version_ids=tuple(json.loads(row["parent_ids_json"])),
            proposal=json.loads(row["proposal_json"]),
            diagnostics=json.loads(row["diagnostics_json"]),
            rejection_reason=row["rejection_reason"],
            method_candidate_id=row["method_candidate_id"],
            method_checkpoint_ref=row["method_checkpoint_ref"],
            schema_version=row["schema_version"],
            sequence=row["sequence"],
        )

    def commit_artifact(
        self,
        *,
        run_id: str,
        attempt_id: str,
        payload: ArtifactPayload,
        parent_version_ids: Sequence[str] = (),
        mutation: Mapping[str, Any] | None = None,
        idempotency_key: str,
    ) -> ArtifactVersion:
        """Publish payload bytes before atomically making their version visible."""

        self._require_writable()
        _require_text(idempotency_key, "idempotency_key")
        blob_digest = hashlib.sha256(payload.content).hexdigest()
        metadata_json = _canonical_json(dict(payload.metadata))
        mutation_json = _canonical_json(dict(mutation or {}))
        request = {
            "run_id": run_id,
            "attempt_id": attempt_id,
            "blob_digest": blob_digest,
            "parent_version_ids": list(parent_version_ids),
            "artifact_kind": payload.artifact_kind,
            "provider": payload.provider,
            "media_type": payload.media_type,
            "payload_schema_version": payload.schema_version,
            "codec": payload.codec,
            "codec_version": payload.codec_version,
            "metadata": json.loads(metadata_json),
            "mutation": json.loads(mutation_json),
        }
        version_id = _stable_id("version", "artifact-version", {**request, "key": idempotency_key})
        scope = _idempotency_scope("artifact_version", run_id)
        try:
            self._blobs.write(blob_digest, payload.content)
        except BlobIntegrityError as exc:
            raise IntegrityError(str(exc)) from exc
        with self._transaction() as connection:
            self.get_run(run_id, connection=connection)
            attempt = self.get_attempt(attempt_id, connection=connection)
            if attempt.run_id != run_id:
                raise RepositoryError("proposal attempt belongs to another run")
            if attempt.status == "rejected":
                raise RepositoryError("a rejected proposal attempt cannot produce a version")
            if tuple(parent_version_ids) != attempt.parent_version_ids:
                raise RepositoryError("artifact parents do not match proposal attempt parents")
            existing = self._idempotent_record(connection, scope, idempotency_key, request)
            if existing is not None:
                return self.get_version(existing, connection=connection)
            self._require_versions(connection, run_id, parent_version_ids)
            sequence = self._append_event(
                connection, run_id, "artifact.committed", version_id, request
            )
            connection.execute(
                """
                INSERT INTO artifact_versions(
                    version_id, run_id, attempt_id, parent_ids_json, artifact_ref,
                    artifact_digest, artifact_kind, provider, media_type,
                    payload_schema_version, codec, codec_version, metadata_json,
                    mutation_json, schema_version, sequence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    run_id,
                    attempt_id,
                    _canonical_json(list(parent_version_ids)),
                    f"alphahebe+cas://sha256/{blob_digest}",
                    blob_digest,
                    payload.artifact_kind,
                    payload.provider,
                    payload.media_type,
                    payload.schema_version,
                    payload.codec,
                    payload.codec_version,
                    metadata_json,
                    mutation_json,
                    ARTIFACT_VERSION_SCHEMA,
                    sequence,
                ),
            )
            self._remember_idempotency(connection, scope, idempotency_key, request, version_id)
        return self.get_version(version_id)

    def get_version(
        self,
        version_id: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> ArtifactVersion:
        with self._connection_or_existing(connection) as active:
            row = active.execute(
                "SELECT * FROM artifact_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown artifact version {version_id!r}")
        _expect_schema(row["schema_version"], ARTIFACT_VERSION_SCHEMA, "artifact version")
        parents = tuple(json.loads(row["parent_ids_json"]))
        return ArtifactVersion(
            version_id=row["version_id"],
            parent_version_id=parents[0] if parents else None,
            artifact_ref=row["artifact_ref"],
            artifact_digest=row["artifact_digest"],
            parent_version_ids=parents,
            run_id=row["run_id"],
            proposal_attempt_id=row["attempt_id"],
            artifact_kind=row["artifact_kind"],
            provider=row["provider"],
            media_type=row["media_type"],
            schema_version=row["schema_version"],
            codec=row["codec"],
            codec_version=row["codec_version"],
            mutation=json.loads(row["mutation_json"]),
        )

    def load_payload(self, version_id: str) -> ArtifactPayload:
        version = self.get_version(version_id)
        try:
            digest = self._blobs.digest_from_ref(version.artifact_ref)
            content = self._blobs.read(digest)
        except BlobIntegrityError as exc:
            raise IntegrityError(str(exc)) from exc
        if hashlib.sha256(content).hexdigest() != version.artifact_digest:
            raise IntegrityError(f"artifact payload for {version_id!r} failed digest validation")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT payload_schema_version, metadata_json FROM artifact_versions "
                "WHERE version_id = ?",
                (version_id,),
            ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown artifact version {version_id!r}")
        return ArtifactPayload(
            content=content,
            artifact_kind=version.artifact_kind or "unknown",
            provider=version.provider or "unknown",
            media_type=version.media_type or "application/octet-stream",
            schema_version=row["payload_schema_version"],
            codec=version.codec or "unknown",
            codec_version=version.codec_version or "unknown",
            metadata=json.loads(row["metadata_json"]),
        )

    def list_attempts(self, run_id: str) -> tuple[ProposalAttempt, ...]:
        with self._connection() as connection:
            ids = [
                row[0]
                for row in connection.execute(
                    "SELECT attempt_id FROM proposal_attempts WHERE run_id = ? ORDER BY sequence",
                    (run_id,),
                )
            ]
        return tuple(self.get_attempt(record_id) for record_id in ids)

    def list_versions(self, run_id: str) -> tuple[ArtifactVersion, ...]:
        with self._connection() as connection:
            ids = [
                row[0]
                for row in connection.execute(
                    "SELECT version_id FROM artifact_versions WHERE run_id = ? ORDER BY sequence",
                    (run_id,),
                )
            ]
        return tuple(self.get_version(record_id) for record_id in ids)

    def begin_execution(
        self,
        *,
        run_id: str,
        artifact_version_id: str,
        envelope: Mapping[str, Any],
        idempotency_key: str,
        replay_of_execution_id: str | None = None,
    ) -> TrialExecution:
        return self.reserve_execution(
            run_id=run_id,
            artifact_version_id=artifact_version_id,
            envelope=envelope,
            idempotency_key=idempotency_key,
            replay_of_execution_id=replay_of_execution_id,
        ).execution

    def reserve_execution(
        self,
        *,
        run_id: str,
        artifact_version_id: str,
        envelope: Mapping[str, Any],
        idempotency_key: str,
        replay_of_execution_id: str | None = None,
    ) -> ExecutionReservation:
        _require_text(idempotency_key, "idempotency_key")
        envelope_json = _canonical_json(dict(envelope))
        request = {
            "run_id": run_id,
            "artifact_version_id": artifact_version_id,
            "envelope": json.loads(envelope_json),
            "replay_of_execution_id": replay_of_execution_id,
        }
        execution_id = _stable_id(
            "execution", "trial-execution", {**request, "key": idempotency_key}
        )
        scope = _idempotency_scope("trial_execution", run_id)
        with self._transaction() as connection:
            self._require_versions(connection, run_id, (artifact_version_id,))
            if replay_of_execution_id is not None:
                original = self._get_execution(
                    replay_of_execution_id, include_protected=True, connection=connection
                )
                if original.artifact_version_id != artifact_version_id:
                    raise RepositoryError("replay must execute the same artifact version")
            existing = self._idempotent_record(connection, scope, idempotency_key, request)
            if existing is not None:
                return ExecutionReservation(
                    self._get_execution(existing, include_protected=False, connection=connection),
                    created=False,
                )
            sequence = self._append_event(
                connection, run_id, "execution.started", execution_id, request
            )
            connection.execute(
                """
                INSERT INTO trial_executions(
                    execution_id, run_id, version_id, status, envelope_json, replay_of_id,
                    trajectory_refs_json, cost_json, reproduction_json, schema_version, sequence
                ) VALUES (?, ?, ?, 'pending', ?, ?, '[]', '{}', ?, ?, ?)
                """,
                (
                    execution_id,
                    run_id,
                    artifact_version_id,
                    envelope_json,
                    replay_of_execution_id,
                    _canonical_json(asdict(ReproductionReport())),
                    TRIAL_EXECUTION_SCHEMA,
                    sequence,
                ),
            )
            self._remember_idempotency(connection, scope, idempotency_key, request, execution_id)
        return ExecutionReservation(self.get_execution(execution_id), created=True)

    def finish_execution(
        self,
        execution_id: str,
        *,
        status: str,
        evidence_ref: str | None = None,
        protected_evidence_ref: str | None = None,
        runtime_checkpoint_ref: str | None = None,
        trajectory_refs: Sequence[str] = (),
        cost: Mapping[str, Any] | None = None,
        error: str | None = None,
        reproduction: ReproductionReport | None = None,
    ) -> TrialExecution:
        if status == "pending":
            raise ValueError("finish_execution requires a terminal status")
        candidate = self._get_execution(execution_id, include_protected=True)
        values = {
            "status": status,
            "evidence_ref": evidence_ref,
            "protected_evidence_ref": protected_evidence_ref,
            "runtime_checkpoint_ref": runtime_checkpoint_ref,
            "trajectory_refs": list(trajectory_refs),
            "cost": dict(cost or {}),
            "error": error,
            "reproduction": asdict(reproduction or candidate.reproduction),
        }
        TrialExecution(
            execution_id=execution_id,
            run_id=candidate.run_id,
            artifact_version_id=candidate.artifact_version_id,
            status=status,  # type: ignore[arg-type]
            envelope=candidate.envelope,
            replay_of_execution_id=candidate.replay_of_execution_id,
            evidence_ref=evidence_ref,
            protected_evidence_ref=protected_evidence_ref,
            runtime_checkpoint_ref=runtime_checkpoint_ref,
            trajectory_refs=tuple(trajectory_refs),
            cost=values["cost"],
            error=error,
            reproduction=reproduction or candidate.reproduction,
        )
        with self._transaction() as connection:
            current = self._get_execution(
                execution_id, include_protected=True, connection=connection
            )
            if current.status != "pending":
                if self._execution_terminal_values(current) == values:
                    return current
                raise IdempotencyConflict("execution already has a different terminal result")
            self._append_event(
                connection, current.run_id, "execution.finished", execution_id, values
            )
            connection.execute(
                """
                UPDATE trial_executions SET
                    status = ?, evidence_ref = ?, protected_evidence_ref = ?,
                    runtime_checkpoint_ref = ?, trajectory_refs_json = ?, cost_json = ?, error = ?,
                    reproduction_json = ?
                WHERE execution_id = ? AND status = 'pending'
                """,
                (
                    status,
                    evidence_ref,
                    protected_evidence_ref,
                    runtime_checkpoint_ref,
                    _canonical_json(list(trajectory_refs)),
                    _canonical_json(values["cost"]),
                    error,
                    _canonical_json(values["reproduction"]),
                    execution_id,
                ),
            )
        return self.get_execution(execution_id)

    def store_execution_evidence(self, execution_id: str, evidence: Mapping[str, object]) -> str:
        """Persist complete evidence before its execution is finalized.

        Protected evidence is never placed in the public artifact blob store.
        Read access remains disabled unless the repository was created with a
        protected credential; writing does not silently enable protected reads.
        """
        with self._io_lock:
            self._require_writable()
            execution = self.get_execution(execution_id)
            if execution.status != "pending":
                raise IdempotencyConflict("evidence may only be stored for a pending execution")
            authority = execution.envelope.get("authority")
            if authority not in {"search", "promotion"}:
                raise ValueError("execution must declare search or promotion authority")
            content = _canonical_json(dict(evidence)).encode()
            digest = hashlib.sha256(content).hexdigest()
            if authority == "promotion":
                private = self.root / "protected"
                private.mkdir(exist_ok=True, mode=0o700)
                private.chmod(0o700)
                store = ContentAddressedBlobStore(private / "sha256")
                prefix = "protected-evidence"
            else:
                store = ContentAddressedBlobStore(self.root / "evidence" / "sha256")
                prefix = "evidence"
            store.write(digest, content)
            return f"{prefix}://sha256/{digest}"

    def load_execution_evidence(
        self, execution_id: str, *, access_token: str | None = None
    ) -> Mapping[str, object]:
        """Resolve a recorded evidence reference after reopening the repository."""
        execution = self.get_execution(execution_id)
        if execution.envelope.get("authority") == "promotion":
            self._authorize_protected_access(access_token)
            execution = self.get_protected_execution(execution_id, access_token=access_token)
            reference = execution.protected_evidence_ref
            store = ContentAddressedBlobStore(self.root / "protected" / "sha256", create=False)
            prefix = "protected-evidence://sha256/"
        else:
            reference = execution.evidence_ref
            store = ContentAddressedBlobStore(self.root / "evidence" / "sha256", create=False)
            prefix = "evidence://sha256/"
        if not reference or not reference.startswith(prefix):
            raise IntegrityError("execution has no supported persisted evidence")
        try:
            content = store.read(reference.removeprefix(prefix))
        except BlobIntegrityError as exc:
            raise IntegrityError(str(exc)) from exc
        return json.loads(content)

    def get_execution(
        self,
        execution_id: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> TrialExecution:
        return self._get_execution(execution_id, include_protected=False, connection=connection)

    def get_protected_execution(
        self,
        execution_id: str,
        *,
        access_token: str,
    ) -> TrialExecution:
        self._authorize_protected_access(access_token)
        return self._get_execution(execution_id, include_protected=True)

    def _get_execution(
        self,
        execution_id: str,
        *,
        include_protected: bool,
        connection: sqlite3.Connection | None = None,
    ) -> TrialExecution:
        with self._connection_or_existing(connection) as active:
            row = active.execute(
                "SELECT * FROM trial_executions WHERE execution_id = ?", (execution_id,)
            ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown trial execution {execution_id!r}")
        _expect_schema(row["schema_version"], TRIAL_EXECUTION_SCHEMA, "trial execution")
        return TrialExecution(
            execution_id=row["execution_id"],
            run_id=row["run_id"],
            artifact_version_id=row["version_id"],
            status=row["status"],
            envelope=json.loads(row["envelope_json"]),
            replay_of_execution_id=row["replay_of_id"],
            evidence_ref=row["evidence_ref"],
            protected_evidence_ref=(row["protected_evidence_ref"] if include_protected else None),
            runtime_checkpoint_ref=row["runtime_checkpoint_ref"],
            trajectory_refs=tuple(json.loads(row["trajectory_refs_json"])),
            cost=json.loads(row["cost_json"]),
            error=row["error"],
            reproduction=self._reproduction_from_json(row["reproduction_json"]),
            schema_version=row["schema_version"],
            sequence=row["sequence"],
        )

    def list_executions(self, run_id: str) -> tuple[TrialExecution, ...]:
        with self._connection() as connection:
            ids = [
                row[0]
                for row in connection.execute(
                    "SELECT execution_id FROM trial_executions WHERE run_id = ? ORDER BY sequence",
                    (run_id,),
                )
            ]
        return tuple(self.get_execution(record_id) for record_id in ids)

    def record_promotion(
        self,
        *,
        run_id: str,
        incumbent_execution_id: str,
        candidate_execution_id: str,
        selected_version_id: str,
        outcome: str,
        reason: str,
        idempotency_key: str,
        protected_evidence_ref: str | None = None,
    ) -> PromotionDecision:
        _require_text(idempotency_key, "idempotency_key")
        values = {
            "run_id": run_id,
            "incumbent_execution_id": incumbent_execution_id,
            "candidate_execution_id": candidate_execution_id,
            "selected_version_id": selected_version_id,
            "outcome": outcome,
            "reason": reason,
            "protected_evidence_ref": protected_evidence_ref,
        }
        decision_id = _stable_id(
            "decision", "promotion-decision", {**values, "key": idempotency_key}
        )
        candidate = PromotionDecision(
            decision_id=decision_id,
            run_id=run_id,
            incumbent_execution_id=incumbent_execution_id,
            candidate_execution_id=candidate_execution_id,
            selected_version_id=selected_version_id,
            outcome=outcome,  # type: ignore[arg-type]
            reason=reason,
            protected_evidence_ref=protected_evidence_ref,
        )
        request = asdict(candidate)
        request.pop("sequence")
        scope = _idempotency_scope("promotion_decision", run_id)
        with self._transaction() as connection:
            existing = self._idempotent_record(connection, scope, idempotency_key, request)
            if existing is not None:
                return self._get_promotion(existing, include_protected=False, connection=connection)
            incumbent = self._get_execution(
                incumbent_execution_id, include_protected=True, connection=connection
            )
            challenger = self._get_execution(
                candidate_execution_id, include_protected=True, connection=connection
            )
            if incumbent.run_id != run_id or challenger.run_id != run_id:
                raise RepositoryError("promotion executions must belong to the selected run")
            if incumbent.status != "complete":
                raise RepositoryError("promotion requires a complete incumbent execution")
            if challenger.status == "pending":
                raise RepositoryError("promotion candidate execution is still pending")
            if challenger.status != "complete" and outcome != "rejected":
                raise RepositoryError(
                    "an incomplete candidate execution requires a rejected decision"
                )
            self._require_versions(connection, run_id, (selected_version_id,))
            if selected_version_id not in {
                incumbent.artifact_version_id,
                challenger.artifact_version_id,
            }:
                raise RepositoryError("selected version was not part of the comparison")
            expected_selection = (
                challenger.artifact_version_id
                if outcome == "promoted"
                else incumbent.artifact_version_id
            )
            if selected_version_id != expected_selection:
                raise RepositoryError(
                    f"promotion outcome {outcome!r} contradicts the selected version"
                )
            sequence = self._append_event(
                connection, run_id, "promotion.recorded", decision_id, request
            )
            connection.execute(
                """
                INSERT INTO promotion_decisions(
                    decision_id, run_id, incumbent_execution_id, candidate_execution_id,
                    selected_version_id, outcome, reason, protected_evidence_ref,
                    schema_version, sequence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision_id,
                    run_id,
                    incumbent_execution_id,
                    candidate_execution_id,
                    selected_version_id,
                    outcome,
                    reason,
                    protected_evidence_ref,
                    candidate.schema_version,
                    sequence,
                ),
            )
            self._remember_idempotency(connection, scope, idempotency_key, request, decision_id)
        return self.get_promotion(decision_id)

    def get_promotion(
        self,
        decision_id: str,
        *,
        connection: sqlite3.Connection | None = None,
    ) -> PromotionDecision:
        return self._get_promotion(decision_id, include_protected=False, connection=connection)

    def get_protected_promotion(
        self,
        decision_id: str,
        *,
        access_token: str,
    ) -> PromotionDecision:
        self._authorize_protected_access(access_token)
        return self._get_promotion(decision_id, include_protected=True)

    def _get_promotion(
        self,
        decision_id: str,
        *,
        include_protected: bool,
        connection: sqlite3.Connection | None = None,
    ) -> PromotionDecision:
        with self._connection_or_existing(connection) as active:
            row = active.execute(
                "SELECT * FROM promotion_decisions WHERE decision_id = ?", (decision_id,)
            ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown promotion decision {decision_id!r}")
        _expect_schema(row["schema_version"], PROMOTION_DECISION_SCHEMA, "promotion decision")
        return PromotionDecision(
            decision_id=row["decision_id"],
            run_id=row["run_id"],
            incumbent_execution_id=row["incumbent_execution_id"],
            candidate_execution_id=row["candidate_execution_id"],
            selected_version_id=row["selected_version_id"],
            outcome=row["outcome"],
            reason=row["reason"],
            protected_evidence_ref=(row["protected_evidence_ref"] if include_protected else None),
            schema_version=row["schema_version"],
            sequence=row["sequence"],
        )

    def list_promotions(self, run_id: str) -> tuple[PromotionDecision, ...]:
        with self._connection() as connection:
            ids = [
                row[0]
                for row in connection.execute(
                    "SELECT decision_id FROM promotion_decisions "
                    "WHERE run_id = ? ORDER BY sequence",
                    (run_id,),
                )
            ]
        return tuple(self.get_promotion(record_id) for record_id in ids)

    def current_version(self, run_id: str) -> str | None:
        """Return the latest recorded artifact choice, not deployment status."""
        with self._connection() as connection:
            self.get_run(run_id, connection=connection)
            return self._current_version(connection, run_id)

    def _current_version(self, connection: sqlite3.Connection, run_id: str) -> str | None:
        rows = connection.execute(
            "SELECT event_type, payload_json FROM lifecycle_events "
            "WHERE run_id = ? AND event_type IN ('selection.recorded', 'promotion.recorded') "
            "ORDER BY sequence DESC",
            (run_id,),
        )
        for row in rows:
            value = json.loads(row["payload_json"])
            if row["event_type"] == "selection.recorded" and value["status"] != "complete":
                continue
            selected = value["selected_version_id"]
            self._require_versions(connection, run_id, (selected,))
            return selected
        baseline = connection.execute(
            "SELECT version_id FROM artifact_versions "
            "WHERE run_id = ? AND parent_ids_json = '[]' ORDER BY sequence LIMIT 1",
            (run_id,),
        ).fetchone()
        return baseline["version_id"] if baseline is not None else None

    def record_selection(
        self,
        *,
        run_id: str,
        selected_version_id: str,
        expected_previous_version_id: str | None,
        reason: str,
        idempotency_key: str,
        metadata: Mapping[str, Any] | None = None,
        status: str = "complete",
    ) -> dict[str, Any]:
        """Append an artifact choice; no evaluation or promotion is implied.

        A completed choice uses compare-and-swap against canonical current state.
        A failed restore can be recorded after a concurrent choice; it records
        the observed version without moving it. Repeated keys reuse the original
        record even if later choices have changed the current version.
        """
        for value, name in (
            (run_id, "run_id"),
            (selected_version_id, "selected_version_id"),
            (reason, "reason"),
            (idempotency_key, "idempotency_key"),
        ):
            _require_text(value, name)
        if expected_previous_version_id is not None:
            _require_text(expected_previous_version_id, "expected_previous_version_id")
        if status not in {"complete", "failed"}:
            raise ValueError("selection status must be complete or failed")
        request = {
            "schema_version": "alphahebe.artifact-selection.v1",
            "run_id": run_id,
            "previous_version_id": expected_previous_version_id,
            "selected_version_id": selected_version_id,
            "reason": reason,
            "status": status,
            "metadata": json.loads(_canonical_json(dict(metadata or {}))),
        }
        scope = _idempotency_scope("artifact_selection", run_id)
        record_id = _stable_id(
            "selection", "artifact-selection", {**request, "key": idempotency_key}
        )
        with self._transaction() as connection:
            self.get_run(run_id, connection=connection)
            existing = self._idempotent_record(connection, scope, idempotency_key, request)
            if existing is not None:
                return self._selection(connection, existing)
            self._require_versions(connection, run_id, (selected_version_id,))
            if status == "complete":
                self.load_payload(selected_version_id)
            if expected_previous_version_id is not None:
                self._require_versions(connection, run_id, (expected_previous_version_id,))
            actual = self._current_version(connection, run_id)
            if status == "complete" and actual != expected_previous_version_id:
                raise RepositoryError(
                    "selected artifact changed; refresh expected previous version"
                )
            record = {
                **request,
                "selection_id": record_id,
                "observed_previous_version_id": actual,
            }
            sequence = self._append_event(
                connection, run_id, "selection.recorded", record_id, record
            )
            self._remember_idempotency(connection, scope, idempotency_key, request, record_id)
        return {**record, "sequence": sequence}

    @staticmethod
    def _selection(connection: sqlite3.Connection, record_id: str) -> dict[str, Any]:
        row = connection.execute(
            "SELECT payload_json, sequence FROM lifecycle_events "
            "WHERE event_type = 'selection.recorded' AND record_id = ?",
            (record_id,),
        ).fetchone()
        if row is None:
            raise IntegrityError("selection idempotency record has no lifecycle event")
        value = json.loads(row["payload_json"])
        _expect_schema(
            value.get("schema_version"), "alphahebe.artifact-selection.v1", "artifact selection"
        )
        return {**value, "sequence": row["sequence"]}

    def list_selections(self, run_id: str) -> tuple[dict[str, Any], ...]:
        """Read append-only selection attempts, including failed restores."""
        with self._connection() as connection:
            self.get_run(run_id, connection=connection)
            ids = [
                row["record_id"]
                for row in connection.execute(
                    "SELECT record_id FROM lifecycle_events "
                    "WHERE run_id = ? AND event_type = 'selection.recorded' ORDER BY sequence",
                    (run_id,),
                )
            ]
            return tuple(self._selection(connection, value) for value in ids)

    def link_method_checkpoint(
        self,
        *,
        run_id: str,
        method_id: str,
        checkpoint_ref: str,
        checkpoint_digest: str,
        repository_high_water_mark: int,
    ) -> None:
        for name, value in (
            ("method_id", method_id),
            ("checkpoint_ref", checkpoint_ref),
            ("checkpoint_digest", checkpoint_digest),
        ):
            _require_text(value, name)
        if repository_high_water_mark < 0:
            raise ValueError("repository_high_water_mark must be non-negative")
        with self._transaction() as connection:
            self.get_run(run_id, connection=connection)
            high_water = self.high_water_mark(run_id, connection=connection)
            if repository_high_water_mark != high_water:
                raise IntegrityError(
                    "method checkpoint high-water mark does not match the repository"
                )
            connection.execute(
                """
                INSERT INTO method_checkpoints(
                    run_id, method_id, checkpoint_ref, checkpoint_digest, high_water_mark
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, method_id) DO UPDATE SET
                    checkpoint_ref=excluded.checkpoint_ref,
                    checkpoint_digest=excluded.checkpoint_digest,
                    high_water_mark=excluded.high_water_mark
                """,
                (
                    run_id,
                    method_id,
                    checkpoint_ref,
                    checkpoint_digest,
                    repository_high_water_mark,
                ),
            )

    def get_method_checkpoint(self, run_id: str, method_id: str) -> MethodCheckpointRecord:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM method_checkpoints WHERE run_id = ? AND method_id = ?",
                (run_id, method_id),
            ).fetchone()
            current = self.high_water_mark(run_id, connection=connection)
        if row is None:
            raise UnknownRecordError(f"run {run_id!r} has no checkpoint for method {method_id!r}")
        if row["high_water_mark"] != current:
            raise IntegrityError("method checkpoint does not match current repository history")
        return MethodCheckpointRecord(
            run_id=row["run_id"],
            method_id=row["method_id"],
            checkpoint_ref=row["checkpoint_ref"],
            checkpoint_digest=row["checkpoint_digest"],
            high_water_mark=row["high_water_mark"],
        )

    def high_water_mark(self, run_id: str, *, connection: sqlite3.Connection | None = None) -> int:
        with self._connection_or_existing(connection) as active:
            row = active.execute(
                "SELECT COALESCE(MAX(sequence), 0) FROM lifecycle_events WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return int(row[0])

    def _authorize_protected_access(self, access_token: str) -> None:
        if not isinstance(access_token, str):
            raise PermissionError("protected evidence access denied")
        supplied = hashlib.sha256(access_token.encode()).digest()
        if self._protected_access_digest is None or not hmac.compare_digest(
            supplied, self._protected_access_digest
        ):
            raise PermissionError("protected evidence access denied")

    def _bind_protected_access(self, stored_digest: str | None, supplied_digest: str) -> None:
        if (
            not isinstance(stored_digest, str)
            or not stored_digest.isascii()
            or not hmac.compare_digest(stored_digest, supplied_digest)
        ):
            raise PermissionError("protected evidence access denied")
        self._protected_access_digest = bytes.fromhex(supplied_digest)

    def _initialize(self, protected_access_token: str | None) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS repository_metadata(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lifecycle_events(
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs(
                    run_id TEXT PRIMARY KEY,
                    manifest_json TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    sequence INTEGER NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS proposal_attempts(
                    attempt_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    method_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    parent_ids_json TEXT NOT NULL,
                    proposal_json TEXT NOT NULL,
                    diagnostics_json TEXT NOT NULL,
                    rejection_reason TEXT,
                    method_candidate_id TEXT,
                    method_checkpoint_ref TEXT,
                    schema_version TEXT NOT NULL,
                    sequence INTEGER NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS artifact_versions(
                    version_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    attempt_id TEXT NOT NULL REFERENCES proposal_attempts(attempt_id),
                    parent_ids_json TEXT NOT NULL,
                    artifact_ref TEXT NOT NULL,
                    artifact_digest TEXT NOT NULL,
                    artifact_kind TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    payload_schema_version TEXT NOT NULL,
                    codec TEXT NOT NULL,
                    codec_version TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    mutation_json TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    sequence INTEGER NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS trial_executions(
                    execution_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    version_id TEXT NOT NULL REFERENCES artifact_versions(version_id),
                    status TEXT NOT NULL,
                    envelope_json TEXT NOT NULL,
                    replay_of_id TEXT REFERENCES trial_executions(execution_id),
                    evidence_ref TEXT,
                    protected_evidence_ref TEXT,
                    runtime_checkpoint_ref TEXT,
                    trajectory_refs_json TEXT NOT NULL,
                    cost_json TEXT NOT NULL,
                    error TEXT,
                    reproduction_json TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    sequence INTEGER NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS promotion_decisions(
                    decision_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    incumbent_execution_id TEXT NOT NULL REFERENCES trial_executions(execution_id),
                    candidate_execution_id TEXT NOT NULL REFERENCES trial_executions(execution_id),
                    selected_version_id TEXT NOT NULL REFERENCES artifact_versions(version_id),
                    outcome TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    protected_evidence_ref TEXT,
                    schema_version TEXT NOT NULL,
                    sequence INTEGER NOT NULL UNIQUE
                );
                CREATE TABLE IF NOT EXISTS idempotency_keys(
                    scope TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    request_digest TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    PRIMARY KEY(scope, idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS method_checkpoints(
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    method_id TEXT NOT NULL,
                    checkpoint_ref TEXT NOT NULL,
                    checkpoint_digest TEXT NOT NULL,
                    high_water_mark INTEGER NOT NULL,
                    PRIMARY KEY(run_id, method_id)
                );
                """
            )
            connection.execute(
                "INSERT OR IGNORE INTO repository_metadata(key, value) VALUES ('schema', ?)",
                (RUN_REPOSITORY_SCHEMA,),
            )
            row = connection.execute(
                "SELECT value FROM repository_metadata WHERE key = 'schema'"
            ).fetchone()
            if row is None:
                raise IntegrityError("repository schema metadata is missing")
            _expect_schema(row["value"], RUN_REPOSITORY_SCHEMA, "repository")
            supplied_digest = (
                hashlib.sha256(protected_access_token.encode()).hexdigest()
                if protected_access_token is not None
                else None
            )
            protected_row = connection.execute(
                "SELECT value FROM repository_metadata WHERE key = 'protected_access_sha256'"
            ).fetchone()
            if protected_row is None:
                stored_digest = supplied_digest or "disabled"
                connection.execute(
                    "INSERT INTO repository_metadata(key, value) VALUES (?, ?)",
                    ("protected_access_sha256", stored_digest),
                )
            else:
                stored_digest = protected_row["value"]
            if supplied_digest is not None:
                self._bind_protected_access(stored_digest, supplied_digest)
            # Additive, versioned migration: existing run/artifact/history rows
            # remain byte-for-byte unchanged, and old readers ignore this table.
            connection.execute(
                "CREATE TABLE IF NOT EXISTS jobs("
                "job_id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs(run_id), "
                "request_digest TEXT NOT NULL, record_json TEXT NOT NULL, "
                "UNIQUE(run_id, request_digest))"
            )
            connection.execute(
                "INSERT OR IGNORE INTO repository_metadata(key, value) VALUES ('jobs_schema', ?)",
                (JOB_RECORD_SCHEMA,),
            )
            jobs_schema = connection.execute(
                "SELECT value FROM repository_metadata WHERE key = 'jobs_schema'"
            ).fetchone()
            _expect_schema(jobs_schema["value"], JOB_RECORD_SCHEMA, "jobs repository")
            connection.commit()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._io_lock:
            if self._read_only:
                if self._read_connection is None:
                    raise RepositoryError("protected inspection is closed")
                yield self._read_connection
                return
            connection = sqlite3.connect(self.database_path, timeout=30)
            try:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = FULL")
                connection.execute("PRAGMA busy_timeout = 30000")
                yield connection
            finally:
                connection.close()

    def _require_writable(self) -> None:
        if self._read_only:
            raise RepositoryError("run repository is open for inspection only")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._require_writable()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            else:
                connection.commit()

    @contextmanager
    def _connection_or_existing(
        self, connection: sqlite3.Connection | None
    ) -> Iterator[sqlite3.Connection]:
        if connection is not None:
            yield connection
            return
        with self._connection() as created:
            yield created

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection,
        run_id: str,
        event_type: str,
        record_id: str,
        payload: object,
    ) -> int:
        cursor = connection.execute(
            "INSERT INTO lifecycle_events(run_id, event_type, record_id, payload_json) "
            "VALUES (?, ?, ?, ?)",
            (run_id, event_type, record_id, _canonical_json(payload)),
        )
        if cursor.lastrowid is None:
            raise RepositoryError("database did not allocate an event sequence")
        return int(cursor.lastrowid)

    @staticmethod
    def _idempotent_record(
        connection: sqlite3.Connection,
        scope: str,
        key: str,
        request: object,
    ) -> str | None:
        request_digest = _digest(f"idempotency:{scope}", request)
        row = connection.execute(
            "SELECT request_digest, record_id FROM idempotency_keys "
            "WHERE scope = ? AND idempotency_key = ?",
            (scope, key),
        ).fetchone()
        if row is None:
            return None
        if row["request_digest"] != request_digest:
            record_type = scope.partition(":")[0]
            raise IdempotencyConflict(
                f"idempotency key {key!r} was reused for a different {record_type} request"
            )
        return str(row["record_id"])

    @staticmethod
    def _remember_idempotency(
        connection: sqlite3.Connection,
        scope: str,
        key: str,
        request: object,
        record_id: str,
    ) -> None:
        connection.execute(
            "INSERT INTO idempotency_keys(scope, idempotency_key, request_digest, record_id) "
            "VALUES (?, ?, ?, ?)",
            (scope, key, _digest(f"idempotency:{scope}", request), record_id),
        )

    @staticmethod
    def _require_versions(
        connection: sqlite3.Connection, run_id: str, version_ids: Sequence[str]
    ) -> None:
        for version_id in version_ids:
            row = connection.execute(
                "SELECT run_id FROM artifact_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if row is None:
                raise UnknownRecordError(f"unknown parent artifact version {version_id!r}")
            if row["run_id"] != run_id:
                raise RepositoryError("artifact version belongs to another run")

    @staticmethod
    def _execution_terminal_values(execution: TrialExecution) -> dict[str, Any]:
        return {
            "status": execution.status,
            "evidence_ref": execution.evidence_ref,
            "protected_evidence_ref": execution.protected_evidence_ref,
            "runtime_checkpoint_ref": execution.runtime_checkpoint_ref,
            "trajectory_refs": list(execution.trajectory_refs),
            "cost": dict(execution.cost),
            "error": execution.error,
            "reproduction": asdict(execution.reproduction),
        }

    @staticmethod
    def _reproduction_from_json(value: str) -> ReproductionReport:
        raw = json.loads(value)
        return ReproductionReport(
            artifact_rehydration=ReproductionStatus(**raw["artifact_rehydration"]),
            execution_rerun=ReproductionStatus(**raw["execution_rerun"]),
            runtime_resume=ReproductionStatus(**raw["runtime_resume"]),
            numeric_equivalence=ReproductionStatus(**raw["numeric_equivalence"]),
        )


__all__ = [
    "IdempotencyConflict",
    "IntegrityError",
    "RepositoryError",
    "RunRepository",
    "UnknownRecordError",
]

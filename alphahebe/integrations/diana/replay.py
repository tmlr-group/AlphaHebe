"""Run a linked, identity-checked replay without rewriting the original evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from alphahebe.integrations.diana.artifacts import canonical_bytes
from alphahebe.integrations.diana.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.source import SourceDianaExecutor
from alphahebe.integrations.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceWorkspaceMaterializer,
)
from alphahebe.runs import RunRepository
from alphahebe.runs.records import ReproductionReport, ReproductionStatus


def replay_execution(
    repository: RunRepository,
    execution_id: str,
    executor: DianaExecutor,
    *,
    idempotency_key: str,
):
    original = repository.get_execution(execution_id)
    expected = {
        key: value
        for key, value in original.envelope.items()
        if key not in {"authority", "candidate_id"}
    }
    if canonical_bytes(expected) != canonical_bytes(executor.identity):
        raise ValueError("Replay runtime, code, configuration or dependency identity differs")
    authority = original.envelope.get("authority")
    if authority not in {"search", "promotion"}:
        raise ValueError("Original execution has no supported evidence authority")
    candidate_id = original.envelope["candidate_id"]
    version = repository.get_version(original.artifact_version_id)
    payload = repository.load_payload(version.version_id)
    reservation = repository.reserve_execution(
        run_id=original.run_id,
        artifact_version_id=version.version_id,
        envelope=original.envelope,
        replay_of_execution_id=execution_id,
        idempotency_key=idempotency_key,
    )
    if not reservation.created:
        raise ValueError("Replay key already exists; inspect it or use a fresh replay key")
    replay = reservation.execution
    try:
        evidence = executor.execute(payload, candidate_id=candidate_id)
        if (
            evidence.candidate_id != candidate_id
            or evidence.artifact_digest != version.artifact_digest
        ):
            raise ValueError("Replay evidence does not match the requested version")
        old_data = {ref for ref in original.trajectory_refs if ref.startswith("dataset://sha256/")}
        new_data = {ref for ref in evidence.trajectory_refs if ref.startswith("dataset://sha256/")}
        if evidence.status == "complete" and (not old_data or old_data != new_data):
            raise ValueError(
                "Resolved replay dataset differs or the original has no dataset identity"
            )
        digest = hashlib.sha256(canonical_bytes(asdict(evidence))).hexdigest()
        status = "complete" if evidence.status == "complete" else "failed"
        return repository.finish_execution(
            replay.execution_id,
            status=status,
            evidence_ref=f"evidence://sha256/{digest}" if authority == "search" else None,
            protected_evidence_ref=(
                f"protected-evidence://sha256/{digest}" if authority == "promotion" else None
            ),
            trajectory_refs=evidence.trajectory_refs,
            cost=asdict(evidence.cost),
            error=evidence.error,
            reproduction=ReproductionReport(
                artifact_rehydration=ReproductionStatus("available", "CAS digest verified"),
                execution_rerun=ReproductionStatus(
                    "available" if status == "complete" else "blocked"
                ),
                numeric_equivalence=ReproductionStatus(
                    "unknown", "Model outputs may be stochastic"
                ),
            ),
        )
    except BaseException as exc:
        repository.finish_execution(
            replay.execution_id,
            status="failed",
            error=f"Replay failed ({type(exc).__name__})",
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("execution_id")
    parser.add_argument("evaluation", type=Path, help="Private EvaluationEnvelope YAML/JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--key", required=True)
    parser.add_argument(
        "--target-config", type=Path, help="Private Pi target runtime binding for harness replay"
    )
    parser.add_argument(
        "--trust-source", action="store_true", help="Allow trusted local source; not an OS sandbox"
    )
    args = parser.parse_args(argv)
    repository = RunRepository(args.repository)
    original = repository.get_execution(args.execution_id)
    envelope = EvaluationEnvelope(**yaml.safe_load(args.evaluation.read_text()))
    if original.envelope.get("target_executor") == "pi_target_harness":
        from alphahebe.integrations.diana.pi_target import PiTargetDianaExecutor
        from alphahebe.integrations.pi import PiOptimizerConfig

        if args.target_config is None:
            raise ValueError("Pi target harness replay requires --target-config")
        target = PiOptimizerConfig(**json.loads(args.target_config.read_text()))
        executor = PiTargetDianaExecutor(
            args.output,
            envelope,
            target=target,
            execution_context=original.envelope["execution_context"],
        )
    elif "source_revision" in original.envelope:
        options = dict(original.envelope["source_policy"])
        options["allowed_selectors"] = frozenset(
            SourceSelector(**dict(item)) for item in options["allowed_selectors"]
        )
        options["protected_patterns"] = tuple(options["protected_patterns"])
        options["secret_patterns"] = tuple(options["secret_patterns"])
        materializer = SourceWorkspaceMaterializer(
            original.envelope["source_revision"], SourceMutationPolicy(**options)
        )
        if original.envelope.get("source_executor") == "native_harness":
            from alphahebe.integrations.diana.harness_source import HarnessSourceDianaExecutor

            executor = HarnessSourceDianaExecutor(
                args.output,
                envelope,
                materializer=materializer,
                agent=original.envelope["source_agent"],
                entrypoint=original.envelope["source_entrypoint"],
            )
        elif original.envelope.get("source_executor") == "benchmark_submission":
            from alphahebe.integrations.diana.benchmarks.source_submission import (
                SourceSubmissionDianaExecutor,
            )

            executor = SourceSubmissionDianaExecutor(
                args.output,
                envelope,
                materializer=materializer,
                source_file=original.envelope["source_entrypoint"],
                trusted_source=args.trust_source,
            )
        else:
            executor = SourceDianaExecutor(
                args.output,
                envelope,
                materializer=materializer,
                argv=tuple(original.envelope["source_argv"]),
                trusted_source=args.trust_source,
            )
    else:
        executor = DianaExecutor(args.output, envelope)
    result = replay_execution(repository, args.execution_id, executor, idempotency_key=args.key)
    print(json.dumps(asdict(result), indent=2))
    return 0 if result.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

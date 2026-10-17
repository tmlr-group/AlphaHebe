"""Train, freeze, then validate without exposing validation to search."""

from pathlib import Path

from alphahebe._internal.json_file import digest, write_json


def run_classification_experiment(
    *,
    optimizer,
    baseline,
    training,
    validation_factory,
    budget,
    output,
    identity,
    encode_candidate,
    timeout_s=1800,
    require_changed_candidate=True,
):
    """Validation is constructed only after a durable selected artifact exists.

    Resume behavior of paid calls is owned by the bound optimizer journal and
    execution callback. Neither this function nor a validation failure restarts
    a model call. Never overwrite a completed experiment report.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "report.json").exists():
        raise FileExistsError("Experiment already completed")
    identity_path = output / "identity.json"
    if identity_path.exists():
        import json

        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Experiment identity changed")
    else:
        write_json(identity_path, identity)
    try:
        result = optimizer.optimize(baseline, budget=budget, run_trial=training)
        selected = result.candidate_config
        frozen = {
            "identity_sha256": digest(identity),
            "artifact_digest": training.candidate_digest(selected),
            "candidate": encode_candidate(selected),
            "selection_basis": "training-only repeated balanced accuracy",
        }
        write_json(output / "selected.json", frozen)
        write_json(output / "search.json", result.search_record)
        write_json(output / "training-measurements.json", training.reports)
        changed = training.candidate_digest(baseline) != frozen["artifact_digest"]
        report = {
            "status": "complete",
            "changed": changed,
            "selected_digest": frozen["artifact_digest"],
        }
        if not changed and require_changed_candidate:
            report["validation"] = {"status": "skipped", "reason": "no_changed_candidate"}
        else:
            validation = validation_factory()
            ids = tuple(validation.examples)
            measurements = {}
            for name, candidate in (("baseline", baseline), ("selected", selected)):
                measurement = validation.measure(
                    candidate, ids, execution_id=f"validation-{name}", timeout_s=timeout_s
                )
                write_json(output / f"validation-{name}.json", measurement)
                measurements[name] = measurement["metrics"]
            report["validation"] = {"status": "complete", **measurements}
        write_json(output / "report.json", report)
        return report
    except BaseException as error:
        write_json(
            output / "failure.json",
            {"status": "failed", "error_type": type(error).__name__, "error": str(error)},
        )
        raise

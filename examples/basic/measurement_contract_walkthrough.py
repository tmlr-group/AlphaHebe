"""Constructed walkthrough of the reference-free measurement contracts.

The fixture never contacts a model, Pi, Diana, or a benchmark service.  It
shows one public solver record becoming a strict request, one binary verdict
becoming a development observation, and the five required failure paths.  A
calibration label or hold-out item is intentionally absent: those outputs stay
on the evaluation side.

Run: ``python examples/basic/measurement_contract_walkthrough.py``
"""

from __future__ import annotations

import json

from alphadiana.measurement import (
    JudgeIdentity,
    JudgmentRequest,
    MeasurementContractError,
    MeasurementUsage,
    invalid_judgment,
    parse_judgment_output,
    project_solver_record,
)

from alphahebe.integrations.diana.runtime.measurement_observation import project_observation


def fixture_record() -> dict[str, object]:
    return {
        "dataset_revision": "fixture-dataset-2026-09-15",
        "task_id": "fixture-item-1",
        "sample_index": 0,
        "problem": "Compute 2 + 2.",
        "predicted": "4",
        "answer_type": "exactMatch",
        "attachments": {"prompt.txt": "a" * 64},
        "trajectory": [
            {
                "type": "message",
                "role": "assistant",
                "content": "I will compute the sum.",
            },
            {
                "type": "tool_result",
                "role": "tool",
                "tool_results": [{"tool_use_id": "call-1", "content": "4", "is_error": False}],
            },
        ],
        # This content-addressed reference is bound into the request digest.
        # The observation still marks it unavailable because no resolver is
        # configured by this offline walkthrough.
        "solver_trajectory_ref": "solver://sha256/" + "f" * 64,
        # These are present to demonstrate that the raw-record adapter drops
        # evaluator-owned values before constructing the request.
        "ground_truth": "PRIVATE_GOLD",
        "score": 1.0,
        "scorer_rationale": "PRIVATE_RATIONALE",
    }


def identity(request: JudgmentRequest, *, arm: str = "pi") -> JudgeIdentity:
    return JudgeIdentity(
        model="gpt-5.6",
        reasoning={"effort": "xhigh"},
        instructions_digest="b" * 64,
        pi_version="pi-fixture",
        image_digest="sha256:" + "c" * 64,
        dataset_revision=request.dataset_revision,
        item_id=request.item_id,
        solver_record_digest=request.solver_record_digest,
        arm=arm,
        runtime_policy_digest="d" * 64,
        extension_digest="e" * 64,
    )


def show(title: str, value: object) -> None:
    print(f"\n== {title} ==")
    if hasattr(value, "to_json"):
        print(value.to_json(indent=2))
    else:
        print(json.dumps(value, sort_keys=True, indent=2, default=str))


def main() -> None:
    # A development result must carry this declaration in the immutable
    # request; raw records otherwise default to protected calibration scope.
    request = project_solver_record(fixture_record(), scope="development")
    show("public judgment request", request)
    result = parse_judgment_output(
        '{"verdict":"correct","rationale":"The tool result and final answer agree.",'
        '"evidence":["step-2"]}',
        sample_id=request.sample_id,
        identity=identity(request),
        usage=MeasurementUsage(prompt_tokens=42, completion_tokens=18, model_calls=1),
        execution_id="measurement-fixture-1",
        trace_ref="private://measurement-fixture-1/normalized_trace.json",
    )
    show("complete binary verdict", result)
    try:
        observation = project_observation(
            request,
            result,
            run_id="run-fixture",
            target_version_id="solver-v1",
            execution_id="measurement-fixture-1",
            measurement_name="dev_judge_correct",
        )
    except MeasurementContractError as exc:
        # This is the expected state before #10's shared improver contracts
        # are installed.  Once #10 is present, the same call prints the full
        # Observation record without any code or schema change here.
        print(f"\n== development observation ==\nprojection unavailable: {exc}")
    else:
        show("development observation", observation)

    failures = (
        (
            "parse failure",
            parse_judgment_output(
                "not JSON",
                sample_id=request.sample_id,
                identity=identity(request),
            ),
        ),
        (
            "timeout",
            invalid_judgment(
                "timeout",
                sample_id=request.sample_id,
                identity=identity(request),
                error="Pi deadline expired",
            ),
        ),
        (
            "provider error",
            invalid_judgment(
                "provider_error",
                sample_id=request.sample_id,
                identity=identity(request, arm="direct"),
                error="provider returned a retryable failure",
            ),
        ),
        (
            "cannot determine output",
            parse_judgment_output(
                '{"verdict":"cannot determine","rationale":"insufficient evidence","evidence":[]}',
                sample_id=request.sample_id,
                identity=identity(request),
            ),
        ),
    )
    for title, failure in failures:
        show(title, failure)

    rejected = request.to_dict()
    rejected["reference_answer"] = "PRIVATE_GOLD"
    try:
        JudgmentRequest.from_dict(rejected)
    except ValueError as exc:
        print(f"\n== request with reference answer ==\nrejected: {exc}")
    else:
        raise AssertionError("reference answer crossed the request boundary")


if __name__ == "__main__":
    main()

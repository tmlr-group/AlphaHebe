"""Declarative repair expectations checked against authorized training outputs."""

import copy

from alphahebe._internal.json_file import digest
from alphahebe._internal.json_value import same_json


def compare_training_outputs(before, after):
    """Compare paired extra training measurements, never infer unobserved success."""
    if before["batch"] != after["batch"] or before["batch"]["split"] != "train":
        raise ValueError("Preservation audit requires the identical training batch")
    rows = []
    for index, (old, new, old_score, new_score) in enumerate(
        zip(before["examples"], after["examples"], before["scores"], after["scores"], strict=True)
    ):
        comparable = (
            old["task_id"] == new["task_id"]
            and "public_input" in old
            and "public_input" in new
            and digest(old["public_input"]) == digest(new["public_input"])
            and all(
                e.get("status", "complete") == "complete"
                and all(x.get("status", "complete") == "complete" for x in e.get("executions", []))
                for e in (old, new)
            )
        )
        rows.append(
            {
                "occurrence_index": index,
                "task_id": old["task_id"],
                "status": (
                    "unverified"
                    if not comparable
                    else "worse"
                    if new_score < old_score
                    else "better"
                    if new_score > old_score
                    else "unchanged"
                ),
                "before_score": old_score,
                "after_score": new_score,
                "before_agreement": old.get("agreement"),
                "after_agreement": new.get("agreement"),
                "agreement_verified": (
                    comparable and old.get("agreement") in (0, 1) and new.get("agreement") in (0, 1)
                ),
                "incorrect_to_correct": (
                    comparable and old.get("agreement") == 0 and new.get("agreement") == 1
                ),
                "correct_to_incorrect": (
                    comparable and old.get("agreement") == 1 and new.get("agreement", 1) < 1
                ),
                "before": copy.deepcopy(old),
                "after": copy.deepcopy(new),
            }
        )
    return rows


def output_at(example, path):
    if (
        not isinstance(path, list)
        or not path
        or any(not isinstance(key, str) or not key for key in path)
    ):
        raise ValueError("Repair path must be a nonempty string list")
    if any(
        key in {"task_id", "target", "training_guidance", "public_input", "input"} for key in path
    ):
        raise ValueError("Repair checks must inspect outputs, not inputs or supervision")
    if (
        len(path) >= 6
        and path[0] == "executions"
        and path[2:4] == ["evidence", "calls"]
        and path[5] == "request"
    ):
        raise ValueError("Repair checks must inspect outputs, not retained call inputs")
    value = example
    for key in path:
        if isinstance(value, list):
            if not key.isdigit():
                raise KeyError(key)
            value = value[int(key)]
        else:
            value = value[key]
    return value


def bind_checks(checks, evidence, allowed_refs):
    """Bind each expectation to one actual parent execution occurrence."""
    examples, refs = evidence.get("examples", []), evidence["evidence_ids"]
    if len(examples) != len(refs):
        raise ValueError("Repair checks require occurrence-aligned training examples")
    if not isinstance(checks, list) or not checks:
        raise ValueError("At least one repair or preservation check is required")
    bound, seen = [], set()
    for check in checks:
        if not isinstance(check, dict) or set(check) != {"evidence_id", "kind", "path", "expected"}:
            raise ValueError("Repair check requires evidence_id, kind, path and expected")
        ref = check["evidence_id"]
        if ref not in allowed_refs or refs.count(ref) != 1:
            raise ValueError("Repair check must cite one diagnosed training occurrence")
        if check["kind"] not in {"repair", "preserve"}:
            raise ValueError("Repair check kind must be repair or preserve")
        index = refs.index(ref)
        example = examples[index]
        task = example.get("task_id")
        if not isinstance(task, str) or not task:
            raise ValueError("Repair check needs an actual task identity")
        try:
            before = output_at(example, check["path"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Repair path is absent from the parent observation") from exc
        signature = digest([ref, check["path"]])
        if signature in seen:
            raise ValueError("Duplicate repair check")
        seen.add(signature)
        if check["kind"] == "preserve" and not same_json(before, check["expected"]):
            raise ValueError("Preservation expectation must match the observed parent output")
        bound.append(
            {
                **copy.deepcopy(check),
                "task_id": task,
                "occurrence": sum(e.get("task_id") == task for e in examples[:index]),
                "before": copy.deepcopy(before),
                "input_digest": digest(example["public_input"])
                if "public_input" in example
                else None,
            }
        )
    return bound


def assess_checks(checks, evidence):
    """Missing, failed or noncomparable observations are never accepted repairs."""
    results = []
    for check in checks:
        matching = [e for e in evidence.get("examples", []) if e.get("task_id") == check["task_id"]]
        result = {**copy.deepcopy(check), "status": "unverified"}
        try:
            example = matching[check["occurrence"]]
            if (
                check["input_digest"] is not None
                and digest(example.get("public_input")) != check["input_digest"]
            ):
                raise ValueError("Input changed")
            if example.get("status", "complete") != "complete" or any(
                x.get("status", "complete") != "complete" for x in example.get("executions", [])
            ):
                raise ValueError("Incomplete execution")
            actual = output_at(example, check["path"])
            result.update(
                actual=copy.deepcopy(actual),
                status=("passed" if same_json(actual, check["expected"]) else "failed"),
            )
        except (KeyError, IndexError, TypeError, ValueError):
            result["reason"] = "Missing, incomplete or noncomparable output"
        results.append(result)
    statuses = [r["status"] for r in results]
    status = "passed"
    if not results or "unverified" in statuses:
        status = "unverified"
    elif any(r["kind"] == "preserve" and r["status"] == "failed" for r in results):
        status = "regressed"
    elif "failed" in statuses:
        status = (
            "partial"
            if any(r["kind"] == "repair" and r["status"] == "passed" for r in results)
            else "unfulfilled"
        )
    return {"status": status, "requires_repair": status != "passed", "checks": results}

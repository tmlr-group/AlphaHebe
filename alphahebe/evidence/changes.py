"""Connect diagnosed components, actual file changes and training execution steps."""

import copy

from alphahebe._internal.json_file import digest


def component_mapping(mapping):
    """Validate caller-owned component names; no task-specific names are inferred."""
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ValueError("component_map must be a mapping")
    result = {}
    for name, entry in mapping.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Component names must be nonempty strings")
        if not isinstance(entry, dict) or set(entry) != {"files", "services"}:
            raise ValueError("Each component requires files and services")
        for key in ("files", "services"):
            values = entry[key]
            if (
                not isinstance(values, (list, tuple))
                or any(not isinstance(v, str) or not v.strip() for v in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError("Component files and services must be unique string lists")
        if not entry["files"] and not entry["services"]:
            raise ValueError("A component must identify mutable files or observed services")
        result[name] = {key: list(entry[key]) for key in ("files", "services")}
    return result


def align_diagnosis(mapping, diagnosis, before, after):
    """Check coverage of declared targets, not whether the explanation is true."""
    if not mapping:
        return None
    targets = diagnosis.get("component_ids")
    if not targets:
        raise ValueError("Call record_diagnosis_targets before proposing this diagnosis")
    changed = sorted(key for key in before if before[key] != after[key])
    reason = diagnosis.get("indirect_change_reason", "")
    components = {}
    for name in targets:
        direct = sorted(set(mapping[name]["files"]) & set(changed))
        if not direct and not reason.strip():
            raise ValueError(
                f"Diagnosed component {name} was not changed; explain an indirect repair "
                "with record_diagnosis_targets before proposing"
            )
        components[name] = {
            "status": "direct" if direct else "indirect_explained",
            "changed_files": direct,
            "explanation": None if direct else reason,
        }
    return {"changed_files": changed, "components": components, "causality_proven": False}


def execution_view(example, mapping):
    """Expose only supplied observations; missing call inputs remain explicitly absent."""
    result = {
        key: copy.deepcopy(example[key])
        for key in ("task_id", "public_input", "target", "training_guidance", "agreement")
        if key in example
    }
    result["executions"] = []
    mapped_services = {s for entry in mapping.values() for s in entry["services"]}
    for execution in example.get("executions", []):
        calls = execution.get("evidence", {}).get("calls", [])
        steps = [
            {
                "index": index,
                "service": call.get("service"),
                "status": call.get("status", "unknown"),
                "input_status": "observed" if "request" in call else "not_retained",
                "request": copy.deepcopy(call.get("request")),
                "outputs": {
                    key: copy.deepcopy(call[key])
                    for key in ("response", "response_text", "raw_output", "result", "text")
                    if key in call
                },
            }
            for index, call in enumerate(calls)
        ]
        result["executions"].append(
            {
                "prediction": copy.deepcopy(execution.get("prediction")),
                "result": copy.deepcopy(execution.get("evidence", {}).get("result")),
                "components": {
                    name: [s for s in steps if s["service"] in entry["services"]]
                    for name, entry in mapping.items()
                },
                "unmapped_steps": [s for s in steps if s["service"] not in mapped_services],
            }
        )
    return result


def compare_execution_steps(before, after, mapping):
    """One paired training occurrence, with honest comparability and absent-input status."""

    def complete(row):
        return (
            row.get("status", "complete") == "complete"
            and bool(row.get("executions"))
            and all(
                execution.get("status", "complete") == "complete"
                and all(
                    call.get("status", "complete") == "complete"
                    for call in execution.get("evidence", {}).get("calls", [])
                )
                for execution in row.get("executions", [])
            )
        )

    comparable = (
        before.get("task_id") == after.get("task_id")
        and "public_input" in before
        and "public_input" in after
        and digest(before["public_input"]) == digest(after["public_input"])
        and before.get("target") == after.get("target")
        and len(before.get("executions", [])) == len(after.get("executions", []))
        and complete(before)
        and complete(after)
    )
    return {
        "comparable": comparable,
        "causality_proven": False,
        "reason": None if comparable else "Missing, changed or incomplete paired training evidence",
        "before": execution_view(before, mapping),
        "after": execution_view(after, mapping),
    }

"""Identity-bound optimizer operations and model-session checkpoints for replay."""

from __future__ import annotations

import json
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json


def _copy_json(value: object) -> object:
    return json.loads(json.dumps(value, allow_nan=False))


def _unique_mapping(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate optimizer checkpoint field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite optimizer checkpoint value: {value}")


def _validate_request(request: object) -> None:
    if (
        not isinstance(request, dict)
        or set(request) != {"name", "arguments"}
        or not isinstance(request["name"], str)
        or not request["name"].strip()
        or not isinstance(request["arguments"], dict)
    ):
        raise ValueError("Optimizer operation requires a name and arguments mapping")


def _operation_id(identity: dict, index: int, segment: int, request: dict) -> str:
    return digest({"identity": identity, "index": index, "segment": segment, "request": request})


class OptimizerCheckpoint:
    """Persist receipts, without executing or authorizing any pending operation.

    The controller must hold the run's exclusive lock for this object's entire
    lifetime. Records contain trusted private model context and tool results;
    never expose this file to a proposer workspace. A pending receipt permits
    the owner to reconstruct its pre-operation state and reconcile execution,
    not to repeat an external side effect. After a write error, reopen the file
    before continuing: a failed fsync may occur after an atomic replacement.
    """

    def __init__(self, path: Path, identity: dict, *, resume: bool = False):
        if not isinstance(identity, dict):
            raise ValueError("Optimizer checkpoint identity must be a mapping")
        identity = _copy_json(identity)
        self.path = path
        self._write_failed = False
        if path.exists():
            if not resume:
                raise FileExistsError("Optimizer checkpoint exists; use explicit resume")
            saved = json.loads(
                path.read_text(), object_pairs_hook=_unique_mapping, parse_constant=_reject_constant
            )
            if not isinstance(saved, dict) or set(saved) != {"state", "digest"}:
                raise ValueError("Malformed optimizer checkpoint envelope")
            if isinstance(saved["state"], dict) and type(saved["state"].get("version")) is int:
                if saved["state"]["version"] == 1:
                    raise ValueError(
                        "Optimizer checkpoint version 1 has no segment transitions; cannot resume"
                    )
            self._validate(saved["state"])
            if digest(saved["state"]) != saved["digest"]:
                raise ValueError("Optimizer checkpoint digest mismatch")
            if digest(saved["state"]["identity"]) != digest(identity):
                raise ValueError("Optimizer resume identity changed")
            self._state = saved["state"]
        else:
            if resume:
                raise FileNotFoundError("Optimizer resume checkpoint is missing")
            self._commit(
                {
                    "version": 2,
                    "identity": identity,
                    "operations": [],
                    "session_checkpoint": None,
                    "segment_metadata": None,
                    "segments": [],
                }
            )

    def _assert_usable(self) -> None:
        if self._write_failed:
            raise RuntimeError("Optimizer checkpoint write failed; reopen before continuing")

    def _commit(self, state: dict) -> None:
        self._assert_usable()
        self._validate(state)
        try:
            write_json(self.path, {"state": state, "digest": digest(state)})
        except Exception:
            self._write_failed = True
            raise
        self._state = state

    @property
    def operations(self) -> list[dict]:
        self._assert_usable()
        return _copy_json(self._state["operations"])

    @property
    def completed_segments(self) -> list[dict]:
        self._assert_usable()
        return _copy_json(self._state["segments"])

    @property
    def segment_number(self) -> int:
        self._assert_usable()
        return len(self._state["segments"])

    def begin_operation(self, request: dict) -> int:
        """Save a pending receipt, or re-enter the same unresolved transition."""
        self._assert_usable()
        _validate_request(request)
        request = _copy_json(request)
        operations = self._state["operations"]
        if operations and operations[-1]["status"] == "pending":
            pending = operations[-1]
            if digest(pending["request"]) != digest(request):
                raise ValueError("Optimizer pending operation request changed")
            return pending["index"]
        index = len(operations)
        state = _copy_json(self._state)
        state["operations"].append(
            {
                "index": index,
                "operation_id": _operation_id(
                    state["identity"], index, self.segment_number, request
                ),
                "segment": self.segment_number,
                "request": request,
                "status": "pending",
            }
        )
        self._commit(state)
        return index

    def complete_operation(self, index: int, result: object) -> None:
        """Save an owner's reconciled result; identical receipt retries are harmless."""
        self._assert_usable()
        if type(index) is not int or not 0 <= index < len(self._state["operations"]):
            raise ValueError("Optimizer operation index is not recorded")
        result = _copy_json(result)
        operation = self._state["operations"][index]
        if operation["status"] == "complete":
            if digest(operation["result"]) != digest(result):
                raise ValueError("Optimizer completed operation result changed")
            return
        state = _copy_json(self._state)
        state["operations"][index].update(status="complete", result=result)
        self._commit(state)

    def save_session_checkpoint(self, snapshot: dict) -> None:
        """Save model context and its delivered-tool cursor, retaining any ACK gap.

        An explicit cursor can lag behind complete operations when the model has
        not received their results. An omitted cursor captures all complete ones.
        """
        self._assert_usable()
        if not isinstance(snapshot, dict):
            raise ValueError("Optimizer session checkpoint must be a mapping")
        snapshot = _copy_json(snapshot)
        cursor = sum(op["status"] == "complete" for op in self._state["operations"])
        segment_start = (
            self._state["segments"][-1]["controller_cursor"] if self._state["segments"] else 0
        )
        snapshot.setdefault("controller_cursor", cursor)
        if (
            type(snapshot["controller_cursor"]) is not int
            or not segment_start <= snapshot["controller_cursor"] <= cursor
        ):
            raise ValueError("Optimizer session controller_cursor is outside committed operations")
        state = _copy_json(self._state)
        state["session_checkpoint"] = snapshot
        self._commit(state)

    def get_session_checkpoint(self) -> dict | None:
        self._assert_usable()
        return _copy_json(self._state["session_checkpoint"])

    def clear_session_checkpoint(self) -> None:
        self._assert_usable()
        state = _copy_json(self._state)
        state["session_checkpoint"] = None
        self._commit(state)

    def begin_segment(self, metadata: dict) -> None:
        """Save the owner's initial decision state before starting a model segment."""
        self._assert_usable()
        if not isinstance(metadata, dict):
            raise ValueError("Optimizer segment metadata must be a mapping")
        metadata = _copy_json(metadata)
        existing = self._state["segment_metadata"]
        if existing is not None:
            if digest(existing) != digest(metadata):
                raise ValueError("Optimizer active segment metadata changed")
            return
        state = _copy_json(self._state)
        state["segment_metadata"] = metadata
        self._commit(state)

    def get_segment_metadata(self) -> dict | None:
        self._assert_usable()
        return _copy_json(self._state["segment_metadata"])

    def complete_segment(self, result: dict, *, transition: dict | None = None) -> int:
        """Seal result and owner's next action, clearing active context atomically."""
        self._assert_usable()
        if not isinstance(result, dict):
            raise ValueError("Optimizer segment result must be a mapping")
        if transition is not None and not isinstance(transition, dict):
            raise ValueError("Optimizer segment transition must be a mapping")
        if any(op["status"] == "pending" for op in self._state["operations"]):
            raise RuntimeError("Optimizer segment has an unresolved pending operation")
        state = _copy_json(self._state)
        number = self.segment_number
        state["segments"].append(
            {
                "number": number,
                "controller_cursor": len(state["operations"]),
                "result": _copy_json(result),
                "transition": _copy_json(transition),
            }
        )
        state["session_checkpoint"] = None
        state["segment_metadata"] = None
        self._commit(state)
        return number

    @staticmethod
    def _validate(state: object) -> None:
        if (
            not isinstance(state, dict)
            or set(state)
            != {
                "version",
                "identity",
                "operations",
                "session_checkpoint",
                "segment_metadata",
                "segments",
            }
            or type(state["version"]) is not int
            or state["version"] != 2
            or not isinstance(state["identity"], dict)
            or not isinstance(state["operations"], list)
            or not isinstance(state["segments"], list)
        ):
            raise ValueError("Malformed optimizer checkpoint state")
        if state["segment_metadata"] is not None and not isinstance(
            state["segment_metadata"], dict
        ):
            raise ValueError("Malformed optimizer active segment metadata")
        operations = state["operations"]
        complete_count = 0
        for index, operation in enumerate(operations):
            if not isinstance(operation, dict):
                raise ValueError("Malformed optimizer operation record")
            status = operation.get("status")
            keys = {"index", "operation_id", "segment", "request", "status"}
            if status == "complete":
                keys.add("result")
                complete_count += 1
            elif status != "pending" or index != len(operations) - 1:
                raise ValueError("Only the final optimizer operation may be pending")
            if (
                set(operation) != keys
                or type(operation["index"]) is not int
                or operation["index"] != index
                or type(operation["segment"]) is not int
                or not 0 <= operation["segment"] <= len(state["segments"])
            ):
                raise ValueError("Malformed optimizer operation order")
            _validate_request(operation["request"])
            if operation["operation_id"] != _operation_id(
                state["identity"], index, operation["segment"], operation["request"]
            ):
                raise ValueError("Optimizer operation ID mismatch")
        previous_cursor = 0
        for number, segment in enumerate(state["segments"]):
            if (
                not isinstance(segment, dict)
                or set(segment) != {"number", "controller_cursor", "result", "transition"}
                or type(segment["number"]) is not int
                or segment["number"] != number
                or type(segment["controller_cursor"]) is not int
                or not previous_cursor <= segment["controller_cursor"] <= complete_count
                or not isinstance(segment["result"], dict)
                or segment["transition"] is not None
                and not isinstance(segment["transition"], dict)
            ):
                raise ValueError("Malformed optimizer segment record")
            previous_cursor = segment["controller_cursor"]
        segment_number = 0
        for index, operation in enumerate(operations):
            while (
                segment_number < len(state["segments"])
                and state["segments"][segment_number]["controller_cursor"] <= index
            ):
                segment_number += 1
            if operation["segment"] != segment_number:
                raise ValueError("Optimizer operation belongs to a different segment")
        snapshot = state["session_checkpoint"]
        if snapshot is not None and (
            not isinstance(snapshot, dict)
            or type(snapshot.get("controller_cursor")) is not int
            or not previous_cursor <= snapshot["controller_cursor"] <= complete_count
        ):
            raise ValueError("Malformed optimizer session controller_cursor")

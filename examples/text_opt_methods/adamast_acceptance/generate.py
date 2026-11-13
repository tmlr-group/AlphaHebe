"""Capture released AdaMAST generation without admitting swallowed failures.

Adapted from tsrigo's AlphaApollo PR #441 (ceaba3811afbd).

This example owns process/log evidence. The child composes oracle-blind inputs;
drafting, calibration, refinement and agreement algorithms stay upstream.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from alphahebe.integrations.adamast.backend import ADAMAST_VERSION
from alphahebe.integrations.adamast.redaction import redact_diagnostic_text

from .agreement import projection_receipt

_ARTIFACTS = (
    "taxonomy.json",
    "manifest.json",
    "artifacts/inputs/traces.normalized.jsonl",
    "agreement-input.json",
)
_MAX_LOG_BYTES = 4 * 1024 * 1024


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def validate_generation_audit(root: Path) -> dict:
    """Missing logs or a caught upstream failure are not complete generation."""
    try:
        receipt = json.loads((root / "generation-audit.json").read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("generation requires a complete captured audit receipt") from exc
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("schema_version")) is not int
        or receipt.get("schema_version") != 2
        or receipt.get("status") != "complete"
        or receipt.get("stdout_complete") is not True
        or type(receipt.get("upstream_exit_code")) is not int
        or receipt["upstream_exit_code"] != 0
        or type(receipt.get("warning_count")) is not int
        or receipt["warning_count"] != 0
        or receipt.get("adamast_version") != ADAMAST_VERSION
    ):
        raise ValueError("generation audit is incomplete or requires review")
    try:
        log_path = root / "generation.log"
        if (
            log_path.stat().st_size > _MAX_LOG_BYTES
            or _digest(log_path) != receipt.get("log_sha256")
            or "[!]" in log_path.read_text()
        ):
            raise ValueError("generation log changed or reports an upstream warning")
        digests = receipt.get("artifact_sha256", {})
        if (
            not isinstance(digests, dict)
            or set(digests) != set(_ARTIFACTS)
            or any(_digest(root / name) != digests[name] for name in _ARTIFACTS)
        ):
            raise ValueError("generation artifacts changed after audit capture")
    except OSError as exc:
        raise ValueError("generation audit is missing its captured artifacts") from exc
    return receipt


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    # This process group belongs to this invocation, never an external service.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def capture_generation(command: list[str], output: Path) -> dict:
    """Run one bounded-log, write-once child; preserve failure receipts on exit."""
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    process = None
    receipt = {
        "schema_version": 2,
        "adamast_version": ADAMAST_VERSION,
        "status": "failed",
        "stdout_complete": False,
        "upstream_exit_code": None,
        "warning_count": 0,
        "warnings": [],
    }
    log_path = output / "generation.log"
    try:
        with log_path.open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
            size = 0
            for line in process.stdout:
                safe = redact_diagnostic_text(line)
                size += len(safe.encode())
                if size > _MAX_LOG_BYTES:
                    raise RuntimeError("generation log exceeded its size budget")
                log.write(safe)
                log.flush()
                print(safe, end="", flush=True)
                if "[!]" in safe:
                    receipt["warning_count"] += 1
                    if len(receipt["warnings"]) < 20:
                        receipt["warnings"].append(safe.strip()[:1000])
                    # Do not spend the remaining model budget on a run that the
                    # consumer cannot admit. The native warning is preserved.
                    _stop(process)
                    break
            else:
                receipt["stdout_complete"] = True
            receipt["upstream_exit_code"] = process.wait()
        receipt["artifact_sha256"] = {
            name: _digest(output / name) for name in _ARTIFACTS if (output / name).is_file()
        }
        receipt["status"] = (
            "complete"
            if receipt["upstream_exit_code"] == 0
            and receipt["warning_count"] == 0
            and set(receipt["artifact_sha256"]) == set(_ARTIFACTS)
            else "review_required"
        )
    finally:
        if process is not None:
            _stop(process)
            receipt["upstream_exit_code"] = process.returncode
            if process.stdout is not None:
                process.stdout.close()
        receipt["wall_seconds"] = time.monotonic() - started
        receipt["log_sha256"] = _digest(log_path) if log_path.exists() else None
        with (output / "generation-audit.json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    args = parser.parse_args()
    if version("adamast") != ADAMAST_VERSION:
        parser.error(f"AdaMAST {ADAMAST_VERSION} is required")
    if not args.traces.is_file() or args.max_rounds < 1 or args.max_output_tokens < 1:
        parser.error("traces must exist and generation limits must be positive")
    projection_receipt(args.traces)
    command = [
        sys.executable,
        "-u",
        "-m",
        "examples.text_opt_methods.adamast_acceptance.agreement",
        "generate",
        "--traces",
        str(args.traces.resolve()),
        "--output",
        str(args.output.resolve()),
        "--provider",
        args.provider,
        "--model",
        args.model,
        "--max-rounds",
        str(args.max_rounds),
        "--max-output-tokens",
        str(args.max_output_tokens),
        "--kappa-target",
        "0.75",
        "--coverage-floor",
        "0.70",
    ]
    receipt = capture_generation(command, args.output)
    print(json.dumps({"generation_audit": receipt["status"]}))
    return 0 if receipt["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

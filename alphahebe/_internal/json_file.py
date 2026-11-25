"""Atomic canonical JSON for owned local state (never an untrusted-code boundary)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from alphahebe._internal.deterministic_json import bytes as deterministic_bytes


def canonical(value: object) -> bytes:
    return deterministic_bytes(value)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".state-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)

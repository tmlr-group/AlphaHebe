"""Freeze trusted Diana package bytes from a clean pinned checkout and its wheel.

The wheel does not authorize itself: every package member must equal a blob in
the independently selected Git revision. Review the resulting anchor together
with the approved package combination and pin changes. This script never changes the pin.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def _git(source: Path, *arguments: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *arguments])


def freeze(source: Path, wheel: Path, commit: str) -> dict:
    """Return a relocatable trust anchor; reject dirty or foreign wheel inputs."""
    if _git(source, "rev-parse", "HEAD").decode().strip() != commit:
        raise ValueError("Diana source HEAD must equal the explicitly selected pin")
    if _git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Diana source must be clean before freezing provenance")
    source_files = {}
    for row in _git(source, "ls-tree", "-rz", commit, "--", "alphadiana").split(b"\0"):
        if not row:
            continue
        metadata, encoded_path = row.split(b"\t", 1)
        mode, kind, blob = metadata.decode().split()
        if kind != "blob" or mode not in {"100644", "100755"}:
            raise ValueError("Diana package must contain regular tracked files")
        relative = PurePosixPath(encoded_path.decode()).relative_to("alphadiana").as_posix()
        source_files[relative] = hashlib.sha256(_git(source, "cat-file", "blob", blob)).hexdigest()
    if "__init__.py" not in source_files:
        raise ValueError("Diana source has no regular package entry point")
    wheel_files = {}
    with ZipFile(wheel) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith("alphadiana/"):
                continue
            relative = PurePosixPath(member.filename).relative_to("alphadiana").as_posix()
            if relative in wheel_files:
                raise ValueError("Diana wheel contains duplicate package members")
            digest = hashlib.sha256(archive.read(member)).hexdigest()
            if source_files.get(relative) != digest:
                raise ValueError(f"Diana wheel member does not match pinned source: {relative}")
            wheel_files[relative] = digest
    if "__init__.py" not in wheel_files:
        raise ValueError("Diana wheel has no package entry point")
    missing_code = {
        name for name in source_files if name.endswith(".py") and name not in wheel_files
    }
    if missing_code:
        raise ValueError(f"Diana wheel omits Python modules: {sorted(missing_code)}")
    return {
        "schema": "alphahebe.diana-provenance.v1",
        "package": "alphadiana",
        "commit": commit,
        "source_files": dict(sorted(source_files.items())),
        "wheel_files": dict(sorted(wheel_files.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--pin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pin = json.loads(args.pin.read_text())
    anchor = freeze(args.source, args.wheel, pin["commit"])
    args.output.write_text(json.dumps(anchor, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

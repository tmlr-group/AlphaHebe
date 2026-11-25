"""Capture SQLite inspection input without opening the live database for I/O."""

from __future__ import annotations

import shutil
import stat
from pathlib import Path

from alphacore.hashing import file_sha256


def _identity(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        observed = path.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(observed.st_mode):
        raise OSError("SQLite inspection inputs must be regular files")
    return (
        observed.st_dev,
        observed.st_ino,
        observed.st_size,
        observed.st_mtime_ns,
        observed.st_ctime_ns,
    )


def copy_stable_database(database: Path, workspace: Path) -> Path:
    """Stage the database and journals without involving SQLite on the source.

    A read-only SQLite connection can create or update WAL sidecars. SQLite
    instead reconstructs its WAL index beside the private copy. Verify both
    identities and bytes across the copy, and refuse a moving source after a
    bounded retry. The caller owns the temporary workspace.
    """
    sources = tuple(
        database.with_name(database.name + suffix) for suffix in ("", "-wal", "-journal")
    )
    for _ in range(3):
        before = tuple(_identity(source) for source in sources)
        if before[0] is None:
            raise FileNotFoundError("Run repository database does not exist")
        copies = []
        try:
            for source, identity in zip(sources, before, strict=True):
                target = workspace / source.name
                if identity is None:
                    target.unlink(missing_ok=True)
                    continue
                shutil.copyfile(source, target)
                copies.append((source, target))
            if before != tuple(_identity(source) for source in sources):
                continue
            if not all(file_sha256(source) == file_sha256(target) for source, target in copies):
                continue
        except FileNotFoundError:
            continue
        if before == tuple(_identity(source) for source in sources):
            return workspace / database.name
    raise OSError("Run repository changed while opening protected history")

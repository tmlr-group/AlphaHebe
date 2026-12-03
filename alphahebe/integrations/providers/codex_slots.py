"""Host-wide admission leases for independent local Codex bridge processes."""

import fcntl
import json
import os
import stat
import time
from pathlib import Path


class ProposalSlots:
    """Kernel locks bound live proposals; waiting never opens a model allowance."""

    def __init__(self, directory, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("Proposal concurrency must be a positive integer")
        self.root = Path(directory).absolute()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Proposal slots require a private owned directory")
        self.limit = limit
        with self._file("configuration") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            value = file.read()
            if value and json.loads(value) != {"limit": limit}:
                raise ValueError("Existing proposal pool has a different concurrency limit")
            if not value:
                file.write(json.dumps({"limit": limit}))
                file.flush()
                os.fsync(file.fileno())

    def _file(self, name):
        fd = os.open(self.root / name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            os.close(fd)
            raise ValueError("Proposal lease must be a private owned regular file")
        return os.fdopen(fd, "r+")

    def acquire(self, *, timeout, stopped):
        start = time.monotonic()
        while not stopped.is_set():
            for index in range(self.limit):
                file = self._file(f"slot-{index}")
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    file.close()
                    continue
                file.seek(0)
                file.truncate()
                file.write(json.dumps({"pid": os.getpid(), "admitted_at": time.time()}))
                file.flush()
                return file
            if time.monotonic() - start >= timeout:
                raise RuntimeError("Proposal admission queue timed out without model calls")
            stopped.wait(0.05)
        raise RuntimeError("Proposal admission stopped without model calls")

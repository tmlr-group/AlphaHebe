"""Durable content-addressed blob storage."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path


class BlobIntegrityError(RuntimeError):
    """A content-addressed blob is missing, corrupt, or incorrectly named."""


class ContentAddressedBlobStore:
    def __init__(self, root: Path, *, create: bool = True) -> None:
        self.root = root
        if create:
            self.root.mkdir(parents=True, exist_ok=True)

    def write(self, digest: str, content: bytes) -> None:
        target = self.path(digest)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise BlobIntegrityError(f"content-addressed blob {digest} is corrupt")
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".blob-", dir=target.parent)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
            directory = os.open(target.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary.exists():
                temporary.unlink()

    def read(self, digest: str) -> bytes:
        path = self.path(digest)
        try:
            content = path.read_bytes()
        except FileNotFoundError as exc:
            raise BlobIntegrityError(f"content-addressed blob {digest} is missing") from exc
        if hashlib.sha256(content).hexdigest() != digest:
            raise BlobIntegrityError(f"content-addressed blob {digest} is corrupt")
        return content

    def path(self, digest: str) -> Path:
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise BlobIntegrityError("invalid SHA-256 blob digest")
        return self.root / digest[:2] / digest[2:]

    @staticmethod
    def digest_from_ref(artifact_ref: str) -> str:
        prefix = "alphahebe+cas://sha256/"
        if not artifact_ref.startswith(prefix):
            raise BlobIntegrityError(f"unsupported artifact reference {artifact_ref!r}")
        return artifact_ref.removeprefix(prefix)


__all__ = ["BlobIntegrityError", "ContentAddressedBlobStore"]

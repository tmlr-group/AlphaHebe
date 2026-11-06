"""Content-verified local checkpoint bundles, without importing a model library.

The manifest is small enough for the run repository. Weight files remain in an
explicitly retained external directory; exporting the manifest alone does not
back them up. Relocation is permitted only when every file still matches.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from alphahebe.artifacts.payload import ArtifactPayload

_SCHEMA = "alphahebe.model-checkpoint.v1"


@dataclass(frozen=True, slots=True)
class PolicyIdentity:
    """Content identities, not mutable endpoint/model display names."""

    weights_digest: str
    tokenizer_digest: str
    chat_template_digest: str

    def __post_init__(self) -> None:
        for name in ("weights_digest", "tokenizer_digest", "chat_template_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{name} must be a SHA256 digest")


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass(frozen=True, slots=True)
class CheckpointFile:
    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, str)
            or not self.path
            or "\\" in self.path
            or PurePosixPath(self.path).is_absolute()
            or ".." in PurePosixPath(self.path).parts
            or str(PurePosixPath(self.path)) != self.path
            or self.path == "."
        ):
            raise ValueError("checkpoint file path must be a canonical relative POSIX path")
        if type(self.size) is not int or self.size < 0:
            raise ValueError("checkpoint size must be a nonnegative integer")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("checkpoint file sha256 must be a SHA256 digest")


def _bundle_paths(directory: Path):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("checkpoint root must be a real directory")
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("checkpoint bundles must not contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("checkpoint bundles may contain only regular files")
        yield path


def _inventory(directory: Path) -> tuple[CheckpointFile, ...]:
    records = []
    for path in _bundle_paths(directory):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        records.append(
            CheckpointFile(
                path.relative_to(directory).as_posix(), path.stat().st_size, digest.hexdigest()
            )
        )
    if not records:
        raise ValueError("checkpoint bundle must not be empty")
    return tuple(records)


@dataclass(frozen=True, slots=True)
class ModelCheckpoint:
    """A full model bundle; adapter-only and remote mutable model names are unsupported.

    Explicit tokenizer/template file sets define policy identities; all remaining
    files (including architecture and generation config) bind the weights identity.
    The model-specific loader must validate required files and loading semantics.
    """

    directory: str
    format: str
    files: tuple[CheckpointFile, ...]
    tokenizer_files: tuple[str, ...]
    template_files: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.directory, str) or not Path(self.directory).is_absolute():
            raise ValueError("checkpoint directory must be absolute")
        if not isinstance(self.format, str) or not self.format.strip():
            raise ValueError("checkpoint format must be nonempty")
        for name in ("files", "tokenizer_files", "template_files"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or not values:
                raise ValueError(f"{name} must be a nonempty sequence")
            object.__setattr__(self, name, tuple(values))
        if any(not isinstance(item, CheckpointFile) for item in self.files):
            raise TypeError("files must contain CheckpointFile records")
        paths = tuple(item.path for item in self.files)
        if paths != tuple(sorted(set(paths))):
            raise ValueError("checkpoint files must be unique and sorted")
        for names in (self.tokenizer_files, self.template_files):
            if any(not isinstance(name, str) for name in names):
                raise TypeError("checkpoint component paths must be strings")
            if names != tuple(sorted(set(names))) or not set(names) <= set(paths):
                raise ValueError("component files must be unique, sorted and present in bundle")
        if not set(paths) - set(self.tokenizer_files) - set(self.template_files):
            raise ValueError(
                "checkpoint must contain model files in addition to tokenizer/template"
            )

    @classmethod
    def capture(
        cls,
        directory: str | Path,
        *,
        format: str,
        tokenizer_files: tuple[str, ...],
        template_files: tuple[str, ...],
    ) -> ModelCheckpoint:
        root = Path(directory).absolute()
        return cls(str(root), format, _inventory(root), tokenizer_files, template_files)

    @property
    def policy(self) -> PolicyIdentity:
        tokenizer = set(self.tokenizer_files)
        template = set(self.template_files)

        def digest(paths: set[str]) -> str:
            return hashlib.sha256(
                _json([asdict(item) for item in self.files if item.path in paths])
            ).hexdigest()

        return PolicyIdentity(
            digest({item.path for item in self.files} - tokenizer - template),
            digest(tokenizer),
            digest(template),
        )

    def verify(self, directory: str | Path | None = None) -> Path:
        """Rehash *all* load inputs, rejecting missing, changed and additional files.

        Call immediately before and after loading. The caller owns the directory
        lease: this verification is not protection from concurrent hostile writes.
        """
        root = Path(self.directory if directory is None else directory).absolute()
        if _inventory(root) != self.files:
            raise ValueError("checkpoint contents differ from the durable manifest")
        return root

    def resolve_directory(self) -> Path:
        """Resolve a publisher-owned bundle without rereading weight contents.

        The publisher supplies the manifest and retains the immutable directory
        lease. This checks paths, file types and sizes, not content integrity.
        Serving binds the loaded instance to that publication for its lifetime;
        explicit artifact-integrity checks remain available through verify().
        """
        root = Path(self.directory).absolute()
        observed = tuple(
            (path.relative_to(root).as_posix(), path.stat().st_size) for path in _bundle_paths(root)
        )
        if observed != tuple((item.path, item.size) for item in self.files):
            raise ValueError("checkpoint file layout differs from the publication")
        return root

    def to_payload(self) -> ArtifactPayload:
        return ArtifactPayload(
            _json(asdict(self)),
            "model",
            "alphahebe",
            "application/json",
            _SCHEMA,
            "alphahebe.model-checkpoint",
            "1",
        )

    @classmethod
    def from_dict(cls, value: dict) -> ModelCheckpoint:
        value = dict(value)
        value["files"] = tuple(CheckpointFile(**item) for item in value["files"])
        return cls(**value)

    @classmethod
    def from_payload(cls, payload: ArtifactPayload) -> ModelCheckpoint:
        if (
            payload.artifact_kind,
            payload.provider,
            payload.media_type,
            payload.schema_version,
            payload.codec,
            payload.codec_version,
        ) != (
            "model",
            "alphahebe",
            "application/json",
            _SCHEMA,
            "alphahebe.model-checkpoint",
            "1",
        ):
            raise ValueError("unsupported model checkpoint payload")
        return cls.from_dict(json.loads(payload.content))

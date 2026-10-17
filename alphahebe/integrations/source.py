"""Isolated, revision-pinned source-workspace artifact materialization."""

from __future__ import annotations

import ast
import base64
import fnmatch
import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.artifacts import ArtifactPayload

SOURCE_TREE_SCHEMA = "alphahebe.source-tree.v1"
SOURCE_TREE_CODEC = "alphahebe-source-tree-json"
SOURCE_TREE_CODEC_VERSION = "1"
_REVISION = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True, slots=True)
class SourceTree:
    """Complete logical snapshot of one retained Git tree."""

    revision: str
    files: Mapping[str, bytes]
    modes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _REVISION.fullmatch(self.revision):
            raise ValueError("revision must be an exact lowercase Git commit")
        normalized: dict[str, bytes] = {}
        for name, content in self.files.items():
            normalized_name = _safe_relative_path(name)
            if normalized_name in normalized:
                raise ValueError(f"duplicate normalized source path {normalized_name!r}")
            normalized[normalized_name] = bytes(content)
        if self.modes:
            modes = {_safe_relative_path(name): mode for name, mode in self.modes.items()}
            if set(modes) != set(normalized):
                raise ValueError("source modes must describe every file exactly once")
        else:
            modes = dict.fromkeys(normalized, "100644")
        for name, mode in modes.items():
            if mode not in {"100644", "100755"}:
                raise ValueError(f"source file {name!r} has unsupported Git mode {mode!r}")
        object.__setattr__(self, "files", freeze_mapping(normalized))
        object.__setattr__(self, "modes", freeze_mapping(modes))


@dataclass(frozen=True, slots=True)
class SourceSelector:
    """One allowlisted source edit location and operation."""

    path: str
    operation: Literal["replace_string", "replace_file"]
    symbol: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _safe_relative_path(self.path))
        if self.operation == "replace_string":
            if not isinstance(self.symbol, str) or not self.symbol.isidentifier():
                raise ValueError("replace_string requires an identifier symbol")
        elif self.operation == "replace_file":
            if self.symbol is not None:
                raise ValueError("replace_file does not accept a symbol")
        else:
            raise ValueError(f"unsupported source operation {self.operation!r}")


@dataclass(frozen=True, slots=True)
class SourceMutation:
    selector: SourceSelector
    before_digest: str
    replacement: str

    def __post_init__(self) -> None:
        if len(self.before_digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.before_digest
        ):
            raise ValueError("before_digest must be a lowercase SHA-256 digest")
        if not isinstance(self.replacement, str):
            raise TypeError("replacement must be a string")


@dataclass(frozen=True, slots=True)
class SourceMutationPolicy:
    allowed_selectors: frozenset[SourceSelector]
    protected_patterns: tuple[str, ...] = ("tests/**", "evaluator/**", ".git/**")
    secret_patterns: tuple[str, ...] = (
        ".env",
        ".env.*",
        "**/.env",
        "**/.env.*",
        "*.pem",
        "**/*.pem",
        "*.key",
        "**/*.key",
        "id_rsa",
        "**/id_rsa",
    )
    max_files: int = 10_000
    max_total_bytes: int = 100 * 1024 * 1024

    def __post_init__(self) -> None:
        if not self.allowed_selectors:
            raise ValueError("allowed_selectors must not be empty")
        if self.max_files <= 0 or self.max_total_bytes <= 0:
            raise ValueError("source workspace limits must be positive")
        for selector in self.allowed_selectors:
            if _is_protected(selector.path, self.protected_patterns):
                raise ValueError(f"mutable selector {selector.path!r} is protected")
            if _is_protected(selector.path, self.secret_patterns):
                raise ValueError(f"mutable selector {selector.path!r} may contain secrets")


class SourceWorkspaceMaterializer:
    """Read a clean pinned Git tree and apply bounded edits in memory."""

    integration_id = "source.workspace"

    def __init__(self, revision: str, policy: SourceMutationPolicy) -> None:
        if not _REVISION.fullmatch(revision):
            raise ValueError("revision must be an exact lowercase Git commit")
        self._revision = revision
        self._policy = policy

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def policy(self) -> SourceMutationPolicy:
        return self._policy

    def load(self, source: object) -> SourceTree:
        if isinstance(source, SourceTree):
            tree = source
        elif isinstance(source, ArtifactPayload):
            tree = self._load_payload(source)
        elif isinstance(source, (str, Path)):
            tree = self._load_git_tree(Path(source))
        else:
            raise TypeError("source must be a Git workspace, SourceTree, or ArtifactPayload")
        self.validate(tree)
        return tree

    def project(self, tree: SourceTree) -> dict[str, str]:
        projected: dict[str, str] = {}
        for selector in sorted(
            self._policy.allowed_selectors,
            key=lambda item: (item.path, item.operation, item.symbol or ""),
        ):
            content = self._selected_content(tree, selector)
            key = f"{selector.path}:{selector.symbol or selector.operation}"
            projected[key] = content
        return projected

    def materialize(
        self,
        parent: SourceTree,
        proposal: SourceMutation,
        policy: SourceMutationPolicy | None = None,
    ) -> SourceTree:
        selected_policy = policy or self._policy
        if selected_policy != self._policy:
            raise ValueError("source mutation policy does not match the pinned integration")
        if proposal.selector not in selected_policy.allowed_selectors:
            raise PermissionError("source selector is not mutable")
        current = self._selected_content(parent, proposal.selector)
        if hashlib.sha256(current.encode()).hexdigest() != proposal.before_digest:
            raise ValueError("source mutation has a stale preimage")
        files = dict(parent.files)
        if proposal.selector.operation == "replace_file":
            replacement = proposal.replacement
        else:
            replacement = _replace_string_assignment(
                files[proposal.selector.path].decode("utf-8"),
                proposal.selector.symbol or "",
                proposal.replacement,
            )
        files[proposal.selector.path] = replacement.encode()
        candidate = SourceTree(parent.revision, files, parent.modes)
        self.validate(candidate)
        return candidate

    def validate(self, tree: SourceTree) -> None:
        if tree.revision != self._revision:
            raise ValueError("source tree revision does not match the pinned integration")
        if len(tree.files) > self._policy.max_files:
            raise ValueError("source tree exceeds its file limit")
        if sum(len(content) for content in tree.files.values()) > self._policy.max_total_bytes:
            raise ValueError("source tree exceeds its byte limit")
        for path, content in tree.files.items():
            _safe_relative_path(path)
            if _is_protected(path, self._policy.protected_patterns):
                raise ValueError(f"source artifact contains protected path {path!r}")
            if _is_protected(path, self._policy.secret_patterns):
                raise ValueError(f"source artifact contains secret-sensitive path {path!r}")
            if path.endswith(".py"):
                try:
                    ast.parse(content.decode("utf-8"), filename=path)
                except (SyntaxError, UnicodeDecodeError) as exc:
                    raise ValueError(f"invalid Python source {path!r}: {exc}") from exc

    def dump(self, tree: SourceTree) -> ArtifactPayload:
        self.validate(tree)
        manifest = {
            "revision": tree.revision,
            "files": {
                path: base64.b64encode(content).decode("ascii")
                for path, content in sorted(tree.files.items())
            },
            "modes": dict(sorted(tree.modes.items())),
        }
        return ArtifactPayload(
            content=json.dumps(
                manifest,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode(),
            artifact_kind="source",
            provider="git",
            media_type="application/vnd.alphahebe.source-tree+json",
            schema_version=SOURCE_TREE_SCHEMA,
            codec=SOURCE_TREE_CODEC,
            codec_version=SOURCE_TREE_CODEC_VERSION,
            metadata={"revision": tree.revision},
        )

    def export(self, tree: SourceTree, destination: str | Path) -> Path:
        """Write a tree only into a new caller-selected isolated directory."""

        self.validate(tree)
        target = Path(destination).resolve()
        if target.exists():
            raise FileExistsError("source export destination must not already exist")
        self.validate_export_location(target)
        target.mkdir(parents=True)
        for relative, content in tree.files.items():
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            permissions = 0o755 if tree.modes[relative] == "100755" else 0o644
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, permissions)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(content)
        return target

    @staticmethod
    def validate_export_location(destination: str | Path) -> None:
        """Preflight location without creating files or requiring a new directory."""
        worktree = _containing_git_worktree(Path(destination).resolve())
        if worktree is not None:
            raise ValueError(
                f"source export destination must be outside active Git worktree {worktree}"
            )

    def _load_git_tree(self, source: Path) -> SourceTree:
        root = source.resolve()
        if not root.is_dir():
            raise ValueError("source workspace must be a directory")
        revision = _git(root, "rev-parse", "HEAD").strip()
        if revision != self._revision:
            raise ValueError("source workspace is not at the pinned revision")
        if _git(root, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError("source workspace must be clean")
        entries = _git_bytes(root, "ls-tree", "-r", "-z", self._revision).split(b"\0")
        retained: list[tuple[str, str, bytes]] = []
        modes: dict[str, str] = {}
        for raw_entry in entries:
            if not raw_entry:
                continue
            metadata, raw_name = raw_entry.split(b"\t", 1)
            raw_mode, object_type, object_id = metadata.split()
            mode = raw_mode.decode("ascii")
            name = _safe_relative_path(raw_name.decode("utf-8"))
            if _is_protected(name, self._policy.protected_patterns):
                continue
            if _is_protected(name, self._policy.secret_patterns):
                raise ValueError(f"source workspace contains secret-sensitive path {name!r}")
            if mode not in {"100644", "100755"}:
                raise ValueError(f"source file {name!r} has unsupported Git mode {mode!r}")
            if object_type != b"blob":
                raise ValueError(f"source file {name!r} is not a Git blob")
            retained.append((name, mode, object_id))
            modes[name] = mode
        if len(retained) > self._policy.max_files:
            raise ValueError("source tree exceeds its file limit")
        contents = _git_blobs(root, [object_id for _name, _mode, object_id in retained])
        files = {
            name: content
            for (name, _mode, _object_id), content in zip(retained, contents, strict=True)
        }
        return SourceTree(revision, files, modes)

    def _load_payload(self, payload: ArtifactPayload) -> SourceTree:
        expected = (
            payload.artifact_kind == "source"
            and payload.provider == "git"
            and payload.schema_version == SOURCE_TREE_SCHEMA
            and payload.codec == SOURCE_TREE_CODEC
            and payload.codec_version == SOURCE_TREE_CODEC_VERSION
        )
        if not expected:
            raise ValueError("unsupported source-tree payload identity")
        try:
            raw = json.loads(payload.content)
            revision = raw["revision"]
            encoded_files = raw["files"]
            modes = raw["modes"]
            if not isinstance(encoded_files, dict):
                raise TypeError("files must be a mapping")
            if not isinstance(modes, dict):
                raise TypeError("modes must be a mapping")
            files = {
                path: base64.b64decode(content, validate=True)
                for path, content in encoded_files.items()
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid source-tree payload: {exc}") from exc
        return SourceTree(revision, files, modes)

    @staticmethod
    def _selected_content(tree: SourceTree, selector: SourceSelector) -> str:
        try:
            source = tree.files[selector.path].decode("utf-8")
        except KeyError as exc:
            raise ValueError(f"source selector path {selector.path!r} does not exist") from exc
        except UnicodeDecodeError as exc:
            raise ValueError(f"source selector path {selector.path!r} is not UTF-8") from exc
        if selector.operation == "replace_file":
            return source
        return _read_string_assignment(source, selector.symbol or "", selector.path)


def _read_string_assignment(source: str, symbol: str, filename: str) -> str:
    tree = ast.parse(source, filename=filename)
    matches: list[str] = []
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == symbol for target in targets):
            value = node.value
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                raise ValueError(f"source symbol {symbol!r} must be a literal string")
            matches.append(value.value)
    if len(matches) != 1:
        raise ValueError(f"source symbol {symbol!r} must have exactly one top-level assignment")
    return matches[0]


def _replace_string_assignment(source: str, symbol: str, replacement: str) -> str:
    tree = ast.parse(source)
    target: ast.Constant | None = None
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(item, ast.Name) and item.id == symbol for item in targets):
            if target is not None:
                raise ValueError(f"source symbol {symbol!r} is assigned more than once")
            if not isinstance(node.value, ast.Constant) or not isinstance(node.value.value, str):
                raise ValueError(f"source symbol {symbol!r} must be a literal string")
            target = node.value
    if target is None:
        raise ValueError(f"unknown source symbol {symbol!r}")
    encoded = source.encode()
    lines = encoded.splitlines(keepends=True)
    start = _offset(lines, target.lineno, target.col_offset)
    end = _offset(
        lines,
        target.end_lineno or target.lineno,
        target.end_col_offset or target.col_offset,
    )
    return (encoded[:start] + repr(replacement).encode() + encoded[end:]).decode()


def _offset(lines: list[bytes], line: int, column: int) -> int:
    return sum(len(value) for value in lines[: line - 1]) + column


def _safe_relative_path(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("source paths must be non-empty strings")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError(f"unsafe source path {value!r}")
    normalized = path.as_posix()
    if normalized != value:
        raise ValueError(f"source path must be normalized: {value!r}")
    if normalized.startswith(".git/") or normalized == ".git":
        raise ValueError("Git metadata cannot be part of a source artifact")
    return normalized


def _is_protected(path: str, patterns: tuple[str, ...]) -> bool:
    # ``PurePath.match`` does not give ``**`` recursive semantics on every
    # supported Python version (for example, ``tests/**`` can miss
    # ``tests/unit/test_agent.py``).  Match the complete normalized POSIX path
    # instead.  ``fnmatch`` deliberately treats ``*`` as able to cross ``/``;
    # for deny lists that is the safer, fail-closed interpretation.
    return any(
        fnmatch.fnmatchcase(path, pattern)
        or (pattern.startswith("**/") and fnmatch.fnmatchcase(path, pattern[3:]))
        for pattern in patterns
    )


def _git(root: Path, *arguments: str) -> str:
    return _git_bytes(root, *arguments).decode("utf-8")


def _git_bytes(root: Path, *arguments: str) -> bytes:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"could not inspect source Git workspace: {exc}") from exc
    return completed.stdout


def _git_blobs(root: Path, object_ids: list[bytes]) -> list[bytes]:
    """Read exact committed blobs in one bounded ``git cat-file`` process."""

    if not object_ids:
        return []
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "cat-file", "--batch"],
            input=b"".join(object_id + b"\n" for object_id in object_ids),
            check=True,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"could not read source Git blobs: {exc}") from exc

    output = completed.stdout
    offset = 0
    blobs: list[bytes] = []
    try:
        for expected_id in object_ids:
            header_end = output.index(b"\n", offset)
            object_id, object_type, raw_size = output[offset:header_end].split()
            if object_id != expected_id or object_type != b"blob":
                raise ValueError("Git returned an unexpected source object")
            size = int(raw_size)
            content_start = header_end + 1
            content_end = content_start + size
            if output[content_end : content_end + 1] != b"\n":
                raise ValueError("Git returned a malformed source blob")
            blobs.append(output[content_start:content_end])
            offset = content_end + 1
    except (ValueError, IndexError) as exc:
        raise ValueError(f"could not decode source Git blobs: {exc}") from exc
    if offset != len(output):
        raise ValueError("Git returned unexpected trailing source data")
    return blobs


def _containing_git_worktree(path: Path) -> Path | None:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        completed = subprocess.run(
            ["git", "-C", str(probe), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"could not verify source export isolation: {exc}") from exc
    if completed.returncode != 0:
        return None
    root = Path(completed.stdout.strip()).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        return None
    return root


__all__ = [
    "SOURCE_TREE_CODEC",
    "SOURCE_TREE_CODEC_VERSION",
    "SOURCE_TREE_SCHEMA",
    "SourceMutation",
    "SourceMutationPolicy",
    "SourceSelector",
    "SourceTree",
    "SourceWorkspaceMaterializer",
]

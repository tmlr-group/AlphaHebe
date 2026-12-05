"""Versioned, package-owned API references for source proposers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from pathlib import PurePosixPath


@dataclass(frozen=True)
class APIReference:
    target: str
    version: str
    filename: str
    summary: str
    content: str

    def __post_init__(self):
        if not self.content.strip():
            raise ValueError("API reference must not be empty")

    @property
    def document(self):
        return f"api:{self.target}-{self.version}"

    @property
    def sha256(self):
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    @property
    def identity(self):
        return {
            "target": self.target,
            "version": self.version,
            "document": self.document,
            "sha256": self.sha256,
        }


_REFERENCES = {
    "pi_harness": (
        "1.5.0",
        "pi-harness-1.5.0.md",
        "Full Pi harness bundle: prompt, context, tools, control and candidate-local Pi modules.",
    ),
    "pi": (
        "1.5.0",
        "pi-1.5.0.md",
        "Pi extension contract: use pi.on with before_agent_start to return a complete "
        "systemPrompt, and tool_result to append feedback while preserving errors.",
    ),
    "opencode": (
        "1.3.2",
        "opencode-1.3.2.md",
        "OpenCode plugin contract: transform experimental.chat.system in place and "
        "append tool feedback through tool.execute.after.",
    ),
}


@cache
def api_reference(target: str) -> APIReference:
    """Load one exact target reference packaged with this integration."""
    try:
        version, filename, summary = _REFERENCES[target]
    except KeyError as exc:
        raise ValueError(f"No packaged API reference for target {target!r}") from exc
    resource = files("alphahebe.integrations").joinpath("api_docs").joinpath(filename)
    content = resource.read_text(encoding="utf-8")
    return APIReference(target, version, filename, summary, content)


def optional_api_reference(target: str | None):
    if target is None:
        return None
    if not isinstance(target, str) or target not in _REFERENCES:
        raise ValueError(f"No packaged API reference for target {target!r}")
    return api_reference(target)


def api_reference_gate(reference: APIReference | None, proposed_files, read_documents):
    """Return the correction required before an API-bearing source submission."""
    if reference is None:
        return None
    api_files = any(
        PurePosixPath(filename).suffix in {".js", ".ts", ".mjs"} for filename in proposed_files
    )
    if not api_files:
        return None
    if reference.document in read_documents:
        return None
    return (
        f"Read the complete API reference document {reference.document!r} with "
        "read_history before submitting or generating API-bearing source. "
        f"Required version: {reference.version}."
    )

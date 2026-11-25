"""Best-effort redaction of provider error text; not a privacy boundary."""

import re

_SECRET_ASSIGNMENT = re.compile(
    r"""(?i)\b(api[_-]?key|authorization|cookie|password|secret)\b"""
    r"""(["']?\s*[:=]\s*)("[^"\n]*"|'[^'\n]*'|[^\s,;]+)"""
)
_BEARER_TOKEN = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}")
_PROVIDER_TOKEN = re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{12,}\b")
_PRIVATE_PATH = re.compile(
    r"(?<![A-Za-z0-9_])(?:/(?:home|data\d*|tmp|Users|(?:private/)?var/folders|private/tmp)/"
    r"[^\s'\"`]+|[A-Za-z]:\\Users\\[^\s'\"`]+)"
)


def redact_diagnostic_text(text: str) -> str:
    """Apply the conservative text redaction owned by this custom harness."""

    if not isinstance(text, str):
        raise TypeError("diagnostic text must be a string")
    text = _BEARER_TOKEN.sub("Bearer [REDACTED]", text)
    text = _SECRET_ASSIGNMENT.sub(lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]", text)
    text = _PROVIDER_TOKEN.sub("[REDACTED_TOKEN]", text)
    return _PRIVATE_PATH.sub("[REDACTED_PATH]", text)

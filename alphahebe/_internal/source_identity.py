"""Record the executable example sources alongside the installed Hebe identity."""

from hashlib import sha256
from pathlib import Path

from alphahebe._internal.json_file import digest


def experiment_source_digest(directory: Path) -> str:
    return digest(
        {path.name: sha256(path.read_bytes()).hexdigest() for path in directory.glob("*.py")}
    )

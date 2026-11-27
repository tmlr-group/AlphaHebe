"""Exercise trusted wheel provenance in a disposable, isolated installation.

Run with ``python -I`` outside the checkout. This check temporarily changes and
restores Diana's installed entry point and RECORD; never use a shared runtime.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import sys
from pathlib import Path


def main() -> None:
    if not sys.flags.isolated:
        raise RuntimeError("Run this disposable-wheel check with python -I")
    import alphacore
    import alphadiana
    from alphacore.identity import measure_package

    import alphahebe
    from alphahebe.integrations.diana.runtime.provenance import verify_runtime

    identities = {}
    for module in (alphacore, alphadiana, alphahebe):
        measured = measure_package(module, module.__name__)
        if measured["install_kind"] != "wheel" or not measured["record_verified"]:
            raise RuntimeError("Acceptance requires all three packages installed from wheels")
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError("Package loaded from outside the disposable environment")
        identities[module.__name__] = measured["package_sha256"]
    if importlib.util.find_spec("alphaapollo") is not None:
        raise RuntimeError("Independent Hebe acceptance must not install AlphaApollo")
    baseline = verify_runtime()
    if baseline["installation"] != "wheel":
        raise RuntimeError("Diana verification did not use the trusted wheel layout")
    distribution = importlib.metadata.distribution("alphadiana")
    records = [p for p in distribution.files if str(p).endswith(".dist-info/RECORD")]
    if len(records) != 1:
        raise RuntimeError("Expected exactly one Diana distribution RECORD")
    record = Path(distribution.locate_file(records[0]))
    entry = Path(alphadiana.__file__)
    original_code, original_record = entry.read_bytes(), record.read_bytes()
    rejected = []
    try:
        altered = original_code + b"\n# deliberately altered provenance fixture\n"
        entry.write_bytes(altered)
        for repaired_record in (False, True):
            if repaired_record:
                rows = list(csv.reader(io.StringIO(original_record.decode())))
                encoded = base64.urlsafe_b64encode(hashlib.sha256(altered).digest()).decode()
                for row in rows:
                    if Path(distribution.locate_file(row[0])).resolve() == entry.resolve():
                        row[1:] = ["sha256=" + encoded.rstrip("="), str(len(altered))]
                output = io.StringIO(newline="")
                csv.writer(output).writerows(rows)
                record.write_text(output.getvalue())
            try:
                verify_runtime()
            except RuntimeError:
                rejected.append("self-consistent forgery" if repaired_record else "tampered file")
            else:
                raise AssertionError("Altered Diana code was accepted")
    finally:
        entry.write_bytes(original_code)
        record.write_bytes(original_record)
    if verify_runtime() != baseline:
        raise AssertionError("The disposable installation was not restored")
    print(
        json.dumps(
            {
                "package_digests": identities,
                "rejected": rejected,
                "runtime_mode": baseline["mode"],
                "status": "passed",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

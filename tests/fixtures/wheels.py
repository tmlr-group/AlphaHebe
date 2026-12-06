"""Small independently constructed wheel archives for packaging contract tests."""

import base64
import csv
import hashlib
import io
from zipfile import ZipFile


def wheel(path, *, name="example", tamper=False):
    module = name.replace("-", "_")
    members = {
        f"{module}-1.0.dist-info/WHEEL": (
            b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ),
        f"{module}/__init__.py": b"VALUE = 1\n",
        f"{module}-1.0.dist-info/METADATA": (
            f"Metadata-Version: 2.4\nName: {name}\nVersion: 1.0\n".encode()
        ),
    }
    record = f"{module}-1.0.dist-info/RECORD"
    output = io.StringIO()
    writer = csv.writer(output)
    for name, data in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        writer.writerow((name, "sha256=" + digest, str(len(data))))
    writer.writerow((record, "", ""))
    if tamper:
        members[f"{module}/__init__.py"] = b"VALUE = 2\n"
    with ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        archive.writestr(record, output.getvalue())

"""Verify and install an exact coordinated release without granting new approval.

Run this file from an independently pinned full source checkout with Python 3.12
and packaging installed. The manifest digest must come from the release's trusted
announcement. The original manifest, approval and lock are never rewritten.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from email import message_from_bytes
from pathlib import Path, PurePosixPath
from urllib.parse import urldefrag, urlsplit
from zipfile import ZipFile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

PACKAGES = frozenset(
    {"alphacore", "alphacore-cli", "alphacore-serving", "alphadiana", "alphaapollo", "alphahebe"}
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_digest(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("An independently obtained SHA256 is required")
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def wheel_payload(path):
    """Check the complete archive inventory, including every RECORD row."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        files = [name for name in names if not name.endswith("/")]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate wheel archive member")
        if any(
            PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts or "\\" in name
            for name in names
        ):
            raise ValueError("Unsafe wheel archive member")
        records = [name for name in files if name.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            raise ValueError("Wheel requires one RECORD")
        record = records[0]
        rows = list(csv.reader(io.StringIO(archive.read(record).decode("utf-8"))))
        if any(len(row) != 3 for row in rows):
            raise ValueError("Invalid RECORD row")
        if Counter(row[0] for row in rows) != Counter(files):
            raise ValueError("RECORD inventory mismatch")
        payload = {}
        for name, digest, size in rows:
            if name == record:
                if digest or size:
                    raise ValueError("RECORD must not hash itself")
                continue
            data = archive.read(name)
            measured = hashlib.sha256(data).digest()
            encoded = base64.urlsafe_b64encode(measured).rstrip(b"=").decode()
            if digest != "sha256=" + encoded or size != str(len(data)):
                raise ValueError(f"Wheel RECORD mismatch: {name}")
            payload[name] = measured.hex()
        metadata = [name for name in files if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError("Wheel requires one METADATA")
        fields = message_from_bytes(archive.read(metadata[0]))
    return fields, payload


def read_lock(path):
    """Accept explicit unconditional URL/hash rows, never executable pip options."""
    locked = {}
    pending = ""
    for physical in path.read_text().splitlines():
        line = re.split(r"\s+#", physical, maxsplit=1)[0].strip()
        if not line or line.startswith("#"):
            continue
        pending += line.removesuffix("\\").strip() + " "
        if line.endswith("\\"):
            continue
        line, pending = pending.strip(), ""
        match = re.fullmatch(r"(.+?)\s+--hash=sha256:([0-9a-f]{64})", line)
        if match is None or line.startswith("-"):
            raise ValueError("Lock requires explicit URL/hash rows; includes/options are refused")
        requirement = Requirement(match[1])
        name = canonicalize_name(requirement.name)
        url = requirement.url
        if name in locked or not url or requirement.marker or requirement.specifier:
            raise ValueError(f"Duplicate or conditional/non-URL lock entry: {name}")
        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment != "sha256=" + match[2]
        ):
            raise ValueError(f"Lock requires canonical HTTPS URL and matching hash: {name}")
        locked[name] = {"url": url, "sha256": match[2], "extras": sorted(requirement.extras)}
    if pending or not PACKAGES <= locked.keys():
        raise ValueError("Incomplete lock: all six first-party packages are required")
    return locked


def verify(manifest_path, expected_digest, requirements, wheelhouse, approval_path):
    checked_digest(manifest_path, expected_digest)
    manifest = json.loads(manifest_path.read_text())
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != "alphahebe.coordinated-release.v1"
        or manifest.get("status") != "approved_for_publication"
    ):
        raise ValueError("Expected an approved-release manifest, not a pending candidate")
    packages = manifest.get("packages")
    if not isinstance(packages, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("name"), str) for row in packages
    ):
        raise ValueError("Manifest requires named package records")
    if Counter(row["name"] for row in packages) != Counter(PACKAGES):
        raise ValueError("Manifest must contain each of the six packages exactly once")
    locked = read_lock(requirements)
    checked_digest(requirements, manifest.get("runtime_lock_sha256"))
    checked_digest(approval_path, manifest.get("publication_approval_sha256"))
    approval = json.loads(approval_path.read_text())
    if (
        approval.get("schema") != "alphahebe.publication-decision.v1"
        or approval.get("decision") != "approved"
        or approval.get("release_tag") != manifest.get("release_tag")
        or approval.get("sources") != manifest.get("sources")
        or approval.get("diana_approval_sha256") != manifest.get("approval_record_sha256")
    ):
        raise ValueError("Publication decision does not match the release manifest")
    approved = approval.get("packages")
    if not isinstance(approved, list) or any(not isinstance(row, dict) for row in approved):
        raise ValueError("Invalid publication package inventory")
    if Counter(row.get("name") for row in approved) != Counter(PACKAGES):
        raise ValueError("Publication decision requires the same six packages")
    approved = {row["name"]: row for row in approved}
    expected = {}
    for row in packages:
        name = row["name"]
        filename = row.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename or "\\" in filename:
            raise ValueError(f"Unsafe wheel filename: {name}")
        for field in ("filename", "version", "sha256", "url"):
            if row.get(field) != approved[name].get(field):
                raise ValueError(f"Publication package mismatch: {name}/{field}")
        if row.get("url") != locked[name]["url"] or row.get("sha256") != locked[name]["sha256"]:
            raise ValueError(f"Manifest/lock source mismatch: {name}")
        path = wheelhouse / filename
        checked_digest(path, row["sha256"])
        fields, payload = wheel_payload(path)
        if (
            canonicalize_name(fields["Name"]) != name
            or fields["Version"] != row.get("version")
            or fields.get_all("Requires-Dist", []) != row.get("requires_dist")
        ):
            raise ValueError(f"Wheel metadata mismatch: {name}")
        expected[name] = {**row, "files": payload, "local_url": path.resolve().as_uri()}
    return manifest, locked, expected


def verify_installed(python, locked, expected, *, relocated=False):
    """Measure the selected interpreter, not the verifier's own environment."""
    rows = []
    for name, row in locked.items():
        wheel = expected.get(name)
        rows.append(
            {
                "name": name,
                "url": wheel["local_url"] if relocated and wheel else urldefrag(row["url"])[0],
                "sha256": row["sha256"],
                "version": wheel["version"] if wheel else None,
                "files": wheel["files"] if wheel else {},
            }
        )
    code = """
import hashlib, importlib.metadata as md, json, sys
result = {}
for row in json.load(sys.stdin):
    dist = md.distribution(row["name"])
    origin = json.loads(dist.read_text("direct_url.json") or "{}")
    digest = origin.get("archive_info", {}).get("hashes", {}).get("sha256")
    if origin.get("url") != row["url"] or digest != row["sha256"]:
        raise ValueError("Installed URL/hash mismatch: " + row["name"])
    if row["version"] is not None and dist.version != row["version"]:
        raise ValueError("Installed version mismatch: " + row["name"])
    for filename, expected in row["files"].items():
        if hashlib.sha256(dist.locate_file(filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Installed payload mismatch: " + filename)
    result[row["name"]] = {"version": dist.version, "requires": dist.requires or []}
from alphahebe.integrations.diana.runtime.provenance import verify_runtime
identity = verify_runtime()
print(json.dumps({"packages": result, "diana_commit": identity["commit"],
                  "python": list(sys.version_info[:2]), "platform": sys.platform}))
"""
    result = subprocess.run(
        [str(python), "-I", "-c", code],
        input=json.dumps(rows),
        text=True,
        capture_output=True,
        check=True,
    )
    measured = json.loads(result.stdout)
    if measured["python"] != list(sys.version_info[:2]) or measured["platform"] != sys.platform:
        raise ValueError("Verifier and target must use the same Python minor version/platform")
    packages = measured["packages"]
    extras = {name: set(row["extras"]) for name, row in locked.items()}
    changed = True
    while changed:
        changed = False
        for name, package in packages.items():
            for raw in package["requires"]:
                req = Requirement(raw)
                if req.marker and not any(
                    req.marker.evaluate({**default_environment(), "extra": extra})
                    for extra in {"", *extras[name]}
                ):
                    continue
                dependency = canonicalize_name(req.name)
                if dependency not in packages:
                    raise ValueError(f"Incomplete dependency closure: {name} requires {dependency}")
                if req.specifier and packages[dependency]["version"] not in req.specifier:
                    raise ValueError(f"Dependency version mismatch: {name} requires {req}")
                if req.url and req.url != locked[dependency]["url"]:
                    raise ValueError(f"Dependency origin mismatch: {name} requires {req}")
                added = req.extras - extras[dependency]
                extras[dependency].update(added)
                changed = changed or bool(added)
    subprocess.run([str(python), "-m", "pip", "check"], check=True, stdout=sys.stderr)
    return {
        "packages": {name: row["version"] for name, row in packages.items()},
        "dependency_closure_verified": True,
        "diana_commit": measured["diana_commit"],
    }


def install(args):
    manifest, locked, expected = verify(
        args.manifest, args.manifest_sha256, args.requirements, args.wheelhouse, args.approval
    )
    if args.relocated and not args.reference_python:
        raise ValueError("Relocation requires the independently verified final-URL interpreter")
    if args.reference_python and not args.relocated:
        raise ValueError("--reference-python is only used for relocation")
    if args.relocated:
        verify_installed(args.reference_python, locked, expected)
    command = [str(args.python), "-m", "pip", "install", "--require-hashes"]
    with tempfile.TemporaryDirectory(prefix="hebe-release-lock-") as temporary:
        requirements = args.requirements
        if args.relocated:
            requirements = Path(temporary) / "relocated.lock"
            lines = []
            for name, row in locked.items():
                extras = "[" + ",".join(row["extras"]) + "]" if row["extras"] else ""
                url = (
                    expected[name]["local_url"] + "#sha256=" + row["sha256"]
                    if name in expected
                    else row["url"]
                )
                lines.append(f"{name}{extras} @ {url} --hash=sha256:{row['sha256']}")
            requirements.write_text("\n".join(lines) + "\n")
            command.append("--no-deps")
        command.extend(["-r", str(requirements)])
        if args.pip_report:
            command.extend(["--report", str(args.pip_report)])
        # Recheck source bytes after the reference interpreter has been measured.
        verify(
            args.manifest, args.manifest_sha256, args.requirements, args.wheelhouse, args.approval
        )
        subprocess.run(command, check=True, stdout=sys.stderr)
    verify(args.manifest, args.manifest_sha256, args.requirements, args.wheelhouse, args.approval)
    result = verify_installed(args.python, locked, expected, relocated=args.relocated)
    return {
        "status": "verified_installed_release",
        "release_tag": manifest["release_tag"],
        **result,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "install", "installed"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--relocated", action="store_true")
    parser.add_argument("--pip-report", type=Path)
    args = parser.parse_args(argv)
    if args.command in {"install", "installed"} and not args.python:
        parser.error("--python is required for installed verification")
    if args.command == "verify" and (args.relocated or args.reference_python or args.python):
        parser.error("verify does not invoke a target interpreter")
    try:
        if args.command == "install":
            result = install(args)
        else:
            manifest, locked, expected = verify(
                args.manifest,
                args.manifest_sha256,
                args.requirements,
                args.wheelhouse,
                args.approval,
            )
            result = {
                "status": "verified_release_artifacts",
                "release_tag": manifest["release_tag"],
                "first_party_packages": len(expected),
                "locked_inputs": len(locked),
            }
            if args.command == "installed":
                result["status"] = "verified_installed_release"
                result.update(
                    verify_installed(args.python, locked, expected, relocated=args.relocated)
                )
        result["verifier_sha256"] = sha256(Path(__file__))
        result["manifest_sha256"] = args.manifest_sha256
        result["authority"] = "Checks supplied approved artifacts; does not create runtime approval"
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"release verification failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

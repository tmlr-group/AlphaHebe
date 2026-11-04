"""Fetch approved independent wheels from inert OCI carriers or an offline bundle.

Canonical source: AlphaCore/scripts/fetch_artifacts.py. Consumer repositories keep
an exact reviewed copy so bootstrapping never needs another private Git checkout.
Images are transport only: the committed manifest and validator hash authorize
bytes. No container is started, no dependency is installed, and no token is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import types
import uuid
from pathlib import Path

OWNERS = {
    "alphacore": "alphacore",
    "alphacore-cli": "alphacore",
    "alphacore-gui": "alphacore",
    "alphaapollo": "alphaapollo-v3",
    "alphadiana": "alphadiana",
    "alphahebe": "alphahebe",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def regular_bytes(path):
    require(path.is_file() and not path.is_symlink(), f"Expected a regular file: {path}")
    return path.read_bytes()


def load_inputs(manifest_path, registry_path):
    manifest_bytes = regular_bytes(manifest_path)
    manifest = json.loads(manifest_bytes, object_pairs_hook=unique_object)
    registry = json.loads(regular_bytes(registry_path), object_pairs_hook=unique_object)
    require(
        isinstance(registry, dict)
        and set(registry) == {"schema_version", "manifest_sha256", "validator_sha256", "images"}
        and type(registry["schema_version"]) is int
        and registry["schema_version"] == 1,
        "Unsupported artifact registry configuration",
    )
    for field in ("manifest_sha256", "validator_sha256"):
        require(
            isinstance(registry[field], str) and re.fullmatch(r"[a-f0-9]{64}", registry[field]),
            f"Invalid {field}",
        )
    require(sha(manifest_bytes) == registry["manifest_sha256"], "Committed manifest hash mismatch")
    require(
        isinstance(manifest, dict)
        and manifest.get("status") == "approved"
        and isinstance(manifest.get("packages"), dict)
        and set(manifest["packages"]) == set(OWNERS),
        "Select an approved six-package manifest",
    )
    images = registry["images"]
    require(isinstance(images, dict) and set(images) == set(OWNERS.values()), "Wrong image owners")
    for reference in images.values():
        require(
            isinstance(reference, str)
            and re.fullmatch(
                r"[a-z0-9][a-z0-9.-]*(?::[0-9]+)?/[a-z0-9][a-z0-9._/-]*"
                r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]*|@sha256:[a-f0-9]{64})",
                reference,
            ),
            "Use an explicit registry image tag or digest without credentials",
        )
    return manifest_bytes, manifest, registry


def docker(*arguments, allow_missing=False):
    result = subprocess.run(
        ["docker", *arguments], capture_output=True, text=True, timeout=300, check=False
    )
    if (
        allow_missing
        and arguments[0] == "rm"
        and result.returncode == 1
        and result.stderr.strip()
        == f"Error response from daemon: No such container: {arguments[-1]}"
    ):
        return ""
    require(result.returncode == 0, f"docker {arguments[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def retrieve_image(reference, destination):
    """Copy an inert image's payload and always remove this operation's container."""
    docker("pull", "--platform", "linux/amd64", reference)
    image_id = docker("image", "inspect", "--format", "{{.Id}}", reference)
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", image_id), "Invalid resolved image identity")
    name = "alpha-artifact-fetch-" + uuid.uuid4().hex
    container = None
    primary = None
    try:
        container = docker(
            "create", "--name", name, "--platform", "linux/amd64", image_id, "/artifact-only"
        )
        require(re.fullmatch(r"[a-f0-9]{64}", container), "Invalid owned container identity")
        destination.mkdir()
        docker("cp", f"{container}:/alpha/.", str(destination))
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            # The name is known before create: even a lost daemon response or
            # interrupted client can be reclaimed without touching other jobs.
            docker("rm", "-f", "-v", name, allow_missing=container is None)
        except BaseException as cleanup:
            if primary is None:
                raise
            message = f"Owned container cleanup failed for {name}: {cleanup}"
            if hasattr(primary, "add_note"):
                primary.add_note(message)
            else:
                print(message, file=sys.stderr)
    return {
        "reference": reference,
        "image_id": image_id,
        "container_name": name,
        "container_started": False,
        "container_removed": True,
    }


def verified_tool(bundle, manifest_bytes, expected_hash):
    require(regular_bytes(bundle / "manifest.json") == manifest_bytes, "Carrier manifest mismatch")
    path = bundle / "package_combination.py"
    source = regular_bytes(path)
    require(sha(source) == expected_hash, "Combination validator hash mismatch")
    # Compile the verified bytes directly; do not load an adjacent cached .pyc.
    module = types.ModuleType("approved_package_combination")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module, source


def prepare(manifest_path, registry_path, output, packages, candidate=None, bundle=None):
    manifest_path, registry_path = Path(manifest_path), Path(registry_path)
    output = Path(output).absolute()
    require(not output.exists() and not output.is_symlink(), "Output must be a new directory")
    manifest_bytes, manifest, registry = load_inputs(manifest_path, registry_path)
    selected = set(packages)
    require(selected and selected <= set(OWNERS), "Select known first-party packages")
    require(candidate is None or candidate in OWNERS, "Unknown candidate distribution")
    require(candidate not in selected, "Candidate cannot also be a selected released wheel")
    require(output.parent.is_dir(), "Output parent must already exist")
    images = {}
    with tempfile.TemporaryDirectory(prefix="alpha-artifacts-", dir=output.parent) as temporary:
        work = Path(temporary)
        if bundle is not None:
            core = Path(bundle).resolve()
            require(core.is_dir(), "Offline bundle is not a directory")
            sources = {owner: core for owner in set(OWNERS.values())}
        else:
            sources = {}
            for owner in sorted({"alphacore"} | {OWNERS[name] for name in selected}):
                source = work / owner
                images[owner] = retrieve_image(registry["images"][owner], source)
                require(
                    regular_bytes(source / "manifest.json") == manifest_bytes,
                    f"{owner}: carrier manifest differs from the approved combination",
                )
                sources[owner] = source
            core = sources["alphacore"]
        tool, validator = verified_tool(core, manifest_bytes, registry["validator_sha256"])
        # The canonical validator owns complete schema, wheel and RECORD rules.
        checked, _ = tool.read_manifest(manifest_path)
        require(checked == manifest, "Manifest changed during retrieval")
        staged = work / "staged"
        house = staged / "wheels"
        house.mkdir(parents=True)
        (staged / "manifest.json").write_bytes(manifest_bytes)
        (staged / "package_combination.py").write_bytes(validator)
        for name in sorted(selected):
            filename = manifest["packages"][name]["wheel_filename"]
            source_house = sources[OWNERS[name]] / "wheels"
            require(
                source_house.is_dir() and not source_house.is_symlink(), "Invalid wheel directory"
            )
            data = regular_bytes(source_house / filename)
            require(
                sha(data) == manifest["packages"][name]["sha256"], f"{name}: wheel hash mismatch"
            )
            (house / filename).write_bytes(data)
        _, validation = tool.validate(staged / "manifest.json", house, selected=selected)
        # Generate final-location references, never temporary or Mac-specific exports.
        lines = tool.requirements(manifest, output / "wheels", selected=selected).splitlines(True)
        if candidate is not None:
            prefix = candidate + " @ "
            require(
                sum(line.startswith(prefix) for line in lines) == 1, "Missing candidate constraint"
            )
            lines = [line for line in lines if not line.startswith(prefix)]
        (staged / "constraints.txt").write_text("".join(lines))
        report = {
            "status": "prepared",
            "combination_id": manifest["combination_id"],
            "manifest_sha256": sha(manifest_bytes),
            "validator_sha256": sha(validator),
            "selected_packages": sorted(selected),
            "candidate_override": candidate,
            "transport": "offline" if bundle is not None else "registry",
            "images": images,
            "verification": validation,
            "installation_executed": False,
        }
        (staged / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        # An exclusive mkdir owns the destination. Failure never leaves a usable
        # partial bundle and never replaces an existing user directory.
        output.mkdir()
        try:
            for path in staged.iterdir():
                shutil.move(str(path), output / path.name)
        except BaseException:
            shutil.rmtree(output)
            raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--packages", required=True, help="Comma-separated exact provider names")
    parser.add_argument("--candidate", choices=sorted(OWNERS), help="Only for this repository's CI")
    parser.add_argument("--bundle", type=Path, help="Offline bundle; never contacts a registry")
    args = parser.parse_args(argv)
    try:
        report = prepare(
            args.manifest,
            args.registry,
            args.output,
            args.packages.split(","),
            args.candidate,
            args.bundle,
        )
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Artifact preparation failed: {error}\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

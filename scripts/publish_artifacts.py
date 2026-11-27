"""Build this repository's approved wheels and stage an artifact-only image.

This script never fetches source, installs dependencies, logs in, or pushes an
image. Exact wheel hashes bind the output to previously qualified artifacts;
complete wheel/RECORD validation remains owned by package_combination.py.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

OWNER = "release-owner"
REPOSITORIES = {
    "alphacore": "alphacore",
    "alphaapollo-v3": "alphaapollo",
    "alphadiana": "alphadiana",
    "alphahebe": "alphahebe",
}
PACKAGES = {
    "alphacore": ("alphacore", "."),
    "alphacore-cli": ("alphacore", "apps/cli"),
    "alphacore-gui": ("alphacore", "apps/gui"),
    "alphaapollo": ("alphaapollo-v3", "."),
    "alphadiana": ("alphadiana", "."),
    "alphahebe": ("alphahebe", "."),
}
BUILD = {
    "python": "3.13.18",
    "uv": "0.13.7",
    "setuptools": "84.2.1",
    "source_date_epoch": 1700000000,
    "pythonhashseed": 0,
}
VALIDATOR_SHA256 = "4c792dd6ba1c8a9573d7697eee8100d17a97d0315e1a5ef354a705c09d5bbcc0"
BUILDER_PROBE = """
import importlib.metadata as m, json, platform, sys
print(json.dumps({'implementation':platform.python_implementation(),
 'python':platform.python_version(),'isolated':sys.prefix!=sys.base_prefix,
 'packages':{d.metadata['Name'].lower():d.version for d in m.distributions()}}))
"""


class InvalidPublication(ValueError):
    """The inputs do not describe an approved publication for this repository."""


def require(condition, message):
    if not condition:
        raise InvalidPublication(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_selection(path, repository):
    """Check publication inputs, without introducing another wheel validator."""
    require(repository in {f"{OWNER}/{name}" for name in REPOSITORIES}, "Unknown repository")
    manifest = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    require(
        isinstance(manifest, dict)
        and set(manifest) == {"schema_version", "combination_id", "status", "build", "packages"},
        "Unknown or missing manifest fields",
    )
    require(
        type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
        "Unsupported manifest schema",
    )
    require(manifest["status"] == "approved", "Only approved combinations can be published")
    identifier = manifest["combination_id"]
    require(
        isinstance(identifier, str) and re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,127}", identifier),
        "Invalid combination identifier",
    )
    require(
        manifest["build"] == BUILD
        and all(type(manifest["build"][key]) is type(value) for key, value in BUILD.items()),
        "Unsupported reproducible build profile",
    )
    packages = manifest["packages"]
    require(
        isinstance(packages, dict) and set(packages) == set(PACKAGES),
        "The manifest must describe all six first-party packages",
    )
    selected = {}
    for name, (owner, subdirectory) in PACKAGES.items():
        item = packages[name]
        require(
            isinstance(item, dict)
            and set(item) == {"version", "wheel_filename", "sha256", "source"},
            f"{name}: invalid package fields",
        )
        version = item["version"]
        require(
            isinstance(version, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+]*", version),
            f"{name}: invalid version",
        )
        require(
            item["wheel_filename"] == f"{name.replace('-', '_')}-{version}-py3-none-any.whl",
            f"{name}: expected a universal wheel filename",
        )
        require(
            isinstance(item["sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", item["sha256"]),
            f"{name}: invalid wheel SHA256",
        )
        source = item["source"]
        require(
            isinstance(source, dict) and set(source) == {"repository", "revision", "subdirectory"},
            f"{name}: invalid source fields",
        )
        require(
            source["repository"] == f"https://github.com/{OWNER}/{owner}"
            and source["subdirectory"] == subdirectory,
            f"{name}: incorrect source owner",
        )
        require(
            isinstance(source["revision"], str)
            and re.fullmatch(r"[a-f0-9]{40}", source["revision"]),
            f"{name}: use an exact source commit",
        )
        if repository == f"{OWNER}/{owner}":
            selected[name] = item
    return manifest, selected


def verify_builder(record):
    require(
        record["implementation"] == "CPython" and record["python"] == BUILD["python"],
        "The build interpreter must be CPython " + BUILD["python"],
    )
    require(record["isolated"], "Use a separate build virtual environment")
    packages = record["packages"]
    require(set(packages) <= {"pip", "setuptools", "uv"}, "Unexpected build environment packages")
    require(
        all(packages.get(name) == BUILD[name] for name in ("setuptools", "uv")),
        "Install the exact setuptools and uv build pins",
    )


def verify_wheel(path, name, item):
    require(path.name == item["wheel_filename"], f"{name}: incorrect wheel filename")
    require(digest(path.read_bytes()) == item["sha256"], f"{name}: built wheel SHA256 mismatch")
    with zipfile.ZipFile(path) as archive:
        metadata_paths = [
            member for member in archive.namelist() if member.endswith(".dist-info/METADATA")
        ]
        expected = f"{name.replace('-', '_')}-{item['version']}.dist-info/METADATA"
        require(metadata_paths == [expected], f"{name}: incorrect distribution metadata path")
        metadata = BytesParser().parsebytes(archive.read(expected))
    require(
        metadata.get_all("Name") == [name] and metadata.get_all("Version") == [item["version"]],
        f"{name}: incorrect distribution name or version",
    )


def extract_source_archive(archive, directory):
    """Extract the approved Git file tree without version-dependent tar filters.

    The qualified source snapshots contain only directories and regular files.
    Reject links and special files rather than delegating their interpretation
    to older Python versions' unrestricted tar extraction.
    """
    require(not any(directory.iterdir()), "Source extraction directory must be empty")
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        members = stream.getmembers()
        seen = set()
        for member in members:
            path = PurePosixPath(member.name)
            require(
                path.parts
                and not path.is_absolute()
                and ".." not in path.parts
                and "\\" not in member.name
                and path.as_posix() == member.name.rstrip("/")
                and path not in seen,
                "Unsafe or duplicate source archive path",
            )
            require(
                member.isdir() or member.isfile(),
                "Source archive links or special files are unsupported",
            )
            seen.add(path)
        for member in members:
            destination = directory / member.name
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
                destination.chmod(0o755 if member.mode & 0o111 else 0o644)
                os.utime(destination, (member.mtime,) * 2)


def stage(repo, repository, manifest_path, build_python, output):
    manifest_bytes = manifest_path.read_bytes()
    manifest, selected = read_selection(manifest_path, repository)
    require(manifest_path.read_bytes() == manifest_bytes, "Manifest changed during selection")
    require(
        not os.environ.get("GITHUB_REPOSITORY") or os.environ["GITHUB_REPOSITORY"] == repository,
        "Repository differs from workflow owner",
    )
    require(not output.exists() and not output.is_symlink(), "Publication output already exists")
    output.mkdir(parents=True)
    publisher_bytes = Path(__file__).read_bytes()
    report = {"status": "building", "repository": repository, "commands": [], "packages": {}}
    environment = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"):
        environment.pop(key, None)
    environment.update(
        SOURCE_DATE_EPOCH=str(BUILD["source_date_epoch"]),
        PYTHONHASHSEED=str(BUILD["pythonhashseed"]),
        UV_PYTHON_DOWNLOADS="never",
    )

    def save():
        (output / "receipt.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    def run(command, name, *, binary=False):
        command = list(map(str, command))
        log = output / (name + ".log")
        try:
            result = subprocess.run(
                command, cwd=repo, env=environment, capture_output=True, timeout=300
            )
        except subprocess.TimeoutExpired as error:
            log.write_bytes((error.stdout or b"") + (error.stderr or b""))
            report["commands"].append({"command": command, "timeout_seconds": 300, "log": log.name})
            save()
            raise
        log.write_bytes(result.stderr if binary else result.stdout + result.stderr)
        report["commands"].append(
            {
                "command": command,
                "returncode": result.returncode,
                "log": log.name,
                "log_sha256": digest(log.read_bytes()),
            }
        )
        save()
        require(result.returncode == 0, f"{name} failed; see {log}")
        return result.stdout

    try:
        builder = json.loads(run([build_python, "-I", "-c", BUILDER_PROBE], "builder"))
        verify_builder(builder)
        report["builder"] = builder
        report["manifest_sha256"] = digest(manifest_bytes)
        validator = None
        if repository == f"{OWNER}/alphacore":
            validator = (repo / "scripts/package_combination.py").read_bytes()
            require(
                digest(validator) == VALIDATOR_SHA256,
                "Core validation tool changed; review its pin",
            )
        wheels = output / "wheels"
        wheels.mkdir()
        for name, item in selected.items():
            source = item["source"]
            revision = source["revision"]
            commit = run(["git", "-C", repo, "rev-parse", revision + "^{commit}"], name + "-commit")
            require(
                commit.decode().strip() == revision,
                f"{name}: source object is not the exact commit",
            )
            # Archive stdout is binary, and only the local repository is consulted.
            archive = run(["git", "-C", repo, "archive", revision], name + "-archive", binary=True)
            directory = output / (name + "-source")
            directory.mkdir()
            extract_source_archive(archive, directory)
            target = output / (name + "-build")
            run(
                [
                    build_python,
                    "-I",
                    "-m",
                    "uv",
                    "--no-config",
                    "build",
                    "--offline",
                    "--cache-dir",
                    output / "cache",
                    "--python",
                    build_python,
                    "--no-build-isolation",
                    "--wheel",
                    "--no-sources",
                    "--out-dir",
                    target,
                    directory / source["subdirectory"],
                ],
                name + "-build",
            )
            built = list(target.glob("*.whl"))
            require(len(built) == 1, f"{name}: expected exactly one built wheel")
            verify_wheel(built[0], name, item)
            shutil.copyfile(built[0], wheels / item["wheel_filename"])
            report["packages"][name] = {
                "source": source,
                "archive_sha256": digest(archive),
                "wheel_filename": item["wheel_filename"],
                "sha256": item["sha256"],
            }
        require(manifest_path.read_bytes() == manifest_bytes, "Manifest changed during the build")
        require(
            Path(__file__).read_bytes() == publisher_bytes, "Publisher changed during the build"
        )
        context = output / "context"
        alpha = context / "alpha"
        alpha.mkdir(parents=True)
        shutil.copytree(wheels, alpha / "wheels")
        (alpha / "manifest.json").write_bytes(manifest_bytes)
        provenance = {
            "schema_version": 1,
            "repository": repository,
            "combination_id": manifest["combination_id"],
            "manifest_sha256": digest(manifest_bytes),
            "build": BUILD,
            "packages": selected,
            "publisher_sha256": digest(publisher_bytes),
        }
        if validator is not None:
            (alpha / "package_combination.py").write_bytes(validator)
            provenance["validation_tool_sha256"] = VALIDATOR_SHA256
        (alpha / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        (context / "Dockerfile").write_text(
            "FROM scratch\n"
            f'LABEL org.opencontainers.image.source="https://github.com/{repository}"\n'
            'LABEL org.opencontainers.image.description="Approved Alpha wheels; no runtime"\n'
            "COPY alpha/ /alpha/\n"
        )
        files = {}
        for path in sorted(context.rglob("*")):
            path.chmod(0o755 if path.is_dir() else 0o644)
            os.utime(path, (BUILD["source_date_epoch"],) * 2)
            if path.is_file():
                files[path.relative_to(context).as_posix()] = digest(path.read_bytes())
        os.utime(context, (BUILD["source_date_epoch"],) * 2)
        image = f"ghcr.io/{OWNER.lower()}/{REPOSITORIES[repository.split('/')[1]]}-wheels"
        report.update(
            status="staged",
            context="context",
            context_files=files,
            image=f"{image}:{manifest['combination_id']}",
            qualification=(
                "Tag is discovery only; consumers must verify approved byte hashes. "
                "No image has been pushed."
            ),
        )
        save()
        return report
    except BaseException as error:
        report.update(status="failed", error=str(error))
        save()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("docs/validation/package-profiles/canonical-only-0.2/combination.json"),
    )
    parser.add_argument("--build-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = args.manifest if args.manifest.is_absolute() else args.repo / args.manifest
        result = stage(
            args.repo.resolve(),
            args.repository,
            manifest.resolve(),
            args.build_python.absolute(),
            args.output.absolute(),
        )
        print(json.dumps({key: result[key] for key in ("status", "image", "context")}))
        return 0
    except (
        InvalidPublication,
        OSError,
        ValueError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as error:
        print(f"Publication refused: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

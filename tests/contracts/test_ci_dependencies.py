"""Hebe consumes verified artifact subsets and exempts only its own candidate."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
FETCH = ROOT / "scripts/fetch_artifacts.py"
MANIFEST = ROOT / "artifacts/ci-combination.json"
REGISTRY = ROOT / "artifacts/ci-registry.json"
SELECTED = {"alphacore", "alphacore-cli"}


def fetch(bundle, output, *, manifest=MANIFEST):
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(FETCH),
            "--manifest",
            str(manifest),
            "--registry",
            str(REGISTRY),
            "--bundle",
            str(bundle),
            "--output",
            str(output),
            "--packages",
            ",".join(sorted(SELECTED)),
            "--candidate",
            "alphahebe",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": ""},  # Offline preparation must not invoke Docker or Git.
        timeout=30,
    )


def assert_refused(result, output):
    assert result.returncode != 0, result.stdout
    assert not (output / "constraints.txt").exists()
    assert not (output / "receipt.json").exists()


def test_missing_offline_bundle_cannot_produce_installation_constraints(tmp_path):
    output = tmp_path / "output"
    result = fetch(tmp_path / "absent", output)
    assert_refused(result, output)
    assert "Offline bundle is not a directory" in result.stderr


def test_invalid_manifest_cannot_produce_installation_constraints(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"packages": {}}\n')
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    output = tmp_path / "output"
    result = fetch(bundle, output, manifest=manifest)
    assert_refused(result, output)
    assert "Committed manifest hash mismatch" in result.stderr


@pytest.fixture
def artifact_bundle():
    value = os.environ.get("ALPHAHEBE_TEST_ARTIFACT_BUNDLE")
    if not value:
        pytest.skip("Set ALPHAHEBE_TEST_ARTIFACT_BUNDLE to an approved real wheel bundle")
    path = Path(value).resolve()
    assert path.is_dir(), path
    return path


@pytest.fixture
def providers(artifact_bundle, tmp_path):
    output = tmp_path / "providers"
    result = fetch(artifact_bundle, output)
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["status"] == "prepared"
    assert receipt["transport"] == "offline"
    assert receipt["candidate_override"] == "alphahebe"
    assert set(receipt["selected_packages"]) == SELECTED
    assert receipt["installation_executed"] is False
    return output


def constraints(output):
    lines = (output / "constraints.txt").read_text().splitlines()
    return dict(line.split(" @ ", 1) for line in lines if line and not line.startswith("#"))


def test_real_bundle_subset_is_reusable_and_candidate_is_the_only_exemption(providers, tmp_path):
    manifest = json.loads(MANIFEST.read_text())
    assert json.loads((providers / "manifest.json").read_text()) == manifest
    exported = constraints(providers)
    assert set(exported) == set(manifest["packages"]) - {"alphahebe"}
    assert {p.name for p in (providers / "wheels").glob("*.whl")} == {
        manifest["packages"][name]["wheel_filename"] for name in SELECTED
    }
    for name, reference in exported.items():
        url = urlparse(reference)
        assert url.scheme == "file"
        path = Path(unquote(url.path))
        assert path.is_absolute()
        assert url.fragment == "sha256=" + manifest["packages"][name]["sha256"]
        if name in SELECTED:
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == manifest["packages"][name]["sha256"]
            )
        else:
            assert not path.exists()
    second = tmp_path / "second"
    result = fetch(providers, second)
    assert result.returncode == 0, result.stdout + result.stderr
    assert set(constraints(second)) == set(exported)
    assert constraints(second) != exported  # URLs must bind the new destination.
    assert (second / "receipt.json").is_file()


def test_real_selected_wheels_install_and_unselected_provider_is_refused(providers, tmp_path):
    environment = tmp_path / "python"
    subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True, timeout=60)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pip = [
        str(python),
        "-I",
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "install",
        "--no-index",
        "--no-deps",
        "-c",
        str(providers / "constraints.txt"),
    ]
    installed = subprocess.run(
        [*pip, *sorted(SELECTED)], capture_output=True, text=True, timeout=60
    )
    assert installed.returncode == 0, installed.stdout + installed.stderr
    probe = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "import importlib.metadata as m,json; print(json.dumps({"
            "d.metadata['Name']:d.version for d in m.distributions()}))",
        ],
        text=True,
        timeout=15,
    )
    packages = json.loads(probe)
    manifest = json.loads(MANIFEST.read_text())
    for name in SELECTED:
        assert packages[name] == manifest["packages"][name]["version"]
    assert not {"alphahebe", "alphadiana", "alphaapollo", "alphacore-gui"} & set(packages)
    refused = subprocess.run([*pip, "alphadiana"], capture_output=True, text=True, timeout=30)
    assert refused.returncode != 0
    assert ".not-selected" in refused.stdout + refused.stderr
    after = subprocess.check_output(
        [str(python), "-I", "-c", "import importlib.metadata as m; print(m.version('alphacore'))"],
        text=True,
        timeout=15,
    )
    assert after.strip() == packages["alphacore"]


def test_changed_wheel_is_refused_before_constraints_are_exposed(artifact_bundle, tmp_path):
    bundle = tmp_path / "tampered"
    bundle.mkdir()
    for name in ("manifest.json", "package_combination.py"):
        shutil.copyfile(artifact_bundle / name, bundle / name)
    (bundle / "wheels").mkdir()
    manifest = json.loads(MANIFEST.read_text())
    for name in SELECTED:
        filename = manifest["packages"][name]["wheel_filename"]
        shutil.copyfile(artifact_bundle / "wheels" / filename, bundle / "wheels" / filename)
    wheel = bundle / "wheels" / manifest["packages"]["alphacore"]["wheel_filename"]
    with wheel.open("ab") as stream:
        stream.write(b"unapproved bytes")
    output = tmp_path / "output"
    result = fetch(bundle, output)
    assert_refused(result, output)
    assert "alphacore: wheel hash mismatch" in result.stderr


def test_workflow_preserves_test_scopes_and_uses_only_artifact_access():
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {"contents": "read"}
    assert "docker login" not in text and "GHCR_TOKEN" not in text
    expected = {
        "core": "tests/unit tests/contracts tests/integration/acceptance "
        "tests/integration/adapters tests/integration/workflows tests/integration/test_openai.py "
        "tests/integration/test_configuration_search.py",
        "pi-runtime": "tests/integration/pi tests/contracts/skills",
        "diana-integration": "python -m pytest tests -q -rs",
        "optional-methods": "tests/unit/text_opt_methods tests/contracts/text_opt_methods "
        "tests/unit/optimizer tests/unit/control tests/contracts/control tests/integration/adamast",
    }
    assert set(workflow["jobs"]) == set(expected)
    assert workflow["jobs"]["core"]["strategy"]["matrix"]["python"] == ["3.10", "3.12", "3.13"]
    assert "submodule update" not in text
    assert "READ_TOKEN" not in text
    assert "prepare_ci_dependencies" not in text
    for name, job in workflow["jobs"].items():
        steps = job["steps"]
        repositories = [step.get("with", {}).get("repository") for step in steps]
        assert not any(repo and "release-owner/Alpha" in repo for repo in repositories)
        commands = "\n".join(step.get("run", "") for step in steps)
        assert expected[name] in commands
        fetches = [step for step in steps if "scripts/fetch_artifacts.py" in step.get("run", "")]
        assert len(fetches) == 1
        step = fetches[0]
        assert step["env"]["ALPHAHEBE_ARTIFACT_BUNDLE"] == (
            "${{ inputs.artifact_bundle || vars.ALPHAHEBE_ARTIFACT_BUNDLE }}"
        )
        assert "--candidate alphahebe" in step["run"]
        selected = "alphacore,alphacore-cli" + (
            ",alphadiana" if name == "diana-integration" else ""
        )
        assert f"--packages {selected} --candidate" in step["run"]
        assert '--bundle "$ALPHAHEBE_ARTIFACT_BUNDLE"' in step["run"]
        assert "ALPHAHEBE_TEST_ARTIFACT_BUNDLE=" in step["run"]
        installers = [step["run"] for step in steps if "-e '.[" in step.get("run", "")]
        assert len(installers) == 1
        assert '-c "$RUNNER_TEMP/alpha-providers/constraints.txt"' in installers[0]
    diana = "\n".join(
        step.get("run", "") for step in workflow["jobs"]["diana-integration"]["steps"]
    )
    assert "verify_runtime()['installation'] == 'wheel'" in diana
    assert "assert importlib.util.find_spec('alphaapollo') is None" in diana


def provider_steps():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    return [
        step
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if "scripts/fetch_artifacts.py" in step.get("run", "")
    ]


@pytest.mark.parametrize("bundle", ["", "relative/path", "/missing-approved-alpha-bundle"])
def test_actual_ci_provider_steps_refuse_missing_bundle_before_commands(tmp_path, bundle):
    for index, step in enumerate(provider_steps()):
        environment_file = tmp_path / f"env-{index}"
        result = subprocess.run(
            ["/bin/bash", "--noprofile", "--norc", "-c", step["run"]],
            cwd=ROOT,
            env={
                "PATH": "",  # No Python, Docker or Git can mask the preflight refusal.
                "ALPHAHEBE_ARTIFACT_BUNDLE": bundle,
                "RUNNER_TEMP": str(tmp_path),
                "GITHUB_ENV": str(environment_file),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 2, result.stdout + result.stderr
        assert "offline artifact bundle" in result.stderr
        assert "command not found" not in result.stderr
        assert not environment_file.exists()
        assert not (tmp_path / "alpha-providers").exists()


def test_ci_fetch_step_uses_real_offline_verification_without_registry(artifact_bundle, tmp_path):
    binaries = tmp_path / "bin"
    binaries.mkdir()
    (binaries / "python").symlink_to(sys.executable)
    environment_file = tmp_path / "environment"
    result = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-c", provider_steps()[0]["run"]],
        cwd=ROOT,
        env={
            "PATH": str(binaries),  # Only the existing Python; no Docker or Git available.
            "ALPHAHEBE_ARTIFACT_BUNDLE": str(artifact_bundle),
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_ENV": str(environment_file),
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "alpha-providers"
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["transport"] == "offline"
    assert set(receipt["selected_packages"]) == SELECTED
    assert receipt["candidate_override"] == "alphahebe"
    assert environment_file.read_text().strip() == f"ALPHAHEBE_TEST_ARTIFACT_BUNDLE={output}"


def test_registry_publication_requires_explicit_manual_opt_in():
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish-artifacts.yml").read_text())
    # PyYAML's YAML 1.1 loader parses the GitHub Actions key "on" as True.
    triggers = workflow[True]
    toggle = triggers["workflow_dispatch"]["inputs"]["publish_registry"]
    assert toggle["type"] == "boolean" and toggle["default"] is False
    job = workflow["jobs"]["publish"]
    assert job["if"] == "github.ref == 'refs/heads/main'"
    steps = job["steps"]
    registry_steps = [
        step
        for step in steps
        if any(
            command in step.get("run", "")
            for command in ("docker build", "docker login", "docker push")
        )
    ]
    assert len(registry_steps) == 3
    for step in registry_steps:
        assert step["if"] == "github.event_name == 'workflow_dispatch' && inputs.publish_registry"
    build = next(step for step in steps if "scripts/publish_artifacts.py" in step.get("run", ""))
    assert "if" not in build

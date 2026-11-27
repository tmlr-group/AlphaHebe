"""Independent implementation admission retains optional-provider boundaries."""

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import pytest

from alphahebe.runs import provenance


def test_base_identity_does_not_query_optional_metadata_or_import_providers():
    code = """
import importlib.abc
import importlib.metadata
import json
import sys

class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'alphadiana', 'alphaapollo', 'torch', 'transformers'}:
            raise AssertionError('optional provider imported: ' + fullname)
        if fullname.startswith('alphahebe.integrations.diana'):
            raise AssertionError('Diana integration imported: ' + fullname)

sys.meta_path.insert(0, Forbid())
original = importlib.metadata.version
queried = []
def base_only(name):
    queried.append(name)
    if name not in {'alphahebe', 'alphacore', 'pyyaml'}:
        raise importlib.metadata.PackageNotFoundError(name)
    return original(name)
importlib.metadata.version = base_only
from alphahebe.backends.verl.runtime import provenance
result = provenance.implementation_identity()
assert result['dependencies'] == {'pyyaml': original('pyyaml')}
assert result['package'] == 'alphahebe' and result['core']['package'] == 'alphacore'
assert len(result['code_digest']) == 64
assert set(queried) <= {'alphahebe', 'alphacore', 'pyyaml'}
print(json.dumps(result))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["version"] == version("alphahebe")


def test_evaluation_identity_keeps_its_existing_shape_and_dependency_requirements(monkeypatch):
    from alphahebe.integrations.diana.runtime import provenance as diana

    baseline = provenance.implementation_identity()
    queried = []

    def evaluation_version(name):
        queried.append(name)
        return f"evaluation-{name}"

    monkeypatch.setattr(diana, "version", evaluation_version)
    evaluation = diana.implementation_identity()
    assert set(evaluation) == {
        "package",
        "version",
        "code_digest",
        "core",
        "python",
        "dependencies",
    }
    assert {key: value for key, value in evaluation.items() if key != "dependencies"} == {
        key: value for key, value in baseline.items() if key != "dependencies"
    }
    assert queried == ["openai", "httpx", "datasets", "scipy", "pyyaml"]
    assert evaluation["dependencies"] == {name: f"evaluation-{name}" for name in queried}

    def absent_scipy(name):
        if name == "scipy":
            raise PackageNotFoundError(name)
        return evaluation_version(name)

    monkeypatch.setattr(diana, "version", absent_scipy)
    with pytest.raises(PackageNotFoundError):
        diana.implementation_identity()
    assert provenance.implementation_identity() == baseline

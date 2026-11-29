"""Fixed workflow relocation preserves binding identity and supported old paths."""

import hashlib
import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import alphahebe
from alphahebe._internal.bindings import factory_identity


@pytest.mark.parametrize(
    "leaf", ["classification", "config", "model", "runtime", "task", "workflow"]
)
def test_fixed_modules_have_their_canonical_source_owner(leaf):
    group = "tasks." if leaf in {"classification", "model", "workflow"} else ""
    module = importlib.import_module("alphahebe.workflows.fixed." + group + leaf)
    assert (
        Path(module.__file__)
        .as_posix()
        .endswith("workflows/fixed/" + group.replace(".", "/") + leaf + ".py")
    )


@pytest.mark.parametrize("leaf", ["diana", "pi_native_program"])
def test_optional_fixed_modules_have_their_canonical_source_owner(leaf):
    pytest.importorskip("alphadiana")
    module = importlib.import_module("alphahebe.workflows.fixed.tasks." + leaf)
    assert Path(module.__file__).as_posix().endswith("workflows/fixed/tasks/" + leaf + ".py")


@pytest.mark.parametrize(
    ("leaf", "name"),
    [("config", "load_pipeline_config"), ("runtime", "run_pipeline"), ("task", "factory_identity")],
)
def test_factory_identity_is_independent_of_import_state(leaf, name):
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]);\n"
            + """
import hashlib, importlib
from pathlib import Path
from alphahebe._internal.bindings import factory_identity
leaf, name = sys.argv[2:]
reference = 'alphahebe.workflows.fixed.' + leaf + ':' + name
assert 'alphahebe.workflows.fixed.' + leaf not in sys.modules
before = factory_identity(reference)
module = importlib.import_module('alphahebe.workflows.fixed.' + leaf)
after = factory_identity(reference)
assert before == after, (before, after)
assert before['reference'] == reference
assert before['sha256'] == hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
canonical = factory_identity('alphahebe.workflows.fixed.' + leaf + ':' + name)
assert canonical['sha256'] == before['sha256']
""",
            root,
            leaf,
            name,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_fixed_classes_have_canonical_pickle_identity():
    from alphahebe.workflows.fixed.config import PipelineConfigError
    from alphahebe.workflows.fixed.task import WorkflowTask

    assert pickle.loads(b"calphahebe.workflows.fixed.task\nWorkflowTask\n.") is WorkflowTask
    assert (
        pickle.loads(b"calphahebe.workflows.fixed.config\nPipelineConfigError\n.")
        is PipelineConfigError
    )


def test_external_binding_source_change_remains_visible(tmp_path, monkeypatch):
    source = tmp_path / "external_factory.py"
    source.write_text("def create(): return 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    reference = "external_factory:create"
    cold = factory_identity(reference)
    importlib.import_module("external_factory")
    try:
        assert factory_identity(reference) == cold
        source.write_text("def create(): return 2\n")
        changed = factory_identity(reference)
        assert changed["reference"] == reference
        assert changed["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert changed != cold
    finally:
        sys.modules.pop("external_factory", None)


def test_unlisted_pipeline_module_does_not_gain_an_alias():
    with pytest.raises(ValueError, match="inspectable Python source"):
        factory_identity("alphahebe.pipeline.config:load_pipeline_config")


def test_implementation_digest_keeps_the_whole_framework_scope():
    from alphahebe._internal.json_file import digest
    from alphahebe.workflows.fixed.runtime import _implementation_digest

    root = Path(alphahebe.__file__).resolve().parent
    records = {
        path.relative_to(root).as_posix(): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".py", ".json"} and "node_modules" not in path.parts
    }
    assert "artifacts/configuration.py" in records
    assert _implementation_digest() == digest(records)


def test_pi_target_identity_does_not_import_fixed_workflows_or_diana():
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]);\n"
            + """
import importlib.abc
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'alphadiana', 'alphaapollo', 'torch'} or fullname.startswith(
            ('alphahebe.workflows.fixed', 'alphahebe.workflows')
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.integrations.pi.target_identity import pi_source_model_identity
assert callable(pi_source_model_identity)
""",
            root,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

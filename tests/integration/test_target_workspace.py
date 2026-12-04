"""Constructed exposure-boundary fixtures; no live target execution."""

import pytest

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.bindings.target_workspace import TargetWorkspace


def scope(**kwargs):
    return TargetWorkspace(
        "a" * 40,
        kwargs.get("mutable", ("workflow.py",)),
        kwargs.get("read_only", ("main.py", "contract.md")),
        "main.py",
    )


def tree():
    return SourceTree(
        "a" * 40,
        {
            "workflow.py": b"def run(x): return x\n",
            "main.py": b"from workflow import run\n",
            "contract.md": b"Return the input unchanged.",
            ".env": b"MUST_NOT_EXPOSE=secret",
            "evaluator/gold.json": b"[42]",
        },
    )


def test_scope_excludes_unlisted_files_and_preserves_fixed_sources():
    config = scope()
    seed = config.snapshot(tree())
    assert set(seed.files) == {"workflow.py", "main.py", "contract.md"}
    assert set(config.context(seed)) == {"main.py", "contract.md"}
    adapter = config.adapter()
    assert set(adapter.files(seed)) == {"workflow.py"}
    candidate = adapter.rebuild(seed, {"workflow.py": "def run(x): return x + 1\n"})
    assert candidate.files["main.py"] == seed.files["main.py"]
    with pytest.raises(CandidateValidationError, match="exact allowlisted"):
        adapter.rebuild(seed, {"workflow.py": "", "main.py": ""})


@pytest.mark.parametrize("path", [".env", "evaluator/gold.json", "../secret", "/secret"])
def test_reference_exposure_rejects_sensitive_paths(path):
    with pytest.raises(ValueError):
        scope(read_only=("main.py", path))


def test_execution_receives_only_declared_python_and_public_input():
    class Capture:
        def run(self, files, **kwargs):
            assert set(files) == {"main.py", "workflow.py"}
            assert kwargs == {
                "entrypoint": "main.py",
                "function": "run",
                "public_input": {"x": 1},
                "owner": None,
            }
            return "executed"

    assert scope().execute(Capture(), tree(), public_input={"x": 1}) == "executed"


def test_workspace_fails_before_runtime_for_missing_or_overlapping_paths():
    with pytest.raises(ValueError, match="disjoint"):
        scope(read_only=("workflow.py", "main.py"))
    with pytest.raises(ValueError, match="missing"):
        scope().snapshot(SourceTree("a" * 40, {"main.py": b""}))


def test_candidate_validator_applies_to_seed_and_new_artifact_before_execution():
    from dataclasses import replace

    calls = []

    def validate(candidate):
        calls.append(candidate)
        if b"forbidden" in candidate.files["workflow.py"]:
            raise ValueError("Invalid candidate contract")

    workspace = replace(scope(), candidate_validator=validate)
    seed = workspace.snapshot(tree())
    assert len(calls) == 1
    with pytest.raises(CandidateValidationError, match="contract"):
        workspace.adapter().rebuild(seed, {"workflow.py": "forbidden"})
    assert len(calls) == 2

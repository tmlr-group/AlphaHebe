"""Published Diana validates materialized baseline target configurations."""

import os
from pathlib import Path

import pytest
import yaml

from alphahebe.workflows.baselines.config import (
    AlgorithmSpec,
    BaselineSpec,
    BenchmarkSpec,
    load_target,
)
from alphahebe.workflows.baselines.dispatch import _legacy_from_unified
from alphahebe.workflows.baselines.runner import _agent_material
from alphahebe.workflows.baselines.unified import compile_config


@pytest.mark.parametrize("method", ["gepa", "textgrad", "skillopt", "meta_harness", "aflow"])
def test_native_template_target_reaches_public_provider_validator(tmp_path, method):
    native = pytest.importorskip("alphadiana.harness.native")
    root = Path(__file__).resolve().parents[4]
    value = yaml.safe_load(
        (root / "tests/fixtures/legacy_examples/method_templates" / f"{method}.yaml").read_text()
    )
    # Historical templates retain their original bytes. Bind the current method
    # artifact while checking the same target/runtime options from that template.
    if method == "skillopt":
        value["artifact"] = {"kind": "skill", "skill": {"name": "solver", "instructions": ""}}
    elif method == "aflow":
        value["artifact"] = {"kind": "workflow", "workflow": {"draft_guidance": "", "steps": []}}
    process_root = tmp_path / "private-process-root"
    process_root.mkdir(mode=0o700)
    os.chmod(process_root, 0o700)
    executable = tmp_path / "pi-fixture"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o700)
    # Materialize only deployment paths; use every target option from the template.
    value["target"]["config"]["pi_bin"] = str(executable)
    value["target"]["config"]["process_root"] = str(process_root)
    plan = compile_config(value, base_dir=root / "tests/fixtures/legacy_examples/method_templates")
    harness, model = load_target(_legacy_from_unified(plan))
    material = _agent_material(
        BaselineSpec(harness, model, BenchmarkSpec("ale_bench"), AlgorithmSpec("none"))
    )
    native.validate_config(material["config"], harness=material["name"])
    assert material["config"]["pi_bin"] == str(executable)
    assert material["config"]["runtime"] == "process"
    assert list(process_root.iterdir()) == []

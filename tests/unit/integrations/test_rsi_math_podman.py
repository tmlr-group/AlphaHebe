import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "rsi_math_podman", Path(__file__).resolve().parents[3] / "scripts/runtime/rsi_math_podman.py"
)
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)


def test_scopes_resource_safety_to_pi_create_only():
    original = ["create", "--name", "diana-pi-fixture", "--network", "none", "image"]
    assert wrapper.scoped_arguments(original) == [
        "create",
        "--init",
        "--pids-limit=1024",
        *original[1:],
    ]
    assert wrapper.scoped_arguments(["start", "diana-pi-fixture"]) == ["start", "diana-pi-fixture"]
    assert wrapper.scoped_arguments(["create", "--name", "other", "image"]) == [
        "create",
        "--name",
        "other",
        "image",
    ]
    assert wrapper.scoped_arguments(
        ["create", "--name=diana-pi-x", "--pids-limit", "2048", "image"]
    ) == ["create", "--init", "--pids-limit=1024", "--name=diana-pi-x", "image"]


def test_refuses_unexpected_existing_pi_resource_settings():
    for argument in ("--init", "--pids-limit=512"):
        with pytest.raises(ValueError):
            wrapper.scoped_arguments(["create", "--name", "diana-pi-x", argument, "image"])

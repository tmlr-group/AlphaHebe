import ast
import json
import os
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.harnesses.container_source import DockerSourceRunner


class Capture:
    identity = {"fixture": True}

    def run(self, source, **kwargs):
        self.source, self.kwargs = source, kwargs
        return SimpleNamespace(value="untrusted")


def test_source_and_input_are_encoded_not_executed_on_host():
    backend = Capture()
    runner = DockerSourceRunner(backend)
    result = runner.run(
        {"main.py": "raise AssertionError('must not run on host')"},
        entrypoint="main.py",
        function="solve",
        public_input={"q": "public"},
    )
    tree = ast.parse(backend.source)
    request = json.loads(ast.literal_eval(tree.body[0].value))
    assert request["input"] == {"q": "public"}
    assert request["files"]["main.py"].startswith("raise AssertionError")
    assert backend.kwargs["function"] == "invoke"
    assert result.value == "untrusted"


@pytest.mark.parametrize("name", ["../x.py", "/x.py", "a/../x.py", "./x.py", "x.js", "a\\x.py"])
def test_unsafe_paths_rejected_before_dispatch(name):
    backend = Capture()
    with pytest.raises(ValueError):
        DockerSourceRunner(backend).run(
            {name: "x=1"}, entrypoint=name, function="solve", public_input={}
        )
    assert not hasattr(backend, "source")


def test_real_container_executes_changed_workflow_and_tool_modules():
    image = os.environ.get("ALPHAHEBE_SOURCE_TEST_IMAGE")
    if not image:
        pytest.skip("Requires explicit local immutable container image")
    from alphahebe.integrations.diana.runtime.container_program import (
        ContainerProgramConfig,
        DockerPythonRunner,
    )

    backend = DockerPythonRunner(
        ContainerProgramConfig(
            image,
            timeout_seconds=10,
            docker=os.environ.get("ALPHAHEBE_SOURCE_TEST_DOCKER", "docker"),
            docker_host=os.environ.get("ALPHAHEBE_SOURCE_TEST_DOCKER_HOST"),
        )
    )
    backend.preflight()
    runner = DockerSourceRunner(backend)
    files = {
        "main.py": "from workflow import run\ndef solve(x):\n    return run(x)\n",
        "workflow.py": "from tool import step\ndef run(x):\n    return step(x)\n",
        "tool.py": "def step(x):\n    return x + 1\n",
    }
    first = runner.run(files, entrypoint="main.py", function="solve", public_input=3)
    assert first.candidate_error is None and first.value == 4
    files["workflow.py"] = "from tool import step\ndef run(x):\n    return step(step(x))\n"
    files["tool.py"] = "def step(x):\n    return x * 2\n"
    second = runner.run(files, entrypoint="main.py", function="solve", public_input=3)
    assert second.candidate_error is None and second.value == 12
    assert first.container_id != second.container_id
    files["tool.py"] = "raise RuntimeError('candidate failure')\n"
    failed = runner.run(files, entrypoint="main.py", function="solve", public_input=3)
    assert failed.candidate_error and failed.value is None

"""Multi-module Python harness execution through the bounded container runner.

The input is public executor data, never a scorer answer. Results and optional
traces are untrusted; the caller's external evaluator owns scoring. This is one
runtime adapter, not a restriction on AlphaHebe's artifact/backend contracts.
"""

import hashlib
import json
from pathlib import PurePosixPath

from alphahebe.integrations.diana.runtime.container_program import DockerPythonRunner

_BOOTSTRAP = """
import importlib.util
import json
from pathlib import Path
import sys

def invoke():
    request = json.loads(REQUEST)
    root = Path('/tmp/harness')
    root.mkdir()
    for name, text in request['files'].items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location('target_harness', root / request['entrypoint'])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, request['function'])(request['input'])
"""


class DockerSourceRunner:
    """Run a declared source tree without mounting or executing it on the host."""

    def __init__(self, runner: DockerPythonRunner):
        self.runner = runner

    @property
    def identity(self):
        return {
            "schema": "alphahebe.container-source.v1",
            "runtime": self.runner.identity,
            "bootstrap_sha256": hashlib.sha256(_BOOTSTRAP.encode()).hexdigest(),
        }

    def run(self, files, *, entrypoint, function, public_input, owner=None):
        if not isinstance(files, dict) or not files:
            raise ValueError("Source tree must be a nonempty text mapping")
        for name, text in files.items():
            if (
                not isinstance(name, str)
                or not name
                or "\\" in name
                or PurePosixPath(name).is_absolute()
                or ".." in PurePosixPath(name).parts
                or str(PurePosixPath(name)) != name
                or not name.endswith(".py")
                or not isinstance(text, str)
            ):
                raise ValueError("Source tree requires normalized relative Python file paths")
        if entrypoint not in files or not isinstance(function, str) or not function.isidentifier():
            raise ValueError("Declare an existing entrypoint and function identifier")
        payload = json.dumps(
            {"files": files, "entrypoint": entrypoint, "function": function, "input": public_input},
            allow_nan=False,
        )
        # repr creates a literal; candidate contents are not interpolated as code.
        return self.runner.run(
            "REQUEST = " + repr(payload) + "\n" + _BOOTSTRAP, function="invoke", owner=owner
        )

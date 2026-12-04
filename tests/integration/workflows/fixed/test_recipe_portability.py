"""Offline portability of declarative recipes; no account or model calls.

The adapter-wiring case constructs asset/runtime boundaries only to inspect
resolved configuration. It is not an execution, isolation or benchmark result.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from alphahebe.workflows.fixed.config import (
    PipelineConfigError,
    load_pipeline_config,
    parse_pipeline_config,
)


def source_recipe():
    return {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "portable-source", "output": "results/运行 结果"},
        "models": {
            "optimizer": {
                "provider": "openai-codex",
                "model": "gpt-6-luna",
                "node": "runtime tools/node 执行器",
                "sdk_path": "runtime tools/Pi 库/node_modules/@earendil-works/pi-coding-agent",
                "codex_auth_file": "credentials/登录 state.json",
                "thinking_level": "medium",
                "http_proxy": "http://127.0.0.1:18081",
            },
            "target": {
                "provider": "openai-codex",
                "model": "gpt-6-luna",
                "backend": "pi",
                "options": {
                    "node": "target tools/node 执行器",
                    "sdk_path": "target tools/Pi 库/node_modules/@earendil-works/pi-coding-agent",
                    "codex_auth_file": "credentials/target 登录.json",
                    "thinking_level": "medium",
                    "http_proxy": "http://127.0.0.1:18082",
                    "timeout_seconds": 240,
                    "isolate_process_group": False,
                    "require_tool_call": False,
                },
            },
        },
        "task": {
            "adapter": "pi-native-program",
            "objective": "Offline configuration portability, not a benchmark run.",
            "options": {"catalog": "assets/公开 catalog.json", "benchmark": "portable-fixture"},
        },
        "candidate": {
            "kind": "source",
            "options": {
                "workspace": "../source workspace/源码",
                "revision": "a" * 40,
                "mutable_files": ["main.mjs", "workflow.mjs"],
            },
        },
        "execution": {
            "workers": 1,
            "repeats": 1,
            "timeout_seconds": 1800,
            "options": {
                "max_concurrent": 1,
                "task_retries": 0,
                "harness": {"entrypoint": "main.mjs", "timeout_seconds": 240},
                "native": {"python": "native tools/python 执行器", "timeout_seconds": 600},
            },
        },
        "search": {"method": "meta-harness", "iterations": 1, "max_trials": 4},
        "acceptance": {"promotion": "independent", "options": {}},
    }


@pytest.fixture
def directories(tmp_path, monkeypatch):
    home = tmp_path / "另一位 用户 HOME"
    cwd = tmp_path / "unrelated 工作目录"
    recipes = tmp_path / "recipes with spaces 配置"
    temporary = tmp_path / "temporary files 临时"
    for directory in (home, cwd, recipes, temporary):
        directory.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HTTPS_PROXY", "http://ambient-proxy.invalid:9")
    monkeypatch.setenv("UNRELATED_TOKEN", "synthetic-secret-not-a-recipe-input")
    monkeypatch.chdir(cwd)
    return SimpleNamespace(home=home, cwd=cwd, recipes=recipes, temporary=temporary)


def save_recipe(directory, data):
    path = directory / "source recipe 实验.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_both_codex_roles_resolve_explicit_paths_from_yaml_not_cwd_or_home(directories):
    data = source_recipe()
    path = save_recipe(directories.recipes, data)
    config = load_pipeline_config(path)
    optimizer = config.optimizer_config
    target = config.models["target"]["options"]
    base = directories.recipes
    assert config.base_dir == base
    assert optimizer.node == str(base / data["models"]["optimizer"]["node"])
    assert optimizer.sdk_path == base / data["models"]["optimizer"]["sdk_path"]
    assert optimizer.codex_auth_file == base / data["models"]["optimizer"]["codex_auth_file"]
    for name in ("node", "sdk_path", "codex_auth_file"):
        assert target[name] == str(base / data["models"]["target"]["options"][name])
    assert optimizer.http_proxy == "http://127.0.0.1:18081"
    assert target["http_proxy"] == "http://127.0.0.1:18082"
    assert optimizer.thinking_level == target["thinking_level"] == "medium"
    assert config.run["output"] == str(base / data["run"]["output"])
    # Generic compilation intentionally preserves opaque adapter options. The
    # owning native adapter resolves them later, using the same config.base_dir.
    assert config.task["options"]["catalog"] == data["task"]["options"]["catalog"]
    assert config.candidate["options"]["workspace"] == data["candidate"]["options"]["workspace"]
    assert config.execution["options"]["native"]["python"] == "native tools/python 执行器"
    rendered = json.dumps(config.identity, ensure_ascii=False)
    assert "synthetic-secret-not-a-recipe-input" not in rendered
    assert "ambient-proxy.invalid" not in rendered
    assert not Path(config.run["output"]).exists()
    assert not optimizer.codex_auth_file.exists()
    assert not optimizer.sdk_path.exists()


def test_installed_base_cli_compiles_without_optional_runtimes_or_credentials(directories):
    if os.name != "posix":
        pytest.skip("This HOME-based portability check covers POSIX hosts")
    data = source_recipe()
    data["models"]["optimizer"]["codex_auth_file"] = "~/.codex/auth.json"
    data["models"]["target"]["options"]["codex_auth_file"] = "~/.codex/auth.json"
    path = save_recipe(directories.recipes, data)
    script = """
import importlib.abc
import importlib.metadata
import json
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

blocked = {'alphadiana', 'alphaapollo', 'torch', 'psutil', 'numpy', 'scipy'}
class NoRuntimeExtras(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Optional runtime imported during compile: ' + fullname)
sys.meta_path.insert(0, NoRuntimeExtras())
import alphahebe
distribution = importlib.metadata.distribution('alphahebe')
assert distribution.metadata['Name'] == 'alphahebe', 'Registered distribution required'
origin = Path(alphahebe.__file__).resolve()
installed_origin = Path(distribution.locate_file('alphahebe/__init__.py')).resolve()
if origin != installed_origin:
    direct = json.loads(distribution.read_text('direct_url.json') or '{}')
    assert direct.get('dir_info', {}).get('editable') is True, 'Unregistered source import'
    url = urlsplit(direct['url'])
    assert url.scheme == 'file' and url.netloc in {'', 'localhost'}
    source = Path(unquote(url.path)).resolve()
    assert origin == source / 'alphahebe/__init__.py', 'Import differs from editable registration'
cwd = Path.cwd().resolve()
assert sys.flags.isolated and '' not in sys.path
assert all(Path(entry).resolve() != cwd for entry in sys.path), 'CWD import fallback'
assert not origin.is_relative_to(cwd), 'Package imported from unrelated working directory'
from alphahebe.integrations.pi import PiOptimizerSession
def no_effect(*args, **kwargs):
    raise AssertionError('Configuration compilation attempted a runtime effect')
for method in ('preflight', '_credential', '_sdk_path', '_node_path', 'run', 'run_durable'):
    setattr(PiOptimizerSession, method, no_effect)
subprocess.Popen = no_effect
socket.socket.connect = no_effect
socket.socket.connect_ex = no_effect
socket.create_connection = no_effect
recipe = sys.argv[1]
sys.argv = ['alphacore_cli.improvement.pipeline', recipe, '--validate']
from alphacore_cli.improvement.pipeline import main
main()
assert not any(name.split('.')[0] in blocked for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(path)],
        cwd=directories.cwd,
        env={
            "HOME": str(directories.home),
            "TMPDIR": str(directories.temporary),
            "PATH": os.defpath,
            "LANG": "en_US.UTF-8",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    identity = json.loads(completed.stdout)
    compiled = identity["configuration"]
    expected_auth = str(directories.home / ".codex/auth.json")
    assert identity["base_dir"] == str(directories.recipes)
    assert compiled["models"]["optimizer"]["codex_auth_file"] == expected_auth
    assert compiled["models"]["target"]["options"]["codex_auth_file"] == expected_auth
    assert not (directories.home / ".codex").exists()
    assert not (directories.recipes / data["run"]["output"]).exists()
    assert not (directories.recipes / "assets").exists()
    assert not (directories.recipes / "runtime tools").exists()
    assert not (directories.recipes.parent / "source workspace").exists()


def test_native_adapter_resolves_its_deferred_paths_with_constructed_boundaries(
    directories, monkeypatch
):
    pytest.importorskip("psutil")
    pytest.importorskip("alphadiana.benchmarks.base")
    from alphahebe.workflows.fixed.tasks import pi_native_program as native

    data = source_recipe()
    path = save_recipe(directories.recipes, data)
    catalog = directories.recipes / data["task"]["options"]["catalog"]
    catalog.parent.mkdir()
    catalog.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tasks": [
                    {
                        "id": "portable-fixture",
                        "source_repository": "upstream source/原始代码",
                        "seed_file": "upstream source/seed.py",
                        "evaluator_file": "upstream source/evaluator.py",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    # NativeProgramConfig checks that this configured path is executable. This
    # inert fixture must never run: NativePythonRunner is replaced below.
    native_python = directories.recipes / "native tools/python 执行器"
    native_python.parent.mkdir()
    native_python.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
    native_python.chmod(0o700)
    checked_tasks, preflights, captured = [], [], {}
    monkeypatch.setattr(
        native, "validate_native_task", lambda task, authority: checked_tasks.append(task)
    )
    monkeypatch.setattr(
        native,
        "NativePythonRunner",
        lambda config: SimpleNamespace(
            preflight=lambda: {"schema": "CONSTRUCTED-no-execution"}, close=lambda: None
        ),
    )

    class NoSourceExecution:
        def __init__(self, target, config):
            self.target = target

        def preflight(self):
            preflights.append(self.target)

    monkeypatch.setattr(native, "PiSourceTargetRunner", NoSourceExecution)
    monkeypatch.setattr(native, "_context", lambda *args: "CONSTRUCTED public contract")
    monkeypatch.setattr(
        native,
        "EvoXNativeBenchmark",
        lambda: SimpleNamespace(
            load_tasks=lambda settings: [
                SimpleNamespace(task_id="public-task", problem="CONSTRUCTED public task")
            ]
        ),
    )

    def capture(expanded, context):
        captured.update(config=expanded, context=context)
        return SimpleNamespace(identity={})

    monkeypatch.setattr(native, "create_diana_task", capture)
    config = load_pipeline_config(path)
    native.create_pi_native_program_task(config, {"resume": False, "initializing": True})
    expanded = captured["config"]
    setup = expanded.candidate["options"]["setup"]["kwargs"]
    assert setup["workspace"] == str(
        (directories.recipes / data["candidate"]["options"]["workspace"]).resolve()
    )
    assert len(preflights) == 1
    assert preflights[0].node == config.models["target"]["options"]["node"]
    train = expanded.task["options"]["splits"]["train"]["public-task"]
    evaluation = train["envelope"]["configuration"]
    assert evaluation["scorer_config"]["native"]["python"] == str(
        directories.recipes / "native tools/python 执行器"
    )
    assert checked_tasks
    for task in checked_tasks:
        assert task["source_repository"] == str(catalog.parent / "upstream source/原始代码")
        assert task["seed_file"] == str(catalog.parent / "upstream source/seed.py")
        assert task["evaluator_file"] == str(catalog.parent / "upstream source/evaluator.py")
    assert not Path(config.run["output"]).exists()


@pytest.mark.parametrize(
    "location",
    [
        ("models", "optimizer"),
        ("models", "target", "options"),
        ("task", "options"),
        ("candidate", "options"),
        ("execution", "options"),
    ],
)
def test_codex_recipe_accepts_references_not_inline_secret_values(directories, location):
    data = source_recipe()
    destination = data
    for key in location:
        destination = destination[key]
    destination["access_token"] = "synthetic-inline-secret-never-serialize"
    with pytest.raises(PipelineConfigError, match="credential value") as caught:
        parse_pipeline_config(data, base_dir=directories.recipes)
    assert "synthetic-inline-secret-never-serialize" not in str(caught.value)
    assert not (directories.recipes / "results").exists()


@pytest.mark.parametrize("role", ["optimizer", "target"])
def test_codex_proxy_origin_cannot_embed_credentials(directories, role):
    data = source_recipe()
    settings = data["models"][role]
    if role == "target":
        settings = settings["options"]
    settings["http_proxy"] = "http://user:synthetic-proxy-secret@127.0.0.1:18081"
    with pytest.raises(PipelineConfigError, match="credentials") as caught:
        parse_pipeline_config(data, base_dir=directories.recipes)
    assert "synthetic-proxy-secret" not in str(caught.value)

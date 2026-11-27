"""Megatron owners preserve one implementation, registry and installed resource set."""

import json
import pickle
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

import alphahebe

NEW = "alphahebe.backends.megatron"


def isolated(code, *args):
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    return subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]);\n" + code,
            root,
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_cold_megatron_contracts_need_no_training_or_business_providers():
    isolated("""
import importlib, importlib.abc, sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'torch', 'verl', 'ray', 'megatron', 'transformers', 'alphadiana', 'alphaapollo'
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
for root in ('alphahebe.backends.megatron',):
    for leaf in ('', '.base', '.adapters', '.archs', '.tokenizers', '.datasets', '.main_pretrain'):
        importlib.import_module(root + leaf)
from alphahebe.backends.megatron.main_pretrain import PRETRAINING_API_VERSION
assert PRETRAINING_API_VERSION == 1
""")


def test_component_registries_use_canonical_factories_without_retired_modules():
    pytest.importorskip("torch")
    isolated("""
import importlib
for package, registry in [
    ('archs', 'ARCHS'), ('converters', 'CONVERTERS'), ('datasets', 'DATASETS'),
    ('forward', 'FORWARD'), ('tokenizers', 'TOKENIZERS')
]:
    owner = importlib.import_module('alphahebe.backends.megatron.' + package)
    factories = getattr(owner, registry)._factories
    assert factories
    for factory in factories.values():
        assert factory.__module__.startswith('alphahebe.backends.megatron.')
        source = importlib.import_module(factory.__module__)
        assert getattr(source, factory.__name__) is factory
from alphahebe.backends.megatron.archs import ARCHS
assert set(ARCHS.names()) == {'gpt', 'bert', 'causal_mlp'}
assert not any(n.startswith('alphahebe.integrations.megatron') for n in sys.modules)
""")


def test_canonical_pickle_and_custom_selector_resolve_the_canonical_class():
    from alphahebe.backends.megatron.archs import get_model_builder
    from alphahebe.backends.megatron.archs.gpt import GPTArch
    from alphahebe.backends.megatron.base import Registry

    assert pickle.loads(b"calphahebe.backends.megatron.archs.gpt\nGPTArch\n.") is GPTArch
    assert pickle.loads(b"calphahebe.backends.megatron.base.registry\nRegistry\n.") is Registry
    canonical = get_model_builder("custom:alphahebe.backends.megatron.archs.gpt:GPTArch")
    assert type(canonical) is GPTArch
    assert type(pickle.loads(pickle.dumps(canonical))) is GPTArch


@pytest.mark.parametrize(
    ("component", "module", "class_name"),
    [
        ("architecture", "architectures.example_custom", "ExampleCustomArch"),
        ("architecture", "architectures.myarch", "MyArch"),
        ("converter", "converters.example_custom", "ExampleCustomConverter"),
    ],
)
def test_source_examples_use_explicit_custom_selectors_without_registering(
    component, module, class_name
):
    if component == "converter":
        pytest.importorskip("torch")
    isolated(
        """
import importlib, importlib.abc

component, module, class_name, example_root = sys.argv[2:]
# Examples are source inputs copied beside the tests, not installed package data.
sys.path.append(example_root)
class ForbidNativeRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {'megatron', 'verl', 'ray', 'transformers', 'alphadiana', 'alphaapollo'}
        if component == 'architecture':
            blocked.add('torch')
        if fullname.split('.')[0] in blocked:
            raise AssertionError(fullname)
sys.meta_path.insert(0, ForbidNativeRuntime())

if component == 'architecture':
    from alphahebe.backends.megatron.archs import ARCHS as registry, get_model_builder as select
else:
    from alphahebe.backends.megatron.converters import CONVERTERS as registry
    from alphahebe.backends.megatron.converters import get_converter as select

before = dict(registry._factories)
module = 'tests.fixtures.legacy_examples.model_opt_methods.megatron.' + module
example_class = getattr(importlib.import_module(module), class_name)
selector = 'custom:' + module + ':' + class_name
first, second = select(selector), select(selector)
assert type(first) is type(second) is example_class
assert first is not second
assert registry._factories == before
assert example_class.name not in registry.names()
assert example_class.__module__ == module
""",
        component,
        module,
        class_name,
        str(Path(__file__).resolve().parents[2]),
    )


def test_documented_templates_are_canonical_packaged_resources():
    new = files(NEW).joinpath("converters/examples")
    for name in ("qwen2_config.json", "qwen2_mapping.json"):
        assert json.loads(new.joinpath(name).read_text())
    modeling = files(NEW).joinpath("converters/hf_models/modeling_causal_mlp.py")
    source = modeling.read_text()
    assert "class CausalMLPForCausalLM" in source
    assert "class CausalMLPConfig" in source
    compile(source, str(modeling), "exec")


@pytest.mark.parametrize("module", [NEW + ".converters.mapping_cli"])
def test_mapping_commands_remain_thin_core_cli_clients(module):
    pytest.importorskip("torch")
    result = isolated(
        "import runpy; sys.argv = [sys.argv[2], '--help']; "
        "runpy.run_module(sys.argv[0], run_name='__main__')",
        module,
    )
    assert all(option in result.stdout for option in ("--mcore", "--out", "--mapping", "--config"))
    assert "already registered" not in result.stderr
    assert "found in sys.modules" not in result.stderr

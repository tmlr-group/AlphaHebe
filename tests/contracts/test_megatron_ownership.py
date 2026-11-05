"""Megatron owners preserve one implementation, registry and installed resource set."""

import json
import pickle
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

import alphahebe

OLD = "alphahebe.integrations.megatron"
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
for root in ('alphahebe.backends.megatron', 'alphahebe.integrations.megatron'):
    for leaf in ('', '.base', '.adapters', '.archs', '.tokenizers', '.datasets', '.main_pretrain'):
        importlib.import_module(root + leaf)
from alphahebe.backends.megatron.main_pretrain import PRETRAINING_API_VERSION
assert PRETRAINING_API_VERSION == 1
""")


@pytest.mark.parametrize("first", [OLD, NEW])
def test_import_order_never_registers_a_second_component_factory(first):
    pytest.importorskip("torch")
    isolated(
        """
import importlib
old, new = 'alphahebe.integrations.megatron', 'alphahebe.backends.megatron'
first = sys.argv[2]
second = new if first == old else old
for package, registry in [
    ('archs', 'ARCHS'), ('converters', 'CONVERTERS'), ('datasets', 'DATASETS'),
    ('forward', 'FORWARD'), ('tokenizers', 'TOKENIZERS')
]:
    before = importlib.import_module(first + '.' + package)
    factories = dict(getattr(before, registry)._factories)
    after = importlib.import_module(second + '.' + package)
    assert getattr(before, registry) is getattr(after, registry)
    assert factories == getattr(after, registry)._factories
    for name in before.__all__:
        assert getattr(before, name) is getattr(after, name)
for leaf in [
    'archs.gpt', 'archs.bert', 'archs.causal_mlp', 'archs.myarch', 'archs.example_custom',
    'base.registry', 'datasets.mock', 'forward.masked_diffusion', 'converters.mapping',
    'converters.causal_mlp', 'main_pretrain'
]:
    assert importlib.import_module(old + '.' + leaf) is importlib.import_module(new + '.' + leaf)
from alphahebe.backends.megatron.archs import ARCHS
assert set(ARCHS.names()) == {'gpt', 'bert', 'causal_mlp', 'example_custom', 'myarch'}
""",
        first,
    )


def test_historical_pickle_and_custom_selector_resolve_the_canonical_class():
    from alphahebe.backends.megatron.archs import get_model_builder
    from alphahebe.backends.megatron.archs.gpt import GPTArch
    from alphahebe.backends.megatron.base import Registry

    assert pickle.loads(b"calphahebe.integrations.megatron.archs.gpt\nGPTArch\n.") is GPTArch
    assert pickle.loads(b"calphahebe.integrations.megatron.base.registry\nRegistry\n.") is Registry
    historical = get_model_builder("custom:alphahebe.integrations.megatron.archs.gpt:GPTArch")
    canonical = get_model_builder("custom:alphahebe.backends.megatron.archs.gpt:GPTArch")
    assert type(historical) is type(canonical) is GPTArch
    assert type(pickle.loads(pickle.dumps(historical))) is GPTArch


def test_documented_historical_templates_match_canonical_packaged_resources():
    old = files(OLD).joinpath("converters/examples")
    new = files(NEW).joinpath("converters/examples")
    for name in ("qwen2_config.json", "qwen2_mapping.json"):
        assert old.joinpath(name).read_bytes() == new.joinpath(name).read_bytes()
        assert json.loads(new.joinpath(name).read_text())
    modeling = files(NEW).joinpath("converters/hf_models/modeling_causal_mlp.py")
    source = modeling.read_text()
    assert "class CausalMLPForCausalLM" in source
    assert "class CausalMLPConfig" in source
    compile(source, str(modeling), "exec")


@pytest.mark.parametrize(
    "module", [OLD + ".converters.mapping_cli", NEW + ".converters.mapping_cli"]
)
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

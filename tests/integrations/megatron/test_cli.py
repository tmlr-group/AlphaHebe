"""Real isolated CLI introspection without native engines or checkpoints."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytest.importorskip("torch")


@pytest.mark.parametrize(
    "invocation",
    [
        ["-m", "alphahebe.integrations.megatron.converters.mapping_cli"],
        [
            "-c",
            "from alphahebe.integrations.megatron.converters.mapping import _main; _main()",
        ],
    ],
)
def test_mapping_cli_resolves_one_registered_implementation(invocation):
    result = subprocess.run(
        [
            sys.executable,
            *invocation,
            "--help",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert all(option in result.stdout for option in ("--mcore", "--out", "--mapping", "--config"))
    assert "already registered" not in result.stderr
    assert "found in sys.modules" not in result.stderr


def test_parity_cli_requires_the_actual_decoder_checkpoint_and_dimensions():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.megatron.converters.parity_check",
            "--skip-causal-mlp",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, result.stderr
    assert "decoder parity requires explicit --decoder-ckpt" in result.stderr
    assert "--num-layers" in result.stderr

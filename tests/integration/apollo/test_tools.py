"""Apollo tools remain optional, measured and task-scoped for fixed Pi runs."""

import json
import sys
from types import SimpleNamespace

import pytest

from alphahebe.integrations.apollo import tools


@pytest.fixture
def measured(monkeypatch):
    packages = {
        "alphaapollo": {"verified": True, "version": "0.3.0", "sha256": "a" * 64},
        "alphacore": {"verified": True, "version": "0.1.5", "sha256": "b" * 64},
    }
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout=json.dumps(packages))

    monkeypatch.setattr(tools.subprocess, "run", run)
    return packages, calls


def test_measured_provider_yields_bounded_workspace_session(measured, tmp_path):
    packages, calls = measured
    provider = tools.ApolloPiTools({"python": sys.executable, "package_sha256": "a" * 64})
    session = provider.session(tmp_path)
    assert calls[0][:3] == [sys.executable, "-I", "-c"]
    assert session["server"]["cwd"] == str(tmp_path)
    assert session["max_calls"] == 16
    assert session["allow_candidate_extensions"] is False
    assert provider.identity["packages"] == packages
    receipt = {
        "status": "closed",
        "client_ready": True,
        "tool_ids": list(tools.TOOL_IDS),
        "max_calls": 16,
        "actual_calls": 4,
    }
    provider.check_receipt({"mcp_tool_session": receipt})
    receipt["status"] = "failed"
    with pytest.raises(RuntimeError, match="receipt"):
        provider.check_receipt({"mcp_tool_session": receipt})


@pytest.mark.parametrize(
    "field,value",
    [("verified", False), ("version", "other"), ("version", "4.0.0.dev0"), ("sha256", "c" * 64)],
)
def test_unexpected_or_unverified_apollo_is_rejected(measured, field, value):
    packages, _ = measured
    packages["alphaapollo"][field] = value
    with pytest.raises(ValueError, match="approved wheel bytes"):
        tools.ApolloPiTools({"python": sys.executable, "package_sha256": "a" * 64})

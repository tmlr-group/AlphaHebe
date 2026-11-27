from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from alphahebe._internal.json_file import canonical
from examples.text_opt_methods.harness_optimization.skydiscover import apollo_pi as apollo
from examples.text_opt_methods.harness_optimization.skydiscover.rounds import _solve


def test_apollo_pi_records_provider_and_declares_only_public_budgeted_tools(monkeypatch, tmp_path):
    data = {
        "alphaapollo": {"verified": True, "version": "4.0.0.dev0", "sha256": "a" * 64},
        "alphacore": {"verified": True, "version": "0.1.4", "sha256": "c" * 64},
    }
    candidate = tmp_path / "python"
    candidate.touch()
    candidate.chmod(0o700)
    calls = []

    def measure(argv, **kwargs):
        calls.append(argv)
        assert kwargs["check"] is True
        return SimpleNamespace(stdout=canonical(data).decode())

    monkeypatch.setattr(apollo.subprocess, "run", measure)
    cfg = {"python": str(candidate), "package_sha256": "a" * 64}
    toolset = apollo.ApolloPiTools(cfg)
    assert calls[0][:3] == [str(candidate), "-I", "-c"]
    assert toolset.identity["revision"] == apollo.APOLLO_REVISION
    session = toolset.session(tmp_path)
    assert session["tool_ids"] == list(apollo.TOOL_IDS)
    assert session["max_calls"] == 16
    assert session["allow_candidate_extensions"] is True
    assert session["server"]["cwd"] == str(tmp_path)
    assert (
        session["server"]["args"][session["server"]["args"].index("--max-tool-calls") + 1] == "16"
    )

    with pytest.raises(ValueError, match="approved wheel bytes"):
        apollo.ApolloPiTools(cfg | {"package_sha256": "b" * 64})


def test_apollo_pi_solver_preserves_task_grants_and_requires_host_receipt():
    from alphadiana.harness.base import AgentResponse

    @dataclass
    class Task:
        problem: str
        metadata: dict

    @dataclass
    class Agent:
        actual_calls: int

        def solve(self, task):
            assert task.metadata == {
                "execution_id": "trial",
                "mcp_tool_grants": list(apollo.TOOL_IDS),
            }
            return AgentResponse(
                answer="```python\nprint(1)\n```",
                response_json={"tool_budget": {"max_tool_calls": 16}},
                metadata={
                    "mcp_tool_session": {
                        "status": "closed",
                        "client_ready": True,
                        "max_calls": 16,
                        "actual_calls": self.actual_calls,
                        "tool_ids": list(apollo.TOOL_IDS),
                    }
                },
            )

    tools = SimpleNamespace(
        identity={"tool_ids": apollo.TOOL_IDS},
        check_receipt=apollo.ApolloPiTools.check_receipt,
    )
    args = (Task("problem", {}), "problem", "seed", None, "trial")
    options = {"retry_solver_output": True, "apollo_tools": tools}
    assert _solve(Agent(16), *args, **options)["source"] == "print(1)"
    with pytest.raises(RuntimeError, match="Apollo MCP session receipt"):
        _solve(Agent(17), *args, **options)

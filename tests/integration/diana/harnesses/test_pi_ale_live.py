"""Opt-in official ALE-Bench Docker acceptance with deterministic optimizer decisions."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from tests.fixtures.strategy import choice_id


@pytest.mark.skipif(
    os.environ.get("ALPHAHEBE_ALE_LIVE") != "1",
    reason="Official ALE-Bench Docker run is opt-in",
)
def test_auto_method_switch_reaches_official_public_and_private_judges(tmp_path):
    path = Path(__file__).resolve().parents[4] / "examples/integrations/pi_ale_bench.py"
    spec = importlib.util.spec_from_file_location("pi_ale_live_example", path)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    class DeterministicSession:
        identity = {"backend": "constructed-live-acceptance", "version": 1}

        def run(self, _prompt, *, system_prompt, skills, tools, on_event):
            assert "select_strategy" in system_prompt
            assert {skill.name for skill in skills} == {"gepa", "meta-harness", "diagnose"}
            api = {tool.name: tool.handler for tool in tools}
            baseline = api["evaluate_candidate"]({"candidate_id": "baseline"})
            assert baseline["examples"][0]["judge_result"] != "ACCEPTED"
            for method, code in (
                ("gepa", "int main() { return 1; }\n"),
                ("meta-harness", "int main() { return 2; }\n"),
            ):
                selected = api["select_strategy"](
                    {
                        "strategy_id": choice_id(method),
                        "reason": "Exercise an independent measured branch",
                    }
                )
                assert selected["active_strategy_id"] == choice_id(method)
                diagnosis = api["record_diagnosis"](
                    {
                        "candidate_id": "baseline",
                        "evidence_ids": baseline["evidence_ids"],
                        "finding": "The official public judge did not accept the baseline.",
                        "hypothesis": "A different source may alter the public verdict.",
                        "proposed_change": "Change the sole allowed C++ source file.",
                        "validation_plan": "Rerun all public seeds with the same official judge.",
                    }
                )
                proposal = api["propose_candidate"](
                    {
                        "parent_id": "baseline",
                        "files": {"candidate.cpp": code},
                        "rationale": "Verify the candidate source actually reaches ALE-Bench.",
                        "diagnosis_id": diagnosis["diagnosis_id"],
                    }
                )
                feedback = api["evaluate_candidate"]({"candidate_id": proposal["candidate_id"]})
                assert feedback["artifact_digest"] != baseline["artifact_digest"]
                assert feedback["examples"][0]["judge_result"] != "ACCEPTED"
            state = api["read_state"]({})
            assert [row["strategy_id"] for row in state["strategy_history"]] == [
                choice_id(name)
                for name in [
                    "gepa",
                    "meta-harness",
                ]
            ]
            assert state["budget"]["trials_used"] == 3
            assert (
                api["finish"](
                    {"candidate_id": "baseline", "reason": "No public improvement was measured."}
                )["status"]
                == "search_complete"
            )
            on_event({"kind": "constructed_live_acceptance_completed"})
            return OptimizerSessionResult("done", {}, (), self.identity)

    seed = tmp_path / "seed.cpp"
    seed.write_text("int main() { return 0; }\n")
    summary = example.run(
        SimpleNamespace(
            method="auto",
            problem_id="ahc027",
            language="cpp20",
            seed_source=seed,
            output=tmp_path / "run",
            iterations=2,
            evaluation_timeout=7200,
            agent_timeout=600,
        ),
        session=DeterministicSession(),
    )
    assert summary["trial_count"] == 3
    assert summary["search_evaluation_count"] == 3
    assert summary["promotion_evaluation_count"] == 1
    assert summary["search_mode"] == "public"
    assert summary["promotion_mode"] == "private"

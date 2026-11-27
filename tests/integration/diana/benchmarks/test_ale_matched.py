"""The matched entry point pays for a five-round solve once per version."""

import json
from pathlib import Path

import pytest

from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal
from examples.text_opt_methods.harness_optimization.ale import matched as ale_matched

RECIPE = (
    Path(__file__).resolve().parents[4]
    / "examples/text_opt_methods/harness_optimization/ale/ale_matched.json"
)


class Reflection:
    def __init__(self):
        self.count = 0

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        assert "PRIVATE-ONLY" not in json.dumps(messages)
        assert timeout_s is None
        self.count += 1
        return MessageLLMResult(
            json.dumps({"prompt": f"revision-{self.count}"}),
            f"request-{self.count}",
            {"physical_attempts": 1},
        )


class Proposer:
    identity = {"test": "pi-proposer"}

    def propose(self, request):
        assert "PRIVATE-ONLY" not in repr(request)
        candidate = f"export default function ext() {{ /* candidate {request.iteration} */ }}"
        return CodeProposal("baseline", {ale_matched.ENTRY: candidate}, "change the hook", {})


@pytest.mark.parametrize("missing_candidate", [False, True])
def test_real_gepa_reuses_full_five_round_measurement(tmp_path, missing_candidate):
    pytest.importorskip("gepa.optimize_anything")
    reflection = Reflection()
    result, invocations = run_arm(tmp_path, "gepa", reflection, missing_candidate=missing_candidate)
    assert reflection.count == 2
    assert [prompt for prompt, _, _ in invocations] == ["original", "revision-1", "revision-2"]
    assert result["measurement_requests"] > result["solver_measurements"]
    if missing_candidate:
        assert result["measurements"][1]["search_reward"] is None
    assert_matched_result(result, tmp_path)


def test_meta_harness_uses_same_solver_budget_and_public_selection(tmp_path):
    result, invocations = run_arm(tmp_path, "meta_harness", Proposer(), missing_candidate=True)
    assert [prompt for prompt, _, _ in invocations] == ["original"] * 3
    assert invocations[0][1] is None
    assert "candidate 1" in invocations[1][1]
    assert "candidate 2" in invocations[2][1]
    assert result["measurements"][1]["search_reward"] is None
    assert_matched_result(result, tmp_path)


def test_full_measurement_budget_rejects_new_candidates_and_reuses_receipts(tmp_path, monkeypatch):
    def exercise_budget(prompt, measurements, _proposer, _objective):
        first = measurements.read(prompt, "first extension")
        measurements.read(prompt, "second extension")

        with pytest.raises(RuntimeError, match="only baseline and two candidates"):
            measurements.read(prompt, "unadmitted extension")

        assert measurements.read(prompt, "first extension") == first
        return {}

    monkeypatch.setattr(ale_matched, "_meta_search", exercise_budget)
    result, invocations = run_arm(tmp_path, "meta_harness", Proposer(), missing_candidate=False)

    assert [extension for _, extension, _ in invocations] == [
        None,
        "first extension",
        "second extension",
    ]
    paths = ["measurement-00", "measurement-01", "measurement-02"]
    assert [row["path"] for row in result["measurements"]] == paths
    assert sorted(path.name for path in (tmp_path / "arm").glob("measurement-*")) == paths
    assert result["measurement_requests"] == 5
    assert_matched_result(result, tmp_path)


def run_arm(tmp_path, method, model, *, missing_candidate, missing_baseline=False):
    recipe = ale_matched._validated_recipe(RECIPE)
    invocations = []

    def measure(prompt, extension, root):
        invocations.append((prompt, extension, root))
        # Private deliberately ranks the baseline first. Both methods should
        # nonetheless select the highest directed public score.
        index = len(invocations) - 1
        (root / "private-audit.json").write_text(f"PRIVATE-ONLY: {100 - index}")
        missing = (missing_candidate and index == 1) or (missing_baseline and index == 0)
        reward = None if missing else -100 + index
        return {
            "search_reward": reward,
            "rounds": [{"round": round_number} for round_number in range(1, 6)],
            "outcome": "no_submission" if reward is None else "eligible",
        }

    return ale_matched.run_search(
        output=tmp_path / "arm",
        identity={"task": "ahc027"},
        method=method,
        prompt="original",
        settings=recipe[method],
        model=model,
        measure=measure,
    ), invocations


def assert_matched_result(result, tmp_path):
    assert result["solver_measurements"] == 3
    assert result["solver_rounds_completed"] == 15
    assert result["public_selected"] == result["measurements"][2]["measurement_id"]
    assert "PRIVATE-ONLY" not in (tmp_path / "arm" / "summary.json").read_text()
    assert "PRIVATE-ONLY" not in (tmp_path / "arm" / "method.json").read_text()


@pytest.mark.parametrize("method", ["gepa", "meta_harness"])
def test_unscored_baseline_not_ranked_but_candidates_can_continue(tmp_path, method):
    if method == "gepa":
        pytest.importorskip("gepa.optimize_anything")
    model = Reflection() if method == "gepa" else Proposer()
    result, _ = run_arm(tmp_path, method, model, missing_candidate=False, missing_baseline=True)
    assert result["measurements"][0]["search_reward"] is None
    assert_matched_result(result, tmp_path)


def test_native_composition_preserves_literal_prompt_and_isolates_candidate(tmp_path, monkeypatch):
    pytest.importorskip("alphadiana")
    from alphadiana.workflows.ale_feedback import validate_ale_feedback

    recipe = ale_matched._validated_recipe(RECIPE)
    solver = recipe["solver"] | {
        "image": "sha256:" + "0" * 64,
        "api_base": "http://localhost:19400/v1",
    }
    monkeypatch.setenv("ALE_SOLVER_API_KEY", "test-solver-secret")
    loaded = []

    def observe(config, *, audit_path):
        validate_ale_feedback(config)
        assert config.agent_config["system_prompt"] == "literal ${ALE_SOLVER_API_KEY}"
        assert config.agent_config["api_key"] == "test-solver-secret"
        assert config.benchmark_config["problem_ids"] == ["ahc008"]
        assert config.ale_feedback["rounds"] == 5
        assert audit_path == tmp_path / "private-audit.json"
        if "candidate_root" in config.agent_config:
            root = Path(config.agent_config["candidate_root"])
            assert (
                root / config.agent_config["candidate_entry"]
            ).read_text() == "export default 1;"
            loaded.append(root)
        return {"status": "mocked"}

    monkeypatch.setattr(ale_matched, "measure_harness", observe)
    for extension in (None, "export default 1;"):
        assert ale_matched._measure(
            recipe, "ahc008", solver, "literal ${ALE_SOLVER_API_KEY}", extension, tmp_path
        ) == {"status": "mocked"}
    assert len(loaded) == 1
    assert not loaded[0].exists()


def test_incomplete_or_already_owned_runs_do_not_redispatch(tmp_path):
    root = tmp_path / "arm"
    recipe = ale_matched._validated_recipe(RECIPE)
    args = dict(
        output=root,
        identity={"task": "ahc008"},
        method="gepa",
        prompt="original",
        settings=recipe["gepa"],
        model=None,
    )

    def fail_measurement(*args):
        raise ConnectionError("provider unavailable")

    with pytest.raises(ConnectionError, match="provider unavailable"):
        ale_matched.run_search(**args, measure=fail_measurement)
    assert not (root / "summary.json").exists()
    with pytest.raises(FileExistsError):
        ale_matched.run_search(**args, measure=lambda *args: pytest.fail("duplicate dispatch"))

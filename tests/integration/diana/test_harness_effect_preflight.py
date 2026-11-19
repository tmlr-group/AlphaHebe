"""Real solver request capture with a mock provider; never scores a benchmark."""

import json
import os
import shutil
import subprocess
from dataclasses import replace

import pytest

from alphahebe.integrations.diana.harness_source import HarnessSourceDianaExecutor
from alphahebe.integrations.harness_hooks import harness_proposal_objective
from alphahebe.integrations.mock_harness_provider import (
    harness_mock_provider,
    request_surface,
    unchanged_request_reason,
)
from alphahebe.integrations.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.source_search import PromptSourceMutation
from alphahebe.search import TrialBudget
from alphahebe.text_opt_methods.meta_harness import MetaHarnessOptimizer
from alphahebe.text_opt_methods.meta_harness.contracts import CodeProposal
from tests.integration.diana.test_native_harness import (
    IMAGE,
    agent,
    envelope,
)
from tests.unit.text_opt_methods.test_meta_harness import Trials, adapter


def _example(target):
    guidance = harness_proposal_objective("probe", target)
    return "export default" + guidance.split("export default", 1)[1].split("\n}\n", 1)[0] + "\n}\n"


def test_guidance_matches_target_only():
    pi = harness_proposal_objective("objective", "pi")
    oc = harness_proposal_objective("objective", "opencode")
    assert 'pi.on("before_agent_start"' in pi and "experimental.chat.system" not in pi
    assert '"experimental.chat.system.transform"' in oc and "pi.on(" not in oc
    assert harness_proposal_objective("objective", "other") == "objective"
    with pytest.raises(ValueError, match="nonempty"):
        harness_proposal_objective("", "pi")


def test_request_clock_normalization_does_not_hide_prompt_changes():
    def surface(seconds, hint=""):
        budget = (
            "[Diana runtime budget] Remaining assistant turns: 4 (including this response). "
            f"Remaining task time: {seconds} seconds at request start. {hint}"
        )
        return request_surface(
            {
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": budget}]},
                    {"role": "system", "content": "fixed"},
                ]
            }
        )

    assert surface(28) == surface(27)
    assert surface(28) != surface(27, "New candidate hint")


def test_request_surface_preserves_tool_arguments_but_not_transport_ids():
    def surfaced(identifier, command):
        return request_surface(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": identifier, "function": {"name": "bash", "arguments": command}}
                        ],
                    }
                ]
            }
        )

    assert surfaced("a", "first") == surfaced("b", "first")
    assert surfaced("a", "first") != surfaced("b", "second")


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE to the exact Pi image")
@pytest.mark.parametrize(
    ("source", "changes_behavior"),
    [
        (
            'export default (pi) => pi.on("session_start", (e) => { e.systemPrompt = "lost"; });',
            False,
        ),
        (_example("pi"), True),
        (
            'export default (pi) => pi.on("tool_result", (e) => e.isError ? '
            '{content: [...e.content, {type: "text", text: "fixture repair hint"}]} : undefined);',
            True,
        ),
    ],
)
def test_pi_image_candidate_effect(tmp_path, source, changes_behavior):
    port = adapter()
    parent = SourceTree("a" * 40, {"candidate.ts": b"export default function () {}"})
    child = port.rebuild(parent, {"candidate.ts": source})
    target = agent()
    target["config"]["image"] = IMAGE
    executor = HarnessSourceDianaExecutor(
        tmp_path,
        envelope(),
        materializer=port.materializer,
        agent=target,
        entrypoint="candidate.ts",
    )
    reason = executor.candidate_effect(parent, child)
    assert (reason is None) == changes_behavior


@pytest.mark.skipif(
    not os.environ.get("ALPHAHEBE_TEST_OPENCODE_BIN"),
    reason="Set ALPHAHEBE_TEST_OPENCODE_BIN to a pinned OpenCode 1.3.2 CLI",
)
def test_opencode_plugin_with_mock_provider(tmp_path):
    executable = shutil.which(os.environ["ALPHAHEBE_TEST_OPENCODE_BIN"])
    assert executable
    version = subprocess.check_output([executable, "--version"], text=True, timeout=15).strip()
    assert version == "1.3.2"
    plugin = tmp_path / ".opencode/plugins/hook.js"
    plugin.parent.mkdir(parents=True)
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "OPENCODE_DISABLE_AUTOUPDATE": "true",
        "OPENCODE_DISABLE_MODELS_FETCH": "true",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
        "XDG_CONFIG_HOME": str(home / "config"),
        "XDG_DATA_HOME": str(home / "data"),
        "XDG_CACHE_HOME": str(home / "cache"),
    }

    def run(source):
        plugin.write_text(source)
        with harness_mock_provider(exercise_tools=False) as (port, requests):
            config = {
                "provider": {
                    "mock": {
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "fixture"},
                        "models": {"fixture": {"name": "Fixture"}},
                    }
                },
                "model": "mock/fixture",
                "small_model": "mock/fixture",
            }
            result = subprocess.run(
                [executable, "run", "--model", "mock/fixture", "Run the Hebe contract probe"],
                cwd=tmp_path,
                env={**env, "OPENCODE_CONFIG_CONTENT": json.dumps(config)},
                capture_output=True,
                text=True,
                timeout=40,
            )
            assert result.returncode == 0 and "Hebe preflight complete." in result.stdout, (
                result.stderr
            )
            # OpenCode also generates a title; compare the solver request only.
            solver_requests = [
                req
                for req in requests
                if req["tools"]
                and any(
                    msg["role"] == "user"
                    and "Run the Hebe contract probe" in json.dumps(msg["content"])
                    for msg in req["messages"]
                )
            ]
            assert len(solver_requests) == 1, [
                (bool(req["tools"]), [msg["role"] for msg in req["messages"]]) for req in requests
            ]
            return solver_requests

    baseline = run("export default async () => ({})")
    unchanged = run(
        "export default async () => ({event: async ({event}) => { "
        'if (event.type === "session.created") event.systemPrompt = "lost"; }})'
    )
    changed = run(_example("opencode"))
    assert unchanged_request_reason(baseline, unchanged) is not None
    assert unchanged_request_reason(baseline, changed) is None
    assert any(
        row["role"] == "system" and "Your guidance here" in json.dumps(row["content"])
        for req in changed
        for row in req["messages"]
    )


@pytest.mark.parametrize("target", ["pi", "opencode"])
def test_prompt_mutation_changes_real_solver_request_and_skips_noop(tmp_path, monkeypatch, target):
    if target == "pi":
        if not IMAGE:
            pytest.skip("Set ALPHADIANA_NATIVE_IMAGE to a pinned Pi image")
        binding = agent()
        binding["config"]["image"] = IMAGE
    else:
        executable = os.environ.get("ALPHAHEBE_TEST_OPENCODE_BIN")
        if not executable:
            pytest.skip("Set ALPHAHEBE_TEST_OPENCODE_BIN to the pinned OpenCode CLI")
        binding = {
            "name": "opencode",
            "version": "1.3.2",
            "config": {
                "model": "custom/fixture",
                "model_name": "fixture",
                "api_base": "http://fixture.invalid/v1",
                "opencode_bin": executable,
            },
        }
    slot = "solver.txt"
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector(slot, "replace_file")}))
    )
    executor = HarnessSourceDianaExecutor(
        tmp_path, envelope(), materializer=materializer, agent=binding, entrypoint=slot
    )
    mutation = executor.prompt_mutation
    assert isinstance(mutation, PromptSourceMutation)
    assert mutation.describe_mutations() == {
        "kind": "prompt",
        "selector": slot,
        "operation": "replace_file",
    }
    baseline = SourceTree("a" * 40, {slot: b"Hebe baseline directive"})
    guidance = 'Hebe changed directive: "quoted" with a backslash \\ and 中文'
    surfaced = []

    def capture(request):
        projected = request_surface(request)
        surfaced.append(projected)
        return projected

    monkeypatch.setattr("alphahebe.integrations.mock_harness_provider.request_surface", capture)

    class Proposer:
        identity = {"provider": "fixture"}

        def propose(self, request):
            if request.iteration == 1:
                return CodeProposal("baseline", {slot: "Hebe baseline directive\n"}, "inert", {})
            assert set(request.population) == {"baseline"}
            rejected = request.observations[-1]
            assert rejected["status"] == "rejected" and "score" not in rejected
            assert "no ALE trial" in rejected["rejection_reason"]
            return CodeProposal("baseline", {slot: guidance}, "real change", {})

    trials = Trials(mutation)
    MetaHarnessOptimizer(
        artifact_adapter=mutation,
        proposer=Proposer(),
        objective="Test the prompt mutation against the real CLI",
        iterations=2,
        candidate_check=executor.candidate_effect,
    ).optimize(baseline, budget=TrialBudget(3), run_trial=trials)
    assert trials.trials_used == 2 and trials.parents == [None, "baseline"]
    assert baseline.files[slot] == b"Hebe baseline directive"
    system_texts = [
        message["content"]
        for req in surfaced
        for message in req["messages"]
        if message["role"] == "system"
    ]
    assert any(guidance in str(text) for text in system_texts)
    assert any("Hebe baseline directive" in str(text) for text in system_texts)

    # Cross the fresh Diana worker boundary too, with only a synthetic exact-match
    # task. This uses the same packaged candidate as the preflight and never ALE.
    from alphahebe.integrations.diana.prompt_harness import AGENT_NAME
    from alphahebe.integrations.mock_harness_provider import FIXTURE_ANSWER

    changed = mutation.apply_mutations(baseline, {slot: guidance})
    with harness_mock_provider(exercise_tools=False) as (port, requests):
        host = "10.0.2.2" if target == "pi" else "127.0.0.1"
        binding["config"]["api_base"] = f"http://{host}:{port}/v1"
        monkeypatch.setenv("HEBE_PROMPT_MOCK_KEY", "fixture-only")
        synthetic = replace(
            envelope(),
            configuration={
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "benchmark_config": {
                    "problems": [
                        {"id": "one", "problem": "Synthetic prompt check", "answer": FIXTURE_ANSWER}
                    ]
                },
            },
            credential_env={"api_key": "HEBE_PROMPT_MOCK_KEY"},
        )
        worker = HarnessSourceDianaExecutor(
            tmp_path / "worker",
            synthetic,
            materializer=materializer,
            agent=binding,
            entrypoint=slot,
        )
        assert "alphahebe.integrations.diana.prompt_harness" in worker.envelope.imports
        measured = worker.execute(materializer.dump(changed), candidate_id="changed")
        assert measured.score == 1.0
        assert any(
            guidance in str(msg["content"])
            for req in requests
            for msg in req["messages"]
            if msg["role"] == "system"
        )
        assert not list((tmp_path / "worker").glob("*/request.json"))
        with worker._staged_candidate(changed) as material:
            assert material["name"] == AGENT_NAME
            assert material["config"]["target"] == target
            assert "candidate_system_prompt" not in material["config"]["settings"]


def test_registered_prompt_runtime_refuses_tampered_bundle_and_private_task():
    from types import SimpleNamespace

    from alphadiana.harness.registry import AgentRegistry

    from alphahebe.integrations.diana.prompt_harness import AGENT_NAME, package_prompt

    material = package_prompt(agent(), "trusted text")
    material["config"]["prompt"] = "replaced after packaging"
    external = AgentRegistry.get(AGENT_NAME)()
    with pytest.raises(ValueError, match="digest mismatch"):
        external.setup(material["config"])
    with pytest.raises(PermissionError, match="public task"):
        external.solve(SimpleNamespace(ground_truth="protected"))

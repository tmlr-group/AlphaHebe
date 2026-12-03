"""Real solver request capture with a mock provider; never scores a benchmark."""

import json
import os
import shutil
import subprocess
from dataclasses import replace

import pytest

from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import PromptSourceMutation
from alphahebe.integrations.diana._internal.harness_hooks import harness_proposal_objective
from alphahebe.integrations.diana._internal.harness_preflight import (
    harness_mock_provider,
    request_surface,
    unchanged_request_reason,
)
from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer
from tests.integration.diana.harnesses.test_native_harness import (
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


@pytest.mark.parametrize("role", ["system", "developer"])
@pytest.mark.parametrize("cwd", ["Current working directory: {path}", "<cwd>\n{path}\n</cwd>"])
def test_process_directory_normalization_preserves_actual_guidance(role, cwd):
    def surfaced(suffix, guidance=""):
        return request_surface(
            {
                "messages": [
                    {
                        "role": role,
                        "content": cwd.format(path=f"/tmp/owned/diana-harness-{suffix}/work")
                        + "\n"
                        + guidance,
                    }
                ]
            }
        )

    assert surfaced("first") == surfaced("second")
    assert surfaced("first") != surfaced("second", "Check the answer")


@pytest.mark.parametrize("role", ["system", "developer"])
def test_prompt_effect_capture_accepts_both_instruction_roles(role):
    from alphahebe.integrations.diana.harnesses.harness_source import _solver_system_messages

    messages = [{"role": role, "content": "Updated guidance"}, {"role": "user", "content": "Task"}]
    assert _solver_system_messages([{"messages": messages}], "pi") == ["Updated guidance"]


@pytest.mark.parametrize("entry", ["candidate.ts", "solver.txt"])
def test_process_public_ale_entrypoint_installs_effect_check(tmp_path, monkeypatch, entry):
    import sys
    from types import SimpleNamespace

    from alphahebe.integrations.diana.optimization.optimize import run
    from tests.integration.diana.optimization.test_optimizer_entrypoint import configuration

    source = tmp_path / "source"
    source.mkdir()
    (source / entry).write_text("seed" if entry.endswith(".txt") else "export default () => {}")
    for args in (
        ["init", "-q"],
        ["add", entry],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", "-C", str(source), *args], check=True)
    process = tmp_path / "processes"
    process.mkdir(mode=0o700)
    config = configuration()
    config.update(
        method="meta_harness",
        max_trials=2,
        artifact={
            "kind": "source",
            "workspace": str(source),
            "entrypoint": entry,
            "revision": subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "agent": {
                "name": "pi",
                "version": "fixture",
                "config": {
                    "runtime": "process",
                    "pi_bin": sys.executable,
                    "process_root": str(process),
                    "model": "fixture",
                    "api_base": "http://fixture.invalid/v1",
                },
            },
        },
        optimizer={"iterations": 1, "objective": "Improve general guidance"},
    )

    class CheckedBeforeEvaluation(Exception):
        pass

    def inspect(**kwargs):
        assert callable(kwargs["candidate_check"])
        assert kwargs.get("reconcile_candidate_effect") is None
        assert kwargs["candidate_check"].__self__.agent["config"]["runtime"] == "process"
        expected = "Only replace solver.txt" if entry.endswith(".txt") else "before_agent_start"
        assert expected in kwargs["objective"]
        raise CheckedBeforeEvaluation

    monkeypatch.setattr(
        "alphahebe.optimization.methods.text.meta_harness.MetaHarnessOptimizer", inspect
    )
    with pytest.raises(CheckedBeforeEvaluation):
        run(config, tmp_path / "run", proposer=SimpleNamespace(identity={"fixture": "probe"}))


def pi_binding(tmp_path, runtime):
    target = agent()
    if runtime == "podman":
        if not IMAGE:
            pytest.skip("Set ALPHADIANA_NATIVE_IMAGE to the exact Pi image")
        target["config"]["image"] = IMAGE
    else:
        executable = os.environ.get("ALPHAHEBE_TEST_PI_BIN")
        if not executable:
            pytest.skip("Set ALPHAHEBE_TEST_PI_BIN to the pinned Pi CLI")
        root = tmp_path / "processes"
        root.mkdir(mode=0o700)
        target["config"].pop("image")
        target["config"].update(
            runtime="process", pi_bin=executable, process_root=str(root), reasoning="medium"
        )
    return target


@pytest.mark.parametrize(
    ("runtime", "isolated"), [("podman", False), ("podman", True), ("process", False)]
)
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
def test_pi_image_candidate_effect(tmp_path, source, changes_behavior, runtime, isolated):
    port = adapter()
    parent = SourceTree("a" * 40, {"candidate.ts": b"export default function () {}"})
    child = port.rebuild(parent, {"candidate.ts": source})
    target = pi_binding(tmp_path, runtime)
    if isolated:
        target["config"]["network_isolation"] = True
    executor = HarnessSourceDianaExecutor(
        tmp_path,
        envelope(),
        materializer=port.materializer,
        agent=target,
        entrypoint="candidate.ts",
    )
    reason = executor.candidate_effect(parent, child)
    assert (reason is None) == changes_behavior


@pytest.mark.parametrize("changes_behavior", [False, True])
def test_pi_isolated_campaign_settings_candidate_effect(tmp_path, changes_behavior):
    """Exercise the full bound Pi settings with a local fixture, not a model call."""
    target = pi_binding(tmp_path, "podman")
    target["config"].update(
        runtime="podman",
        model="qwen3.8-27b-fp8",
        network_isolation=True,
        bash_timeout=600,
        context_window=131072,
        max_tool_calls=32,
        max_turns=33,
        reasoning="medium",
        timeout=None,
        runtime_settings={
            "compaction": {"enabled": True, "keep_recent_tokens": 20000, "reserve_tokens": 16384},
            "context_window": 131072,
            "output_budget": "remaining_context",
            "reasoning": "medium",
            "sampling": {"seed": 0, "temperature": 1, "top_k": 20, "top_p": 0.95},
            "transient_retries": 0,
        },
    )
    port = adapter()
    parent = SourceTree("a" * 40, {"candidate.ts": b"export default function () {}"})
    source = (
        _example("pi")
        if changes_behavior
        else 'export default (pi) => pi.on("session_start", (e) => { e.systemPrompt = "lost"; });'
    )
    candidate = port.rebuild(parent, {"candidate.ts": source})
    executor = HarnessSourceDianaExecutor(
        tmp_path,
        envelope(),
        materializer=port.materializer,
        agent=target,
        entrypoint="candidate.ts",
    )
    assert (executor.candidate_effect(parent, candidate) is None) == changes_behavior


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


@pytest.mark.parametrize("target", ["pi", "pi-process", "opencode"])
def test_prompt_mutation_changes_real_solver_request_and_skips_noop(tmp_path, monkeypatch, target):
    if target.startswith("pi"):
        binding = pi_binding(tmp_path, "process" if target == "pi-process" else "podman")
        target = "pi"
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

    monkeypatch.setattr(
        "alphahebe.integrations.diana._internal.harness_preflight.request_surface", capture
    )

    from types import SimpleNamespace

    from openai.types.chat import ChatCompletion

    from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer

    def create(**kwargs):
        request = json.loads(kwargs["messages"][1]["content"])
        if request["iteration"] == 1:
            text = "Hebe baseline directive\n"
        else:
            text = guidance
            assert set(request["population"]) == {"baseline"}
            rejected = request["observations"][-1]
            assert rejected["status"] == "rejected" and "score" not in rejected
            assert "no ALE trial" in rejected["rejection_reason"]
        return ChatCompletion(
            id="fixture",
            created=0,
            model="fixture",
            object="chat.completion",
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "parent": "baseline",
                                "files": {slot: text},
                                "rationale": "Test prompt effect",
                            }
                        ),
                    },
                }
            ],
        )

    proposer = StructuredChatCodeProposer(
        workspace=tmp_path / "proposer",
        model="fixture",
        base_url="http://fixture.invalid/v1",
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )

    trials = Trials(mutation)
    MetaHarnessOptimizer(
        artifact_adapter=mutation,
        proposer=proposer,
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
        if message["role"] in {"system", "developer"}
    ]
    assert any(guidance in str(text) for text in system_texts)
    assert any("Hebe baseline directive" in str(text) for text in system_texts)

    # Cross the fresh Diana worker boundary too, with only a synthetic exact-match
    # task. This uses the same packaged candidate as the preflight and never ALE.
    from alphahebe.integrations.diana._internal.harness_preflight import FIXTURE_ANSWER
    from alphahebe.integrations.diana.harnesses.prompt_harness import AGENT_NAME

    changed = mutation.apply_mutations(baseline, {slot: guidance})
    with harness_mock_provider(exercise_tools=False) as (port, requests):
        host = (
            "10.0.2.2"
            if target == "pi" and binding["config"].get("runtime") != "process"
            else "127.0.0.1"
        )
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
        assert "alphahebe.integrations.diana.harnesses.prompt_harness" in worker.envelope.imports
        measured = worker.execute(materializer.dump(changed), candidate_id="changed")
        assert measured.score == 1.0
        assert any(
            guidance in str(msg["content"])
            for req in requests
            for msg in req["messages"]
            if msg["role"] in {"system", "developer"}
        )
        assert not list((tmp_path / "worker").glob("*/request.json"))
        with worker._staged_candidate(changed) as material:
            assert material["name"] == AGENT_NAME
            assert material["config"]["target"] == target
            assert "candidate_system_prompt" not in material["config"]["settings"]


def test_registered_prompt_runtime_refuses_tampered_bundle_and_private_task():
    from types import SimpleNamespace

    from alphadiana.harness.registry import AgentRegistry

    from alphahebe.integrations.diana.harnesses.prompt_harness import AGENT_NAME, package_prompt

    material = package_prompt(agent(), "trusted text")
    material["config"]["prompt"] = "replaced after packaging"
    external = AgentRegistry.get(AGENT_NAME)()
    with pytest.raises(ValueError, match="digest mismatch"):
        external.setup(material["config"])
    with pytest.raises(PermissionError, match="public task"):
        external.solve(SimpleNamespace(ground_truth="protected"))

"""Native containers with fixture, live Codex or live Qwen source proposals."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal
from alphahebe.runs import RunRepository
from tests.integration.diana.harnesses.test_native_harness import IMAGE, load_demo


@pytest.mark.skipif(not IMAGE, reason="Set ALPHADIANA_NATIVE_IMAGE for real Pi integration")
@pytest.mark.parametrize("mode", ["fixture", "codex", "structured", "qwen"])
@pytest.mark.parametrize("harness", ["pi", "deepseek_harness"])
def test_native_population_search_resume_and_source_free_replay(
    tmp_path, mode, harness, monkeypatch
):
    live_codex = mode == "codex"
    if live_codex and not os.environ.get("ALPHAHEBE_CODEX_SMOKE"):
        pytest.skip("Set ALPHAHEBE_CODEX_SMOKE=1 to spend one bounded Codex proposal")
    if mode == "qwen" and not os.environ.get("ALPHAHEBE_QWEN_BASE_URL"):
        pytest.skip("Set ALPHAHEBE_QWEN_BASE_URL and ALPHAHEBE_QWEN_MODEL for a real proposal")
    demo = load_demo()
    source = tmp_path / "source"
    source.mkdir()
    original = demo.module_source(harness, "BASELINE")
    (source / "candidate.ts").write_text(original)
    demo.git(source, "init")
    demo.git(source, "add", "candidate.ts")
    demo.git(
        source,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "Pi extension baseline fixture",
    )

    def evaluation(authority):
        return {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "task_retries": 0,
                "benchmark_config": {
                    "problems": [
                        {
                            "id": authority,
                            "problem": f"{authority}: Use the shell to read marker.txt. "
                            "Answer 1 if it "
                            "contains CANDIDATE_GOOD, otherwise 0. Return only that number.",
                            "answer": "1",
                        }
                    ]
                },
            },
            "timeout_seconds": 120,
        }

    class FixtureProposer:
        identity = {"provider": "constructed-source-proposal"}
        calls = 0

        def propose(self, request):
            self.calls += 1
            assert "heldout" not in json.dumps(request.observations)
            if self.calls == 1:
                return CodeProposal("baseline", {"forbidden.ts": "invalid"}, "First hypothesis", {})
            rejected = request.observations[-1]
            assert rejected["status"] == "rejected"
            assert rejected["rationale"] == "First hypothesis"
            assert "allowlisted" in rejected["rejection_reason"]
            assert set(request.population) == {"baseline"}
            return CodeProposal(
                "baseline",
                {"candidate.ts": demo.module_source(harness, "CANDIDATE_GOOD")},
                "Change marker to satisfy training requirement",
                {},
            )

    model_calls = []
    if mode == "structured":
        from types import SimpleNamespace

        import openai

        class FixtureModel:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

            def close(self):
                pass

            def create(self, **kwargs):
                messages = kwargs["messages"]
                assert "heldout" not in json.dumps(messages)
                assert "tools" not in kwargs
                model_calls.append(messages)
                content = json.dumps(
                    {
                        "parent": "baseline",
                        "files": {"candidate.ts": demo.module_source(harness, "CANDIDATE_GOOD")},
                        "rationale": "Constructed marker fixture; no model quality claim",
                    }
                )
                return openai.types.chat.ChatCompletion(
                    id="fixture",
                    created=0,
                    model="local",
                    object="chat.completion",
                    choices=[
                        dict(
                            index=0,
                            finish_reason="stop",
                            message=dict(role="assistant", content=content),
                        )
                    ],
                )

        monkeypatch.setattr(openai, "OpenAI", FixtureModel)
    proposer = FixtureProposer() if mode == "fixture" else None
    output = tmp_path / "run"
    with demo.fixture_server() as (endpoint, requests):
        config = {
            "method": "meta_harness",
            "max_trials": 3 if mode == "fixture" else 2,
            "artifact": {
                "kind": "source",
                "workspace": str(source),
                "revision": demo.git(source, "rev-parse", "HEAD"),
                "entrypoint": "candidate.ts",
                "agent": {
                    "name": harness,
                    "version": "fixture-v1",
                    "config": {
                        "image": IMAGE,
                        "api_base": endpoint,
                        "model": "fixture-v1",
                        "timeout": 60,
                        "system_prompt": "Use the shell to inspect marker.txt.",
                    },
                },
            },
            "search": evaluation("train"),
            "promotion": evaluation("heldout"),
            "optimizer": {
                "iterations": 2 if mode == "fixture" else 1,
                "objective": "This is a constructed integration fixture, not an optimization "
                "benchmark. Change the marker written to /work/marker.txt to CANDIDATE_GOOD. "
                "Only candidate.ts may change. Preserve the existing native hook interface "
                "and exports; the evaluator runs externally.",
                "proposer": {
                    "model": os.environ.get("ALPHAHEBE_CODEX_MODEL", "gpt-5.6-sol"),
                    "base_url": os.environ.get(
                        "ALPHAHEBE_CODEX_BASE_URL", "http://127.0.0.1:8317/v1"
                    ),
                    "api_key_env": "ALPHAHEBE_CODEX_KEY",
                    "timeout_seconds": 180,
                    "reasoning_effort": "medium",
                },
            },
        }
        if mode == "structured":
            config["optimizer"]["proposer"] = {
                "kind": "structured_chat",
                "model": "fixture",
                "base_url": "http://unused/v1",
                "api_key_env": "FIXTURE_KEY",
                "timeout_seconds": 30,
            }
        if mode == "qwen":
            config["optimizer"]["proposer"] = {
                "kind": "structured_chat",
                "model": os.environ["ALPHAHEBE_QWEN_MODEL"],
                "base_url": os.environ["ALPHAHEBE_QWEN_BASE_URL"],
                "api_key_env": "ALPHAHEBE_QWEN_API_KEY",
                "enable_thinking": False,
                "max_tokens": 2048,
                "timeout_seconds": 180,
            }
        if live_codex and os.environ.get("ALPHAHEBE_CODEX_AUTH_FILE"):
            options = config["optimizer"]["proposer"]
            options.pop("base_url")
            options.pop("api_key_env")
            options["auth_file"] = os.environ["ALPHAHEBE_CODEX_AUTH_FILE"]
        if live_codex and os.environ.get("ALPHAHEBE_CODEX_PROXY_ENV"):
            config["optimizer"]["proposer"]["proxy_env"] = os.environ["ALPHAHEBE_CODEX_PROXY_ENV"]
        result = run(config, output, proposer=proposer)
        assert result["promoted"] and result["trial_count"] == 2
        assert (source / "candidate.ts").read_text() == original
        repository = RunRepository(output / "history")
        versions = repository.list_versions("meta_harness")
        assert len(versions) == 4  # seed, measured baseline, child, gate candidate
        assert versions[2].parent_version_id == versions[1].version_id
        before = len(requests)
        shutil.rmtree(source)
        assert run(config, output, resume=True, proposer=proposer) == result
        assert len(requests) == before
        if proposer:
            assert proposer.calls == 2
        if mode == "structured":
            assert len(model_calls) == 1
        replay = subprocess.run(
            [
                sys.executable,
                "-m",
                "alphahebe.integrations.diana.runtime.replay",
                str(repository.root),
                result["selected_execution"],
                str(output / "private/promotion.json"),
                "--output",
                str(tmp_path / "replay"),
                "--key",
                "native-selected",
                "--trust-source",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert replay.returncode == 0, replay.stderr
        assert json.loads(replay.stdout)["status"] == "complete"

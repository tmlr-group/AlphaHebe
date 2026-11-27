"""Small GEPA/Meta-Harness integration exercise with native Pi execution.

--fixture uses a deterministic solver and reflection/proposal; --codex replaces
only the Meta-Harness proposer with a real, explicitly configured Codex model.
This verifies wiring, not benchmark quality. One iteration, then linked replay.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal
from examples.integrations.native_harness import fixture_server, git, module_source

GUIDANCE = "Write CANDIDATE_GOOD to marker.txt before solving the task using the shell."


class FixtureReflection:
    run_identity = {"model": "deterministic-guidance-fixture"}

    def propose(self, messages):
        return f"```{GUIDANCE}```"


class FixtureProposer:
    identity = {"model": "deterministic-extension-fixture"}

    def propose(self, request):
        return CodeProposal(
            "baseline",
            {"candidate.ts": module_source("pi", "CANDIDATE_GOOD")},
            "Write the requested marker in session_start",
            {},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gepa", "meta_harness"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True, help="Installed immutable Pi image sha256 ID")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument(
        "--codex", action="store_true", help="Use live Codex even with fixture solver"
    )
    parser.add_argument("--solver-base-url")
    parser.add_argument("--solver-model")
    parser.add_argument("--solver-key-env")
    parser.add_argument("--proposer-base-url")
    parser.add_argument("--proposer-model")
    parser.add_argument("--proposer-key-env")
    parser.add_argument("--proposer-auth-file", help="Read-only Codex ChatGPT auth.json")
    parser.add_argument("--proposer-proxy-env", help="Explicit HTTP(S) proxy environment variable")
    parser.add_argument("--combee", action="store_true")
    args = parser.parse_args()
    if not args.fixture and not all((args.solver_base_url, args.solver_model, args.solver_key_env)):
        parser.error(
            "A live solver requires --solver-base-url, --solver-model and --solver-key-env"
        )
    if (not args.fixture or args.codex) and not (
        args.proposer_model
        and (args.proposer_auth_file or (args.proposer_base_url and args.proposer_key_env))
    ):
        parser.error(
            "A live proposer requires --proposer-base-url, --proposer-model and --proposer-key-env"
        )
    if args.codex and args.method != "meta_harness":
        parser.error("--codex is for Meta-Harness; GEPA uses chat-completions reflection")
    if args.proposer_auth_file and (
        args.method != "meta_harness" or args.proposer_base_url or args.proposer_key_env
    ):
        parser.error("Use --proposer-auth-file only for Meta-Harness, without endpoint/key options")
    if args.combee and args.method != "gepa":
        parser.error("--combee is for GEPA")
    context = fixture_server() if args.fixture else nullcontext((args.solver_base_url, []))
    with (
        context as (endpoint, _requests),
        tempfile.TemporaryDirectory(prefix="hebe-method-") as name,
    ):
        source = Path(name)
        (source / "candidate.ts").write_text(module_source("pi", "BASELINE"))
        git(source, "init")
        git(source, "add", "candidate.ts")
        git(
            source,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-m",
            "Constructed Pi extension fixture",
        )
        agent = {
            "name": "pi",
            "version": "demo-v1",
            "config": {
                "image": args.image,
                "api_base": endpoint,
                "model": "fixture-v1" if args.fixture else args.solver_model,
                "timeout": 90,
                "max_tokens": 256,
                "system_prompt": "Use the shell to read marker.txt if present; "
                "otherwise leave it empty.",
            },
        }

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
                                "Answer 1 if it contains CANDIDATE_GOOD, otherwise 0. "
                                "Return only that number.",
                                "answer": "1",
                            }
                        ]
                    },
                },
                "timeout_seconds": 120,
                "credential_env": {"api_key": args.solver_key_env} if args.solver_key_env else {},
            }

        config = {
            "method": args.method,
            "max_trials": 6 if args.method == "gepa" else 2,
            "search": evaluation("training"),
            "promotion": evaluation("heldout"),
        }
        reflection, proposer = None, None
        if args.method == "gepa":
            config["artifact"] = {"kind": "configuration", "agent": agent}
            config["optimizer"] = {
                "steps": 1,
                "budget": {
                    "task_calls": 6,
                    "verify_calls": 6,
                    "reflection_calls": 4,
                    "max_tokens": 1024,
                    "wall_time_s": 600,
                },
                "reflection": {
                    "base_url": args.proposer_base_url,
                    "model": args.proposer_model,
                    "api_key_env": args.proposer_key_env,
                },
                "engine": {"objective": "Improve this agent's system prompt to satisfy the task."},
            }
            if args.combee:
                config["optimizer"]["engine"].update(
                    reflection_strategy="combee",
                    combee={
                        "duplication_factor": 1,
                        "batch_reflection": False,
                        "require_concurrent_transport": False,
                    },
                )
            if args.fixture:
                reflection = FixtureReflection()
        else:
            config["artifact"] = {
                "kind": "source",
                "workspace": str(source),
                "revision": git(source, "rev-parse", "HEAD"),
                "entrypoint": "candidate.ts",
                "agent": agent,
            }
            config["optimizer"] = {
                "iterations": 1,
                "objective": "Improve the Pi extension so its session_start writes "
                "CANDIDATE_GOOD to /work/marker.txt. Only candidate.ts may change.",
                "proposer": {
                    "base_url": args.proposer_base_url,
                    "model": args.proposer_model,
                    "api_key_env": args.proposer_key_env,
                    "timeout_seconds": 180,
                },
            }
            if args.fixture and not args.codex:
                proposer = FixtureProposer()
            if args.proposer_auth_file:
                options = config["optimizer"]["proposer"]
                options.pop("base_url")
                options.pop("api_key_env")
                options["auth_file"] = args.proposer_auth_file
            if args.proposer_proxy_env:
                config["optimizer"]["proposer"]["proxy_env"] = args.proposer_proxy_env
        output = args.output.resolve()
        summary = run(config, output, reflection=reflection, proposer=proposer)
        write_json(output / "private/config.json", config)
        replay = subprocess.run(
            [
                sys.executable,
                "-m",
                "alphahebe.integrations.diana.runtime.replay",
                str(output / "history"),
                summary["selected_execution"],
                str(output / "private/promotion.json"),
                "--output",
                str(output / "private/replay"),
                "--key",
                "demo-replay",
                "--trust-source",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if replay.returncode:
            raise RuntimeError(f"Demo linked replay failed: {replay.stderr}")
        summary["replay_status"] = json.loads(replay.stdout)["status"]
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

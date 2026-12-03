"""Offline task/provenance and real-container tool-delivery acceptance."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    root = Path(sys.argv[1]).resolve()
    api = runpy.run_path(str(root / "runner.py"))
    campaign = api["read"](root / "campaign.json")
    os.environ.update(
        DOCKER_HOST="unix:///run/user/1003/alphahebe-ale.sock",
        ALE_BENCH_DATA=campaign["ale_data"],
        ALE_BENCH_CACHE=str(root / "ale-cache"),
        HF_HUB_OFFLINE="1",
    )
    from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark
    from alphadiana.benchmarks.base import BenchmarkTask
    from alphadiana.harness.native import tree_digest
    from alphadiana.harness.pi.agent import PiAgent

    from alphahebe.integrations.apollo.skydiscover import ApolloPiTools
    from alphahebe.integrations.diana.provenance import verify_runtime

    tasks = {}
    checked = set()
    for cell in campaign["cells"]:
        row = cell["row"]
        settings = api["read"](Path(cell["settings_file"]))
        assert settings["solution_start"] == "best"
        assert settings["retry_solver_output"] and settings["retry_proposer_output"]
        assert settings["max_output_retries"] == 10
        limits = (16, 18) if row["suite"] == "math" else (32, 33)
        assert (settings["solver"]["max_tool_calls"], settings["solver"]["max_turns"]) == limits
        selector = (row["suite"], row["task"])
        if selector in checked:
            continue
        checked.add(selector)
        print("loading", selector, flush=True)
        if row["suite"] == "math":
            measurement = api["MathMeasurement"](row, settings, "offline-check")
            tasks[row["task"]] = {"seed_sha256": api["sha"](measurement.native.seed)}
        else:
            benchmark = ALEBenchBenchmark()
            (task,) = benchmark.load_tasks(
                settings["ale_benchmark"] | {"problem_ids": [row["task"]]}
            )
            assert task.metadata["public_seed_count"] == 50
            tasks[row["task"]] = task.metadata
    assert len(tasks) == 13
    fixture = runpy.run_path(
        "/data/release-user/hebe-skydiscover-apollo-pi.kMCleF/smoke/tests/integration/test_pi_mcp_tools.py"
    )["task_model"]
    results = []
    for harness in ("pi", "apollo_pi"):
        for suite in ("math", "ale"):
            print("native", harness, suite, flush=True)
            settings = api["read"](root / "settings" / f"{harness}-{suite}-seed-0.json")
            with TemporaryDirectory(prefix="hebe148-native-") as temporary:
                work = Path(temporary)
                candidate = work / "candidate"
                candidate.mkdir(mode=0o755)
                (candidate / "candidate.ts").write_text(
                    "export default function (pi) { "
                    "pi.on('before_agent_start', (event) => ({"
                    "systemPrompt: event.systemPrompt + ' HEBE148_CANDIDATE'})); }"
                )
                candidate.chmod(0o755)
                (candidate / "candidate.ts").chmod(0o644)
                if harness == "apollo_pi":
                    tool_name, arguments = "python_execute", {"code": "print(6 * 7)"}
                else:
                    tool_name, arguments = "bash", {"command": "printf HEBE148_TOOL_OK"}
                with fixture(tool_name, arguments) as (port, requests):
                    config = dict(settings["solver"])
                    config.pop("runtime_settings")
                    config.pop("bash_timeout")
                    config.update(
                        api_base=f"http://127.0.0.1:{port}/v1",
                        model="fixture",
                        api_key="fixture",
                        timeout=90,
                        candidate_root=str(candidate),
                        candidate_entry="candidate.ts",
                        candidate_digest=tree_digest(candidate),
                    )
                    tools = None
                    metadata = {}
                    if harness == "apollo_pi":
                        tools = ApolloPiTools(settings["apollo_pi"])
                        session = tools.session(str(work))
                        limit = config["max_tool_calls"]
                        session["max_calls"] = limit
                        args = session["server"]["args"]
                        args[args.index("--max-tool-calls") + 1] = str(limit)
                        config["tool_session"] = session
                        metadata["mcp_tool_grants"] = list(session["tool_ids"])
                    agent = PiAgent()
                    agent.setup(config)
                    try:
                        response = agent.solve(
                            BenchmarkTask(
                                "hebe148-native",
                                "Call the tool and return its result.",
                                None,
                                metadata=metadata,
                            )
                        )
                    except Exception as exc:
                        partial = getattr(exc, "partial_response", None)
                        if partial:
                            print(json.dumps(partial.metadata), flush=True)
                        raise
                    finally:
                        agent.teardown()
                    assert "HEBE148_CANDIDATE" in str(requests[0]["messages"])
                    budget = response.response_json["tool_budget"]
                    assert budget["max_tool_calls"] == config["max_tool_calls"]
                    assert budget["admitted"] == 1
                    if tools:
                        receipt = response.metadata["mcp_tool_session"]
                        assert receipt["max_calls"] == config["max_tool_calls"]
                        assert receipt["actual_calls"] == receipt["successful_calls"] == 1
                        assert "42" in response.answer
                    else:
                        assert "HEBE148_TOOL_OK" in response.answer
                    results.append(
                        {
                            "harness": harness,
                            "suite": suite,
                            "tools": config["max_tool_calls"],
                            "turns": config["max_turns"],
                            "admitted": budget["admitted"],
                        }
                    )
    api["save"](
        root / "preflight.json",
        {
            "runtime": verify_runtime(),
            "tasks": tasks,
            "native": results,
            "source_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")
            },
            "real_model_calls": 0,
        },
    )
    print(json.dumps({"cells": len(campaign["cells"]), "tasks": len(tasks), "native": results}))


if __name__ == "__main__":
    main()

"""Real Apollo MCP round trip checked against retained official public evidence.

Uses retained code and direct MCP calls: no model service or experiment solve.
The script is admitted by an explicit SHA in the owned workspace-transfer policy.
"""

import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".stage")
    stage.write_text(json.dumps(value, sort_keys=True))
    stage.replace(path)


def select_source(root):
    for p in sorted((root / "runs").glob("pi-ale-ahc011-*/measurement-*/solve-*/verdict.json")):
        verdict = json.loads(p.read_text())
        if verdict["reward"] is not None:
            generation = json.loads(
                (p.parent / f"attempt-{verdict['attempts_used']:04d}/generation.json").read_text()
            )
            return generation["source"], "ahc011", str(p)
    raise RuntimeError("A retained valid standard ALE program is required")


async def transfer(root, source, output):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from alphahebe.integrations.apollo.skydiscover import ApolloPiTools

    settings = json.loads((root / "settings/apollo_pi-ale-seed-0.json").read_text())
    tools = ApolloPiTools(settings["apollo_pi"])
    candidate = source + "\n// export-before " + "x" * 10000 + "\n"
    mutated = candidate.replace("export-before", "export-after") + "\n// bash-export\n"
    expected = source
    with TemporaryDirectory(prefix="hebe148-ale-work-") as directory:
        workspace = Path(directory)
        (workspace / "solution.cpp").write_text("// HEBE_PRIOR\nint main(){return 0;}\n")
        declaration = tools.session(directory)
        args = declaration["server"]["args"]
        args[args.index("--max-tool-calls") + 1] = "32"
        parameters = StdioServerParameters(
            command=declaration["server"]["command"],
            args=args,
            cwd=directory,
            env={"PATH": os.environ["PATH"]},
        )
        calls = []
        observed_sizes = []
        with (output / "mcp-stderr.log").open("w") as errors:
            async with (
                stdio_client(parameters, errlog=errors) as (reader, writer),
                ClientSession(reader, writer) as session,
            ):
                initialized = await session.initialize()
                catalog = await session.list_tools()
                assert {t.name for t in catalog.tools} == set(declaration["tool_ids"])
                for name, arguments in [
                    ("read", {"path": "/workspace/solution.cpp"}),
                    ("write", {"path": "/workspace/solution.cpp", "content": candidate}),
                    (
                        "edit",
                        {
                            "path": "/workspace/solution.cpp",
                            "edits": [{"oldText": "export-before", "newText": "export-after"}],
                        },
                    ),
                    (
                        "bash",
                        {"command": "printf '\\n// bash-export\\n' >> /workspace/solution.cpp"},
                    ),
                    ("write", {"path": "/workspace/solution.cpp", "content": source}),
                ]:
                    result = await session.call_tool(name, arguments)
                    calls.append({"name": name, "is_error": result.isError})
                    diagnostic = workspace / ".apollo-solution-export.json"
                    save(
                        output / f"call-{len(calls):02d}.json",
                        {
                            "name": name,
                            "is_error": result.isError,
                            "transfer": json.loads(diagnostic.read_text())
                            if diagnostic.exists()
                            else None,
                        },
                    )
                    if result.isError:
                        save(
                            output / "failed-transfer.json",
                            {
                                "tool_result": result.model_dump(),
                                "transfer": json.loads(diagnostic.read_text())
                                if diagnostic.exists()
                                else None,
                            },
                        )
                    assert not result.isError, str(result)
                    if name == "read":
                        assert "HEBE_PRIOR" in str(result)
                    current = (workspace / "solution.cpp").read_text()
                    observed_sizes.append(len(current.encode()))
                    if name == "write":
                        assert current == arguments["content"]
                    if name == "bash":
                        assert current == mutated
                assert (workspace / "solution.cpp").read_text() == expected
                receipt = json.loads((workspace / ".apollo-solution-export.json").read_text())
                assert receipt["status"] == "exported"
                assert receipt["sha256"] == hashlib.sha256(expected.encode()).hexdigest()
                assert max(observed_sizes) > 8192
                (output / "solution.cpp").write_text(expected)
                save(
                    output / "transfer.json",
                    {
                        "at": time.time(),
                        "calls": calls,
                        "observed_export_sizes": observed_sizes,
                        "tool_budget": 32,
                        "model_calls": 0,
                        "source_export": receipt,
                        "server": initialized.serverInfo.model_dump(),
                        "provider": tools.identity,
                    },
                )
    return expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    campaign = json.loads((root / "campaign.json").read_text())
    os.environ.update(
        PATH=str(root / "runtime-epoch3/bin") + ":/home/xiaofeng/.local/bin:/usr/bin:/bin",
        DOCKER_HOST="unix:///run/user/1003/h148-ale.sock",
        HEBE148_RUNTIME_ROOT=str(root),
        ALE_BENCH_DATA=campaign["ale_data"],
        ALE_BENCH_CACHE=str(root / "ale-cache"),
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    source, task, origin = select_source(root)
    exported = asyncio.run(transfer(root, source, output))
    print("MCP file round trip passed", flush=True)
    reference = json.loads(Path(origin).read_text())
    assert exported == source
    assert reference["source_sha256"] == hashlib.sha256(exported.encode()).hexdigest()
    assert reference["feedback"]["judge_result"] == "ACCEPTED"
    assert len(reference["judge"]["case_results"]) == 50
    save(output / "reference-verdict.json", reference)
    save(
        output / "complete.json",
        {
            "at": time.time(),
            "origin": origin,
            "raw_metric": reference["feedback"]["raw_metric"],
            "public_cases": 50,
            "model_calls": 0,
            "counts_as_experiment_solve": False,
            "official_validation": "reused_exact_source_evidence",
            "reference_sha256": hashlib.sha256(Path(origin).read_bytes()).hexdigest(),
        },
    )
    print("Exported bytes match the retained official 50-case ACCEPTED source", flush=True)


if __name__ == "__main__":
    main()

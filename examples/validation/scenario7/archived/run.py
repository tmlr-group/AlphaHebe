"""Predeclare and score the two archived, unpromoted artifacts without tuning."""

import argparse
import hashlib
import json
import runpy
import threading
from pathlib import Path

from alphahebe.integrations.providers.openai import OpenAIMessageLLM

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scorer-python", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    original = args.original.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    helpers = runpy.run_path(str(ROOT / "run.py"))
    dump, score, digest = (helpers[k] for k in ("dump", "score", "digest"))
    prior = json.loads((original / "manifest.json").read_text())
    for name, expected in prior["scripts"].items():
        assert digest((ROOT / name).read_bytes()) == expected, name
    protocol = prior["protocol"]
    protocol["limits"]["external"]["calls"] = 2
    protocol["limits"]["task"]["calls"] = 0
    protocol["limits"]["reflection"]["calls"] = 0
    protocol["limits"]["total_model_calls"] = 4
    protocol["limits"]["total_requested_output_tokens"] = 256
    candidates = {}
    for mode in protocol["modes"]:
        path = original / mode / "native/steps/step_0001/candidate_skill.md"
        content = path.read_text()
        assert content.strip() != protocol["seed_prompt"].strip()
        candidates[mode] = {"prompt": content, "sha256": digest(path.read_bytes())}
    manifest = {
        "schema": "alphahebe.scenario7.archived-proposals.v1",
        "original_manifest_sha256": digest((original / "manifest.json").read_bytes()),
        "script_sha256": digest(Path(__file__).read_bytes()),
        "protocol": protocol,
        "artifacts": candidates,
        "scope": "Archived unpromoted proposals; no optimization, selection, tuning or activation.",
        "budget": {"physical_calls": 4, "requested_output_tokens": 256, "wall_bound_s": 190},
        "execution_requested": args.execute,
    }
    # Recheck the separate installed evaluator against the original complete file map.
    import subprocess

    measured = json.loads(
        subprocess.check_output(
            [
                args.scorer_python,
                "-I",
                "-c",
                "import json,alphadiana;from alphacore.identity import measure_package;"
                'print(json.dumps(measure_package(alphadiana,"alphadiana")))',
            ],
            text=True,
            timeout=15,
        )
    )
    assert measured["record_verified"] and measured["files"] == prior["scorer"]["files"]
    manifest["scorer"] = measured
    dump(output / "manifest.json", manifest)
    if not args.execute:
        return
    guard = runpy.run_path(str(ROOT / "proxy.py"))["Guard"](
        protocol, prior["upstream"], output / "wire.jsonl"
    )
    server = guard.server()
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    results = []
    try:
        for mode in protocol["modes"]:
            guard.active = mode
            model = OpenAIMessageLLM(
                base_url=f"http://127.0.0.1:{server.server_port}/{mode}/external/v1",
                model=protocol["model"],
                max_tokens=64,
                request_timeout_s=20,
                enable_thinking=False,
            )
            try:
                for task in protocol["external"]:
                    answer = model.propose_observed_with_timeout(
                        [
                            {"role": "system", "content": candidates[mode]["prompt"]},
                            {"role": "user", "content": task["problem"]},
                        ],
                        timeout_s=20,
                    )
                    results.append(
                        {
                            "mode": mode,
                            "task_id": task["id"],
                            "answer": answer.text,
                            "score": score(args.scorer_python, task, answer.text),
                            "metadata": answer.backend_metadata,
                        }
                    )
                    dump(output / "results.json", results)
            finally:
                model.close()
    except Exception as exc:
        dump(output / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        guard.active = None
        server.shutdown()
        server.server_close()
        thread.join(timeout=20)
        assert not thread.is_alive()
    wire = [json.loads(line) for line in (output / "wire.jsonl").read_text().splitlines()]
    returned = [e for e in wire if e["status"] == "returned"]
    valid = (
        len(results) == len(returned) == 4
        and len(wire) == 8
        and all(
            e["response_status"] == 200
            and e["response"].get("choices")
            and all(c.get("finish_reason") == "stop" for c in e["response"]["choices"])
            for e in returned
        )
    )
    dump(
        output / "summary.json",
        {
            "valid": bool(valid),
            "results": results,
            "activation": "none",
            "physical_requests": sum(guard.counts.values()),
            "actual_completion_tokens": sum(
                e["response"]["usage"]["completion_tokens"] for e in returned
            ),
            "manifest_sha256": hashlib.sha256((output / "manifest.json").read_bytes()).hexdigest(),
        },
    )


if __name__ == "__main__":
    main()

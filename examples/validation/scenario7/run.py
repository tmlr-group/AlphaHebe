"""Stable external coordinator for one real reference/component comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.resources
import json
import os
import runpy
import subprocess
import sys
import threading
import time
from pathlib import Path

from alphacore.execution.owned_process import run_process_group

from alphahebe.integrations.providers.openai import OpenAIMessageLLM

ROOT = Path(__file__).resolve().parent


def digest(content):
    return hashlib.sha256(content).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def score(python, task, answer):
    completed = subprocess.run(
        [python, "-I", str(ROOT / "score_worker.py")],
        input=json.dumps({"task": task, "answer": answer}),
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    return json.loads(completed.stdout)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scorer-python", required=True)
    parser.add_argument("--upstream", default="http://127.0.0.1:18952/v1")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--model-receipt", type=Path, required=True)
    parser.add_argument("--package-receipt", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    # The committed recipe is fixed. An edited copy is a different experiment,
    # requiring a new source/manifest identity; the runner never resumes a run.
    assert protocol["limits"]["total_model_calls"] == 28
    assert protocol["modes"] == ["reference", "steps"]
    output = args.output.resolve()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    script_hashes = {p.name: digest(p.read_bytes()) for p in ROOT.iterdir() if p.is_file()}
    packages = {}
    for name in ("alphahebe", "alphadiana", "alphacore", "skillopt", "openai"):
        dist = importlib.metadata.distribution(name)
        record = dist.read_text("RECORD")
        packages[name] = {"version": dist.version, "record_sha256": digest((record or "").encode())}
    checked = score(args.scorer_python, {"id": "admission", "problem": "1+1", "gold": "2"}, "2")
    if checked != {"correct": True, "score": 1.0, "protocol": "apollo.integer_answer.v1"}:
        raise ValueError("independent scorer failed admission")
    scorer_identity = subprocess.check_output(
        [
            args.scorer_python,
            "-I",
            "-c",
            "import json,alphadiana;from alphacore.identity import measure_package;"
            "print(json.dumps(measure_package(alphadiana, 'alphadiana')))",
        ],
        text=True,
    )
    scorer = json.loads(scorer_identity)
    anchor = json.loads(
        importlib.resources.files("alphahebe.integrations.diana")
        .joinpath("provenance-anchor.json")
        .read_text()
    )
    if not scorer["record_verified"] or scorer["files"] != anchor["wheel_files"]:
        raise ValueError("Independent Diana scorer differs from the installed Hebe trusted anchor")
    manifest = {
        "protocol": protocol,
        "protocol_sha256": digest(protocol_bytes),
        "scripts": script_hashes,
        "packages": packages,
        "python": sys.version,
        "scorer": scorer,
        "upstream": args.upstream,
        "model_receipt": {
            "sha256": digest(args.model_receipt.read_bytes()),
            "content": json.loads(args.model_receipt.read_text()),
        },
        "package_receipt": {
            "sha256": digest(args.package_receipt.read_bytes()),
            "content": json.loads(args.package_receipt.read_text()),
        },
        "activation": "none",
        "execution_requested": args.execute,
    }
    dump(output / "manifest.json", manifest)
    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "prepared-only",
                    "manifest_sha256": digest((output / "manifest.json").read_bytes()),
                }
            )
        )
        return
    guard_type = runpy.run_path(str(ROOT / "proxy.py"))["Guard"]
    guard = guard_type(protocol, args.upstream, output / "wire.jsonl")
    server = guard.server()
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    outcomes = []
    try:
        for mode in protocol["modes"]:
            guard.active = mode
            directory = output / mode
            directory.mkdir(mode=0o700)
            recipe = {
                k: protocol[k]
                for k in (
                    "model",
                    "seed_prompt",
                    "training",
                    "selection",
                    "limits",
                    "seed",
                    "iterations",
                    "batch_size",
                )
            }
            request = {
                "mode": mode,
                "protocol_digest": manifest["protocol_sha256"],
                "recipe": recipe,
                "endpoint": f"http://127.0.0.1:{server.server_port}/{mode}",
                "scorer_python": str(Path(args.scorer_python).absolute()),
                "scorer_script": str(ROOT / "score_worker.py"),
                "output": str(directory),
            }
            dump(directory / "request.json", request)
            env = os.environ.copy()
            env.update(
                OPENAI_API_KEY="local",
                LITELLM_LOCAL_MODEL_COST_MAP="True",
                PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1",
            )
            started = time.monotonic()
            outcome = {"mode": mode, "status": "failed", "external": []}
            try:
                with (directory / "child.log").open("w") as log:
                    completed = run_process_group(
                        [
                            sys.executable,
                            "-I",
                            str(ROOT / "child.py"),
                            str(directory / "request.json"),
                        ],
                        env=env,
                        cwd=directory,
                        timeout=protocol["limits"]["child_wall_s"],
                        cleanup_timeout=10,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        on_spawn=lambda pid, directory=directory: dump(
                            directory / "child-process.json", {"pid": pid}
                        ),
                    )
                outcome["child_seconds"] = time.monotonic() - started
                if completed.returncode:
                    raise RuntimeError(
                        "fixed SkillOpt child failed; inspect retained native artifacts"
                    )
                selected = json.loads((directory / "result.json").read_text())
                outcome["selected_prompt_sha256"] = digest(selected["prompt"].encode())
                outcome["changed"] = selected["prompt"].strip() != protocol["seed_prompt"].strip()
                model = OpenAIMessageLLM(
                    base_url=request["endpoint"] + "/external/v1",
                    model=protocol["model"],
                    max_tokens=64,
                    request_timeout_s=20,
                    enable_thinking=False,
                )
                try:
                    for name, prompt in (
                        ("incumbent", protocol["seed_prompt"]),
                        ("selected", selected["prompt"]),
                    ):
                        for task in protocol["external"]:
                            answer = model.propose_observed_with_timeout(
                                [
                                    {"role": "system", "content": prompt},
                                    {"role": "user", "content": task["problem"]},
                                ],
                                timeout_s=20,
                            )
                            verdict = score(args.scorer_python, task, answer.text)
                            outcome["external"].append(
                                {
                                    "artifact": name,
                                    "task_id": task["id"],
                                    "answer": answer.text,
                                    "verdict": verdict,
                                    "metadata": answer.backend_metadata,
                                }
                            )
                            dump(directory / "external.json", outcome["external"])
                finally:
                    model.close()
                outcome["status"] = "completed"
            except Exception as exc:
                outcome["error"] = f"{type(exc).__name__}: {exc}"
            outcomes.append(outcome)
            dump(output / "outcomes.json", outcomes)
    finally:
        guard.active = None
        server.shutdown()
        server.server_close()
        thread.join(timeout=50)
        if thread.is_alive():
            raise RuntimeError("coordinator server failed cleanup")
    wire = (
        [json.loads(line) for line in (output / "wire.jsonl").read_text().splitlines()]
        if (output / "wire.jsonl").exists()
        else []
    )
    dispatched = [e for e in wire if e["status"] == "dispatched"]
    returned = [e for e in wire if e["status"] == "returned"]
    summary = {
        "outcomes": outcomes,
        "physical_requests": len(dispatched),
        "requested_output_tokens": sum(e["request"]["max_tokens"] for e in dispatched),
        "response_usage": [
            {"mode": e["mode"], "kind": e["kind"], "usage": e["response"].get("usage")}
            for e in returned
        ],
        "transport_failures": [
            e
            for e in wire
            if e["status"] in {"uncertain", "rejected"} or e.get("response_status", 200) != 200
        ],
        "activation": "none",
        "supervisor_files_unchanged": script_hashes
        == {p.name: digest(p.read_bytes()) for p in ROOT.iterdir() if p.is_file()},
    }
    summary["incomplete_responses"] = [
        {"mode": e["mode"], "kind": e["kind"], "ordinal": e["ordinal"], "response": e["response"]}
        for e in returned
        if not e["response"].get("choices")
        or any(c.get("finish_reason") != "stop" for c in e["response"]["choices"])
    ]
    summary["valid_comparison"] = (
        all(o["status"] == "completed" for o in outcomes)
        and not summary["transport_failures"]
        and not summary["incomplete_responses"]
        and len(returned) == len(dispatched)
        and summary["supervisor_files_unchanged"]
    )
    dump(output / "summary.json", summary)
    print(
        json.dumps(
            {
                "physical_requests": summary["physical_requests"],
                "requested_output_tokens": summary["requested_output_tokens"],
                "statuses": [o["status"] for o in outcomes],
            }
        )
    )


if __name__ == "__main__":
    main()

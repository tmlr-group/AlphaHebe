"""Exercise Apple Metal LoRA, checkpoint reload through Apollo, and Diana scoring.

Run offline with the installed providers and the apple-metal-sft extra:
    python examples/model_opt_methods/verify_apple_metal_sft.py /absolute/new/output
"""

import asyncio
import hashlib
import json
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import torch
from alphaapollo.execution import execute_problem
from alphaapollo.workflows.config import parse_run_config
from alphacore.inference.huggingface import HFServerActor
from alphadiana.benchmarks.base import BenchmarkTask
from alphadiana.harness.base import AgentResponse
from alphadiana.scorer.exact_match import ExactMatchScorer
from verify_sampling import create_tiny_checkpoint

from alphahebe.api import run_apple_metal_sft
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.huggingface.sft import MetalSFTCancelled
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


def template_ids(tokenizer, messages):
    values = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(values, "keys"):
        values = values["input_ids"]
    return list(values)


@contextmanager
def expect_error(error_type, message):
    try:
        yield
    except error_type as exc:
        assert message in str(exc)
    else:
        raise AssertionError(f"expected {error_type.__name__}")


def evaluate(output, name, checkpoint):
    directory = checkpoint.verify()
    ref_model, tokenizer = load_checkpoint(checkpoint)
    actor = HFServerActor(str(directory), trust_remote_code=False, dtype="float32", device="cpu")
    for key, value in ref_model.state_dict().items():
        torch.testing.assert_close(actor.model.state_dict()[key], value, rtol=0, atol=0)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert request["model"] == checkpoint.policy.weights_digest
            prompt = template_ids(tokenizer, request["messages"])

            async def generate():
                try:
                    return await actor.generate(
                        "metal-reload",
                        prompt_ids=prompt,
                        sampling_params={"max_new_tokens": 1, "temperature": 0.0},
                    )
                finally:
                    actor._exec.shutdown(wait=True)

            # This process admits one request. The scheduler belongs to this event loop.
            result = asyncio.run(generate())
            answer = tokenizer.decode(result.token_ids, skip_special_tokens=True)
            requests.append(
                {"weights": request["model"], "answer": answer, "tokens": result.token_ids}
            )
            payload = json.dumps(
                {
                    "id": "metal-reload",
                    "object": "chat.completion",
                    "created": 0,
                    "model": request["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": answer},
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt),
                        "completion_tokens": len(result.token_ids),
                        "total_tokens": len(prompt) + len(result.token_ids),
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        config = parse_run_config(
            {
                "version": 1,
                "workflow": {
                    "version": 1,
                    "name": "metal-reload",
                    "roles": [
                        {"id": "solver", "target": "solver", "system_prompt": "choose color"}
                    ],
                    "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                    "entry_step": "solve",
                    "transitions": [],
                },
                "dataset": {"path": "unused.jsonl", "format": "jsonl"},
                "runtimes": {
                    "solver": {
                        "type": "alphaapollo",
                        "options": {
                            "backend": {
                                "type": "openai_compatible",
                                "options": {
                                    "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                                    "api_key": "local",
                                    "max_retries": 0,
                                    "timeout": 10,
                                },
                            },
                            "model": checkpoint.policy.weights_digest,
                            "sampling": {"temperature": 0.0, "max_tokens": 1},
                            "max_turns": 1,
                        },
                    }
                },
                "verifiers": {},
                "environment": {"type": "text_only", "options": {}},
                "output": {"directory": str(output / name), "format": "jsonl"},
            },
            base_dir=output,
        )
        result = execute_problem(
            config, task_id="holdout", problem="choose color red", output_dir=output / name
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert result.status == "completed" and len(requests) == 1
    assert result.final_answer == requests[0]["answer"]
    task = BenchmarkTask("holdout", "choose color red", "blue")
    score = ExactMatchScorer().score(task, AgentResponse(answer=result.final_answer))
    return {
        "model": requests[0]["weights"],
        "answer": result.final_answer,
        "score": score.correct,
        "trajectory_sha256": hashlib.sha256(result.trajectory_path.read_bytes()).hexdigest(),
    }


def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(mode=0o700, parents=True)
    baseline = create_tiny_checkpoint(output / "baseline")
    base, tokenizer = load_checkpoint(baseline)
    plan = SamplingPlan("metal-1", baseline.policy, ("train-a", "train-b"), 1, 1, 1.0, 23)
    samples = []
    for task, prompt in zip(plan.task_ids, ("choose red", "choose blue"), strict=True):
        ids = template_ids(
            tokenizer,
            [{"role": "system", "content": "choose color"}, {"role": "user", "content": prompt}],
        )
        turn = TokenTurn(tuple(ids), (tokenizer.convert_tokens_to_ids("blue"),), (1,))
        samples.append(TrainingSample(plan.round_id, task, 0, baseline.policy, (turn,), 1.0, True))
    batch = SFTDataset(
        TrainingBatch(plan, tuple(samples)),
        SFTSelection("all_valid"),
        hashlib.sha256(b"synthetic fixed label oracle v1").hexdigest(),
    )
    path = output / "data.json"
    data = json.dumps(batch.to_dict()).encode()
    path.write_bytes(data)
    request = {
        "checkpoint": asdict(baseline),
        "batch_path": str(path),
        "batch_sha256": hashlib.sha256(data).hexdigest(),
        "output_dir": str(output / "trained"),
        "total_steps": 24,
        "learning_rate": 0.03,
        "max_sequence_length": 32,
        "seed": 23,
        "lora": [4, 8],
    }
    report = run_apple_metal_sft(request)
    interrupted = {**request, "output_dir": str(output / "interrupted")}
    polls = iter([False] * 7 + [True])
    with expect_error(MetalSFTCancelled, "after 7 steps"):
        run_apple_metal_sft(interrupted, cancelled=lambda: next(polls))
    assert (output / "interrupted/training-state.pt").is_file()
    assert not (output / "interrupted/result.json").exists()
    assert not (output / "interrupted/checkpoint").exists()
    with expect_error(ValueError, "resume request differs"):
        run_apple_metal_sft({**interrupted, "seed": 24}, resume=True)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, sys; from alphahebe.api import run_apple_metal_sft;"
            "run_apple_metal_sft(json.loads(sys.argv[1]), resume=True)",
            json.dumps(interrupted),
        ],
        check=True,
        timeout=120,
    )
    resumed_dir = Path(interrupted["output_dir"])
    resumed = json.loads((resumed_dir / "result.json").read_text())
    assert resumed["completed_steps"] == report["completed_steps"]
    torch.testing.assert_close(torch.tensor(resumed["losses"]), torch.tensor(report["losses"]))
    assert not (output / "interrupted/training-state.pt").exists()
    assert run_apple_metal_sft(interrupted, resume=True) == resumed
    (resumed_dir / "result.json").rename(resumed_dir / ".pending-result.json")
    assert run_apple_metal_sft(interrupted, resume=True) == resumed
    assert (resumed_dir / "result.json").is_file()
    full = run_apple_metal_sft(
        {**request, "output_dir": str(output / "full-weights"), "total_steps": 2, "lora": None}
    )
    assert full["completed_steps"] == 2
    ModelCheckpoint.from_dict(full["checkpoint"]).verify()
    candidate = ModelCheckpoint.from_dict(report["checkpoint"])
    after, _ = load_checkpoint(candidate)
    restored, _ = load_checkpoint(ModelCheckpoint.from_dict(resumed["checkpoint"]))
    for name, tensor in after.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], tensor)
    delta = max(
        (after.state_dict()[key] - value).abs().max().item()
        for key, value in base.state_dict().items()
    )
    assert delta > 0
    assert baseline.policy.tokenizer_digest == candidate.policy.tokenizer_digest
    assert baseline.policy.chat_template_digest == candidate.policy.chat_template_digest
    result = {
        "parameter_max_delta": delta,
        "training": report,
        "full_weights_training": full,
        "resume": {"cancelled_after": 7, "completed_steps": resumed["completed_steps"]},
        "baseline": evaluate(output, "base-run", baseline),
        "candidate": evaluate(output, "candidate-run", candidate),
        "scope": "synthetic supervised labels and held-out prompt; no scientific quality claim",
    }
    (output / "acceptance.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("parameter_max_delta", "baseline", "candidate")}))


if __name__ == "__main__":
    main()

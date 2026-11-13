"""Run two real CoDaPO policy updates on an Apple GPU using a tiny Llama."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.models.llama import Model, ModelArgs

SEED = 52
GROUP_SIZE = 64
LEARNING_RATE = 0.003
TEMPERATURE = 1.0
CLIP_RATIO = 0.2
TASKS = {
    "sum-0-1": (0, 1),
    "sum-1-1": (1, 1),
    "sum-1-2": (1, 2),
    "sum-2-2": (2, 2),
}
# BOS=0, plus=1, equals=2, and digit n=n+3. A response is one sampled token.
VOCAB_SIZE = 16


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def response_logprobs(model, prompts, actions):
    logits = model(prompts)[:, -1, :] / TEMPERATURE
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(log_probs, actions[:, None], axis=-1).squeeze(-1)


def collect(model, dispatch, step):
    prompt_rows, row_info = [], []
    for position, task in enumerate(dispatch):
        left, right = TASKS[task]
        prompt = [0, left + 3, 1, right + 3, 2]
        group = f"{step}:{position}"
        for sample in range(GROUP_SIZE):
            prompt_rows.append(prompt)
            row_info.append((task, f"{left}+{right}=", left + right + 3, group, sample))
    prompts = mx.array(prompt_rows, dtype=mx.int32)
    logits = model(prompts)[:, -1, :] / TEMPERATURE
    actions = mx.random.categorical(logits, axis=-1, key=mx.random.key(SEED + step))
    behavior = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    behavior = mx.take_along_axis(behavior, actions[:, None], axis=-1).squeeze(-1)
    old = response_logprobs(model, prompts, actions)
    mx.eval(actions, behavior, old)
    logprob_error = mx.max(mx.abs(old - behavior)).item()
    assert logprob_error <= 1e-6, logprob_error
    rows = []
    for info, prompt, action, generated, recomputed in zip(
        row_info,
        prompt_rows,
        actions.tolist(),
        behavior.tolist(),
        old.tolist(),
        strict=True,
    ):
        task, question, target, group, sample = info
        rows.append(
            {
                "task": task,
                "question": question,
                "group": group,
                "sample_index": sample,
                "prompt_tokens": prompt,
                "response_tokens": [action],
                "response_mask": [1],
                "expected_token": target,
                "success": action == target,
                "behavior_logprob": generated,
                "old_logprob": recomputed,
            }
        )
    return prompts, actions, old, rows, logprob_error


def policy_loss(model, prompts, actions, old_logprobs, advantages):
    new_logprobs = response_logprobs(model, prompts, actions)
    ratio = mx.exp(mx.clip(new_logprobs - old_logprobs, -20.0, 20.0))
    clipped_ratio = mx.clip(ratio, 1 - CLIP_RATIO, 1 + CLIP_RATIO)
    loss = mx.maximum(-advantages * ratio, -advantages * clipped_ratio)
    return mx.where(advantages < 0, mx.minimum(-3.0 * advantages, loss), loss).mean()


def update(model, optimizer, prompts, actions, old, values):
    advantages = mx.array(values, dtype=mx.float32)
    assert any(value != 0 for value in values)
    before = dict(tree_flatten(model.parameters()))
    loss_and_grad = nn.value_and_grad(model, policy_loss)
    loss, gradients = loss_and_grad(model, prompts, actions, old, advantages)
    gradient_norm = mx.sqrt(sum(mx.sum(grad * grad) for _, grad in tree_flatten(gradients))).item()
    assert math.isfinite(gradient_norm) and gradient_norm > 0
    optimizer.update(model, gradients)
    mx.eval(model.parameters(), optimizer.state)
    deltas = [value - before[name] for name, value in tree_flatten(model.parameters())]
    max_delta = max(mx.max(mx.abs(delta)).item() for delta in deltas)
    changed = sum(int(mx.sum(delta != 0).item()) for delta in deltas)
    assert math.isfinite(max_delta) and max_delta > 0 and changed > 0
    return {
        "loss_before": loss.item(),
        "loss_after_on_same_rollouts": policy_loss(model, prompts, actions, old, advantages).item(),
        "gradient_l2": gradient_norm,
        "max_abs_weight_delta": max_delta,
        "changed_parameters": changed,
        "changed_parameter_tensors": sum(bool(mx.any(delta != 0).item()) for delta in deltas),
        "max_abs_sample_logprob_delta": mx.max(
            mx.abs(response_logprobs(model, prompts, actions) - old)
        ).item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hebe-python", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()

    assert mx.metal.is_available(), "Apple Metal GPU is required"
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    args = ModelArgs(
        model_type="llama",
        hidden_size=32,
        num_hidden_layers=1,
        intermediate_size=64,
        num_attention_heads=4,
        rms_norm_eps=1e-5,
        vocab_size=VOCAB_SIZE,
    )
    model = Model(args)
    optimizer = optim.Adam(learning_rate=LEARNING_RATE)
    mx.eval(model.parameters())
    options.output.mkdir(parents=True, exist_ok=False)
    checkpoint = options.output / "initial.safetensors"
    model.save_weights(str(checkpoint))

    trace = {
        "codapo": {"percentile": 0.75, "repeat_count": 4, "weight_offset": 0.1},
        "steps": [],
    }
    trace_path = options.output / "rollouts.json"
    report = {
        "device": str(mx.default_device()),
        "mlx": mx.__version__,
        "seed": SEED,
        "group_size": GROUP_SIZE,
        "temperature": TEMPERATURE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "clip_ratio": CLIP_RATIO,
        "codapo": trace["codapo"],
        "model_config": vars(args),
        "parameters": sum(value.size for _, value in tree_flatten(model.parameters())),
        "initial_sha256": sha256(checkpoint),
        "v2_oracle_sha256": sha256(options.oracle),
        "steps": [],
    }
    dispatch = list(TASKS)
    for step in (0, 1):
        input_hash = sha256(checkpoint)
        prompts, actions, old, rows, logprob_error = collect(model, dispatch, step)
        trace["steps"].append({"dispatch": dispatch, "input_sha256": input_hash, "rows": rows})
        write_json(trace_path, trace)
        objective = subprocess.run(
            [
                str(options.hebe_python),
                "-I",
                str(Path(__file__).with_name("hebe_objective.py")),
                str(trace_path),
                str(options.oracle),
            ],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        weighted = json.loads(objective.stdout)
        groups = {}
        for row, weight in zip(rows, weighted["weights"], strict=True):
            group = groups.setdefault(
                row["group"],
                {"task": row["task"], "weight": weight, "successes": 0, "samples": 0},
            )
            group["samples"] += 1
            group["successes"] += int(row["success"])
        assert all(group["samples"] == GROUP_SIZE for group in groups.values())
        assert any(0 < group["successes"] < GROUP_SIZE for group in groups.values())
        if step == 0:
            selected = set(weighted["selected"])
            assert selected and selected < set(dispatch), "even step must select a strict subset"
            assert set(weighted["odd_dispatch"]) == selected
            assert len(weighted["odd_dispatch"]) == len(dispatch)
        else:
            assert set(dispatch) == selected
            assert input_hash == report["steps"][0]["output_sha256"]
        update_metrics = update(model, optimizer, prompts, actions, old, weighted["advantages"])
        checkpoint = options.output / f"after-step-{step}.safetensors"
        model.save_weights(str(checkpoint))
        output_hash = sha256(checkpoint)
        assert input_hash != output_hash
        reloaded = Model(args)
        reloaded.load_weights(str(checkpoint))
        reload_error = mx.max(mx.abs(model(prompts) - reloaded(prompts))).item()
        assert reload_error == 0.0
        model = reloaded
        report["steps"].append(
            {
                "step": step,
                "dispatch": dispatch,
                "groups": groups,
                "input_sha256": input_hash,
                "output_sha256": output_hash,
                "behavior_old_logprob_max_abs_error": logprob_error,
                "checkpoint_reload_max_abs_logit_error": reload_error,
                "v2_max_abs_error": weighted["v2_max_abs_error"],
                **weighted["metrics"],
                **update_metrics,
                **({"selected": weighted["selected"]} if step == 0 else {}),
            }
        )
        if step == 0:
            dispatch = weighted["odd_dispatch"]
    write_json(options.output / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

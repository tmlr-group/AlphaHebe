"""Bounded Apple Metal smokes for RewardFlow, OPD and offline DPO."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.llama import Model, ModelArgs

ROOT = Path(__file__).resolve().parent
REFERENCE_MANIFEST = ROOT.parents[2] / "docs/validation/mac-learning-51-53-54/manifest.json"
ARGS = ModelArgs(
    model_type="llama",
    hidden_size=32,
    num_hidden_layers=1,
    intermediate_size=64,
    num_attention_heads=4,
    rms_norm_eps=1e-5,
    vocab_size=16,
)
SEED = 52
EOS = 15


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(model, path):
    model.save_weights(str(path))
    return digest(path)


def reload(path):
    model = Model(ARGS)
    model.load_weights(str(path))
    mx.eval(model.parameters())
    return model


def oracle(method, payload, directory, stem):
    path = directory / f"{stem}.input.json"
    dump(path, payload)
    result = subprocess.run(
        [
            str(CPU_PYTHON),
            "-I",
            str(ROOT / "oracle.py"),
            method,
            str(path),
            str(REFERENCE_MANIFEST),
            str(REWARDFLOW_SOURCE or ""),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    result = json.loads(result.stdout)
    dump(directory / f"{stem}.oracle.json", result)
    return result


def logprobs(model, inputs, targets):
    logits = model(inputs)
    return mx.take_along_axis(
        logits - mx.logsumexp(logits, axis=-1, keepdims=True),
        targets[..., None],
        axis=-1,
    ).squeeze(-1)


def sample(model, prompts, key):
    logits = model(prompts)[:, -1, :]
    token = mx.random.categorical(logits, axis=-1, key=key)
    selected = mx.take_along_axis(logits, token[:, None], axis=-1).squeeze(-1)
    return token, selected - mx.logsumexp(logits, axis=-1)


def ppo(current, old, advantages, mask):
    ratio = mx.exp(mx.clip(current - old, -20, 20))
    raw = -advantages * ratio
    clipped = -advantages * mx.clip(ratio, 0.8, 1.2)
    loss = mx.maximum(raw, clipped)
    loss = mx.where(advantages < 0, mx.minimum(-3 * advantages, loss), loss)
    return (loss * mask).sum() / mask.sum()


def update(model, optimizer, objective):
    before = dict(tree_flatten(model.parameters()))
    loss, gradients = nn.value_and_grad(model, objective)(model)
    grad_l2 = mx.sqrt(sum(mx.sum(gradient**2) for _, gradient in tree_flatten(gradients))).item()
    assert math.isfinite(grad_l2) and grad_l2 > 0
    optimizer.update(model, gradients)
    mx.eval(model.parameters(), optimizer.state)
    deltas = [value - before[key] for key, value in tree_flatten(model.parameters())]
    max_delta = max(mx.max(mx.abs(delta)).item() for delta in deltas)
    assert math.isfinite(loss.item()) and max_delta > 0
    return {
        "loss": loss.item(),
        "gradient_l2": grad_l2,
        "weight_delta_max": max_delta,
        "changed_tensors": sum(bool(mx.any(delta != 0).item()) for delta in deltas),
    }


def publish(model, directory, stem, probe):
    path = directory / f"{stem}.safetensors"
    identity = save(model, path)
    loaded = reload(path)
    error = mx.max(mx.abs(loaded(probe) - model(probe))).item()
    assert error == 0
    return loaded, {"sha256": identity, "reload_logit_error": error}


def rewardflow(directory, initial):
    results = {}
    for arm in ("decay", "pagerank", "bfs_ppr", "sparse_grpo"):
        arm_dir = directory / arm
        arm_dir.mkdir()
        model = reload(initial)
        optimizer = optim.Adam(0.001)
        records = []
        input_hash = digest(initial)
        for step in range(2):
            task_ids = ["route-1"] * 48 + ["route-2"] * 48
            goal = np.array([1] * 48 + [2] * 48)
            prefix = mx.array([[0, 8, target] for target in goal.tolist()])
            first, first_logp = sample(model, prefix, mx.random.key(SEED + step * 2))
            states = mx.where(first % 4 == mx.array(goal.tolist()), 9, 10)
            next_prompt = mx.concatenate((prefix, first[:, None], states[:, None]), axis=-1)
            second, second_logp = sample(model, next_prompt, mx.random.key(SEED + step * 2 + 1))
            first_rows, second_rows = first.tolist(), second.tolist()
            success = (
                (np.array(first_rows) % 4 == goal) & (np.array(second_rows) % 4 == 0)
            ).tolist()
            trajectories = []
            for i, (task, succeeded) in enumerate(zip(task_ids, success, strict=True)):
                route_ok = first_rows[i] % 4 == goal[i]
                trajectories.append(
                    [
                        {
                            "uid": task,
                            "trajectory": str(i),
                            "anchor_obs": f"{task}:start",
                            "responses": str(first_rows[i]),
                            "active_masks": True,
                            "rewards": 0,
                            "episode_reward": float(succeeded),
                            "is_env_action_valid": first_rows[i] != EOS,
                        },
                        {
                            "uid": task,
                            "trajectory": str(i),
                            "anchor_obs": f"{task}:branch:{route_ok}",
                            "responses": str(second_rows[i]),
                            "active_masks": True,
                            "rewards": float(succeeded),
                            "episode_reward": float(succeeded),
                            "is_env_action_valid": second_rows[i] != EOS,
                        },
                        {
                            "uid": task,
                            "trajectory": str(i),
                            "anchor_obs": f"{task}:failed",
                            "active_masks": False,
                        },
                    ]
                )
            old = mx.stack((first_logp, second_logp), axis=1)
            mx.eval(old)
            result = oracle(
                "rewardflow",
                {
                    "trajectories": trajectories,
                    "successes": success,
                    "propagation": "decay" if arm == "sparse_grpo" else arm,
                    "input_sha256": input_hash,
                    "first_prompt_tokens": prefix.tolist(),
                    "second_prompt_tokens": next_prompt.tolist(),
                    "actions": [first_rows, second_rows],
                    "behavior_logprobs": old.tolist(),
                    "response_mask": [[1, 1]] * len(success),
                },
                arm_dir,
                f"step-{step}",
            )
            assert len(result["advantages"]) == 2 * len(success)
            if arm != "sparse_grpo":
                assert result["dense_nonzero_rows"] > 0
            values = result["sparse_advantages"] if arm == "sparse_grpo" else result["advantages"]
            advantages = mx.array(values).reshape(-1, 2)
            mask = mx.ones_like(advantages)

            def objective(
                policy,
                prefix=prefix,
                first=first,
                next_prompt=next_prompt,
                second=second,
                old=old,
                advantages=advantages,
                mask=mask,
            ):
                a = logprobs(policy, prefix, mx.broadcast_to(first[:, None], prefix.shape))[:, -1]
                b = logprobs(
                    policy,
                    next_prompt,
                    mx.broadcast_to(second[:, None], next_prompt.shape),
                )[:, -1]
                return ppo(mx.stack((a, b), axis=1), old, advantages, mask)

            metrics = update(model, optimizer, objective)
            model, checkpoint = publish(model, arm_dir, f"step-{step}", prefix)
            records.append(
                {
                    "successes": sum(success),
                    "episodes": len(success),
                    "training_rows": len(values),
                    "input_sha256": input_hash,
                    "used_dense_advantage": arm != "sparse_grpo",
                    "dense_nonzero_rows": result["dense_nonzero_rows"],
                    **result["metrics"],
                    **metrics,
                    **checkpoint,
                }
            )
            input_hash = checkpoint["sha256"]
        results[arm] = records
    starts = [records[0]["successes"] for records in results.values()]
    assert len(set(starts)) == 1
    assert results["decay"][0]["sha256"] != results["sparse_grpo"][0]["sha256"]
    return results


def addition_prompts():
    return [[0, a + 3, 1, b + 3, 2] for a, b in ((0, 1), (1, 1), (1, 2), (2, 2))]


def opd(directory, initial):
    teacher = reload(initial)
    prompts = mx.array(addition_prompts())
    labels = mx.array([4, 5, 6, 7])
    teacher_optimizer = optim.Adam(0.002)
    for _ in range(12):

        def sft(policy):
            return -logprobs(policy, prompts, mx.broadcast_to(labels[:, None], prompts.shape))[
                :, -1
            ].mean()

        update(teacher, teacher_optimizer, sft)
    teacher_path = directory / "teacher.safetensors"
    teacher_hash = save(teacher, teacher_path)
    assert teacher_hash != digest(initial)

    results = {}
    for use_task_rewards in (False, True):
        arm_dir = directory / ("task-plus-distill" if use_task_rewards else "distill-only")
        arm_dir.mkdir()
        student = reload(initial)
        optimizer = optim.Adam(0.001)
        records = []
        input_hash = digest(initial)
        for step in range(3):
            prompt = mx.repeat(prompts, 24, axis=0)
            expected = mx.repeat(labels, 24, axis=0)
            first, first_lp = sample(student, prompt, mx.random.key(SEED + 2 * step))
            second_prompt = mx.concatenate((prompt, first[:, None]), axis=-1)
            second, second_lp = sample(student, second_prompt, mx.random.key(SEED + 2 * step + 1))
            mask = mx.stack(
                (
                    mx.ones(first.shape, dtype=mx.bool_),
                    (first != EOS) & (mx.arange(len(first)) % 2 == 0),
                ),
                axis=1,
            )
            actions = mx.stack((first, mx.where(mask[:, 1], second, 0)), axis=1)
            old = mx.where(mask, mx.stack((first_lp, second_lp), axis=1), 0)
            success = (first == expected).tolist()
            assert int(mask.sum().item()) < mask.size

            def score(model, prompt=prompt, actions=actions, mask=mask):
                inputs = mx.concatenate((prompt, actions[:, :1]), axis=-1)
                targets = mx.concatenate((inputs[:, 1:], actions[:, 1:]), axis=-1)
                return mx.where(mask, logprobs(model, inputs, targets)[:, -2:], 0)

            reference = score(teacher)
            assert mx.max(mx.abs(score(student) - old)).item() < 2e-6
            common = {
                "teacher": reference.tolist(),
                "old": old.tolist(),
                "mask": mask.tolist(),
                "prompts": prompt.tolist(),
                "actions": actions.tolist(),
                "success": success,
                "groups": [str(i // 24) for i in range(len(success))],
                "use_task_rewards": use_task_rewards,
                "coefficient": 0.5,
                "input_sha256": input_hash,
                "teacher_sha256": teacher_hash,
            }
            coefficient = 0.5 if use_task_rewards else 1.0
            metrics = []
            for epoch in range(2):
                current = score(student)
                native = oracle(
                    "opd",
                    {**common, "current": current.tolist()},
                    arm_dir,
                    f"step-{step}-epoch-{epoch}",
                )
                task_adv = mx.array(native["task_advantages"])

                def terms(values, reference=reference, old=old, task_adv=task_adv, mask=mask):
                    k1 = mx.stop_gradient(mx.clip(reference - values, -10, 10))
                    return ppo(values, old, task_adv, mask), ppo(values, old, k1, mask)

                def composed(
                    values, use_task_rewards=use_task_rewards, coefficient=coefficient, terms=terms
                ):
                    task, distill = terms(values)
                    return (task if use_task_rewards else 0.0) + coefficient * distill

                task_loss, distill_loss = terms(current)
                loss, gradient = mx.value_and_grad(composed)(current)
                np.testing.assert_allclose(loss.item(), native["total"], atol=1e-6, rtol=1e-5)
                np.testing.assert_allclose(
                    np.array(gradient), native["gradient"], atol=1e-6, rtol=1e-5
                )
                task_grad, distill_grad = [
                    mx.grad(lambda v, i=i: terms(v)[i])(current) for i in (0, 1)
                ]
                np.testing.assert_allclose(
                    np.array(gradient),
                    np.array((task_grad if use_task_rewards else 0.0) + coefficient * distill_grad),
                    atol=1e-6,
                    rtol=1e-5,
                )
                assert mx.any(task_grad != 0).item() and mx.any(distill_grad != 0).item()
                drift = mx.max(mx.abs(mx.where(mask, current - old, 0))).item()
                if epoch == 1:
                    assert drift > 0.001
                metrics.append(
                    {
                        "task_ppo_loss": task_loss.item(),
                        "distillation_ppo_loss": distill_loss.item(),
                        "task_gradient_l2": mx.linalg.norm(task_grad.flatten()).item(),
                        "distill_gradient_l2": mx.linalg.norm(distill_grad.flatten()).item(),
                        "current_vs_old_logprob_max_delta": drift,
                        "native_loss_error": abs(loss.item() - native["total"]),
                        "native_gradient_max_error": float(
                            np.abs(np.array(gradient) - native["gradient"]).max()
                        ),
                        **update(student, optimizer, lambda policy: composed(score(policy))),
                    }
                )
            student, checkpoint = publish(student, arm_dir, f"step-{step}", prompt)
            records.append(
                {
                    "successful_responses": sum(success),
                    "responses": len(success),
                    "masked_tokens": int(mask.size - mask.sum().item()),
                    "input_sha256": input_hash,
                    "optimizer_updates": metrics,
                    **checkpoint,
                }
            )
            input_hash = checkpoint["sha256"]
        results[arm_dir.name] = records
    assert digest(teacher_path) == teacher_hash
    return {"teacher_sha256": teacher_hash, "arms": results}


def dpo(directory, initial):
    prompts = addition_prompts() + [[0, 3, 1, 3, 2], [0, 3, 1, 5, 2]]
    labels = [4, 5, 6, 7, 3, 5]
    pairs = [
        (prompt, [label, EOS], [label + 1] if i % 2 == 0 else [label - 1, EOS])
        for i, (prompt, label) in enumerate(zip(prompts, labels, strict=True))
    ]
    tokens, masks, lengths = [], [], []
    for prompt, chosen, rejected in pairs:
        for completion in (chosen, rejected):
            row = prompt + completion
            lengths.append(len(row))
            tokens.append(row + [0] * (7 - len(row)))
            masks.append([0] * len(prompt) + [1] * len(completion) + [0] * (7 - len(row)))
    token_ids, mask = mx.array(tokens), mx.array(masks)
    reference = reload(initial)
    policy = reload(initial)
    optimizer = optim.Adam(0.001)
    beta, smoothing = 0.2, 0.1

    def scores(model):
        token_logps = logprobs(model, token_ids[:, :-1], token_ids[:, 1:])
        sums = (token_logps * mask[:, 1:]).sum(axis=-1)
        return token_logps, sums

    frozen_tokens, frozen_sums = scores(reference)
    mx.eval(frozen_tokens, frozen_sums)

    def rows(token_logps):
        return [
            {"logps": values[: length - 1] + [0.0], "mask": m[:length]}
            for values, m, length in zip(token_logps.tolist(), masks, lengths, strict=True)
        ]

    dataset = directory / "preferences.json"
    dump(
        dataset,
        {
            "train_pairs": 4,
            "heldout_pairs": 2,
            "token_ids": tokens,
            "masks": masks,
            "reference_sha256": digest(initial),
            "reference_rows": rows(frozen_tokens),
        },
    )

    def losses(sums):
        rewards = beta * (sums - frozen_sums)
        margin = rewards[0::2] - rewards[1::2]
        loss = (1 - smoothing) * mx.logaddexp(0, -margin) + smoothing * mx.logaddexp(0, margin)
        return loss, margin

    def witness(model, stem):
        token_lp, sums = scores(model)
        expected = oracle(
            "dpo",
            {
                "policy": rows(token_lp),
                "reference": rows(frozen_tokens),
                "beta": beta,
                "label_smoothing": smoothing,
            },
            directory,
            stem,
        )
        loss, margins = losses(sums)
        for actual, key in (
            (sums, "policy"),
            (frozen_sums, "reference"),
            (loss, "losses"),
        ):
            np.testing.assert_allclose(np.array(actual), expected[key], atol=2e-6, rtol=1e-6)
        return {
            "train_loss": loss[:4].mean().item(),
            "heldout_loss": loss[4:].mean().item(),
            "train_margin": margins[:4].mean().item(),
            "heldout_margin": margins[4:].mean().item(),
            "train_preference_accuracy": (margins[:4] > 0).mean().item(),
            "heldout_preference_accuracy": (margins[4:] > 0).mean().item(),
        }

    before = witness(policy, "initial")
    records = []
    for i in range(3):
        metrics = update(policy, optimizer, lambda model: losses(scores(model)[1])[0][:4].mean())
        policy, checkpoint = publish(policy, directory, f"dpo-step-{i + 1}", token_ids)
        records.append({**metrics, **checkpoint, **witness(policy, f"dpo-step-{i + 1}")})
    assert digest(initial) == json.loads(dataset.read_text())["reference_sha256"]
    assert records[-1]["train_loss"] < before["train_loss"]

    # Hand off the exported MLX checkpoint to a fresh SFT model and optimizer.
    handoff_path = directory / "dpo-step-3.safetensors"
    consumer = reload(handoff_path)
    sft_tokens = token_ids[0:8:2]
    sft_mask = mask[0:8:2, 1:]
    sft_optimizer = optim.Adam(0.001)
    metrics = update(
        consumer,
        sft_optimizer,
        lambda model: (
            -(logprobs(model, sft_tokens[:, :-1], sft_tokens[:, 1:]) * sft_mask).sum()
            / sft_mask.sum()
        ),
    )
    _, final = publish(consumer, directory, "downstream-sft", sft_tokens)
    assert final["sha256"] != digest(handoff_path)
    return {
        "reference_sha256": digest(initial),
        "dataset_sha256": digest(dataset),
        "before": before,
        "dpo_updates": records,
        "sft_handoff": {
            "input_sha256": digest(handoff_path),
            **metrics,
            **final,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=("rewardflow", "opd", "dpo"))
    parser.add_argument("--rewardflow-source", type=Path)
    args = parser.parse_args()
    if args.method == "rewardflow" and args.rewardflow_source is None:
        parser.error("--rewardflow-source is required for RewardFlow")
    global CPU_PYTHON, REWARDFLOW_SOURCE
    CPU_PYTHON = args.cpu_python.absolute()
    if not CPU_PYTHON.is_file():
        parser.error("--cpu-python must point to the CPU environment interpreter")
    REWARDFLOW_SOURCE = (
        args.rewardflow_source.resolve(strict=True) if args.rewardflow_source else None
    )
    assert mx.metal.is_available()
    mx.set_default_device(mx.gpu)
    mx.random.seed(SEED)
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    initial = args.output / "initial.safetensors"
    model = Model(ARGS)
    mx.eval(model.parameters())
    save(model, initial)
    result = {"rewardflow": rewardflow, "opd": opd, "dpo": dpo}[args.method](args.output, initial)
    report = {
        "method": args.method,
        "mlx": mx.__version__,
        "device": str(mx.default_device()),
        "model_parameters": sum(value.size for _, value in tree_flatten(model.parameters())),
        "model_config": vars(ARGS),
        "seed": SEED,
        "seconds": perf_counter() - started,
        "initial_sha256": digest(initial),
        "result": result,
    }
    dump(args.output / "report.json", report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()

"""One isolated, fixed SkillOpt invocation. No protected holdout inputs."""

import json
import subprocess
import sys
from pathlib import Path

from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text


class ScoreUnavailable(BaseException):
    """Stop reference fallback from relabelling a scorer failure as zero."""


def main():
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text())
    if set(request) != {
        "mode",
        "protocol_digest",
        "recipe",
        "endpoint",
        "scorer_python",
        "scorer_script",
        "output",
    }:
        raise ValueError("child request contains unsupported or protected fields")
    recipe = request["recipe"]
    if set(recipe) != {
        "model",
        "seed_prompt",
        "training",
        "selection",
        "limits",
        "seed",
        "iterations",
        "batch_size",
    }:
        raise ValueError("child recipe contains unsupported or protected fields")
    mode = request["mode"]
    if mode not in {"reference", "steps"}:
        raise ValueError("unsupported SkillOpt recipe")
    output = request["output"]
    scores = []

    def score(instance, answer):
        try:
            result = subprocess.run(
                [request["scorer_python"], "-I", request["scorer_script"]],
                input=json.dumps({"task": instance, "answer": answer}),
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            verdict = json.loads(result.stdout)
            if (
                set(verdict) != {"score", "correct", "protocol"}
                or type(verdict["correct"]) is not bool
            ):
                raise ValueError("Invalid independent scorer response")
        except Exception as exc:
            (Path(output) / "scorer-failure.json").write_text(json.dumps({"error": str(exc)}))
            raise ScoreUnavailable("Independent scoring failed; no numeric fallback") from exc
        scores.append({"task": instance["id"], "answer": answer, "verdict": verdict})
        (Path(output) / "training-scores.json").write_text(json.dumps(scores, indent=2))
        return verdict["score"], "Diana integer verdict: " + str(verdict["correct"])

    task = OpenAIMessageLLM(
        base_url=request["endpoint"] + "/task/v1",
        model=recipe["model"],
        max_tokens=recipe["limits"]["task"]["max_tokens"],
        request_timeout_s=20,
        enable_thinking=False,
    )
    reflection = OpenAIMessageLLM(
        base_url=request["endpoint"] + "/reflection/v1",
        model=recipe["model"],
        max_tokens=recipe["limits"]["reflection"]["max_tokens"],
        request_timeout_s=45,
        enable_thinking=False,
    )
    try:
        best, result = optimize_text(
            seed_text=recipe["seed_prompt"],
            trainset=recipe["training"],
            valset=recipe["selection"],
            task_llm=task,
            reflection_llm=reflection,
            score_fn=score,
            budget=ComputeBudget(
                task_calls=6,
                reflection_calls=4,
                verify_calls=6,
                max_tokens=1024,
                wall_time_s=240,
                seed=recipe["seed"],
            ),
            steps=recipe["iterations"],
            batch_size=recipe["batch_size"],
            optimizer_config={"run_dir": str(Path(output) / "native"), "execution_mode": mode},
            run_identity={
                "protocol_digest": request["protocol_digest"],
                "mode": mode,
                "scorer": "separate-installed-diana-integer",
            },
        )
        (Path(output) / "result.json").write_text(
            json.dumps({"prompt": best, "result": result}, indent=2)
        )
    finally:
        task.close()
        reflection.close()


if __name__ == "__main__":
    main()

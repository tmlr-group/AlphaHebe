"""Add authorized solution history to Diana's original SkyDiscover projection."""

import json
from dataclasses import replace

from alphadiana.benchmarks.registry import register_benchmark
from alphadiana.benchmarks.skydiscover.problems import EvoXProblemsBenchmark

NAME = "hebe_math_round"


@register_benchmark(NAME)
class MathRoundBenchmark(EvoXProblemsBenchmark):
    name = NAME
    requires_serial_execution = True

    def load_tasks(self, config):
        config = dict(config)
        self.continuation = config.pop("hebe_continuation", None)
        judge_timeout = config.pop("hebe_evaluator_timeout", None)
        tasks = super().load_tasks(config)
        if len(tasks) != 1:
            raise ValueError("A math evolution block requires exactly one task")
        if judge_timeout is not None:
            if type(judge_timeout) is not int or judge_timeout < 1:
                raise ValueError("Math evaluator timeout must be a positive integer")
            tasks = [
                replace(
                    tasks[0], metadata={**tasks[0].metadata, "evaluator_timeout": judge_timeout}
                )
            ]
        return tasks

    def public_task(self, task):
        public = super().public_task(task)
        if self.continuation is None:
            return public
        value = self.continuation
        if (
            set(value) != {"task_id", "source", "score", "correct"}
            or value["task_id"] != task.task_id
        ):
            raise ValueError("Math continuation differs from the bound task")
        source = value["source"]
        if source is not None and (not isinstance(source, str) or len(source.encode()) > 1048576):
            raise ValueError("Math continuation source exceeds its bound")
        guidance = "\n\nContinue this solution search using only the public feedback below."
        if source:
            guidance += "\nBest valid solution so far:\n" + source
        else:
            guidance += "\nNo valid incumbent yet; use the original seed above."
        guidance += "\nPublic feedback: " + json.dumps(
            {key: value[key] for key in ("score", "correct")}, allow_nan=False
        )
        return replace(public, problem=public.problem + guidance)

"""Run with a separately installed Diana; no Hebe imports or model calls."""

import json
import sys

from alphadiana.benchmarks.base import BenchmarkTask
from alphadiana.harness.base import AgentResponse
from alphadiana.scorer.integer import IntegerAnswerScorer


def main():
    request = json.loads(sys.stdin.read())
    if set(request) != {"task", "answer"}:
        raise ValueError("unsupported scorer request")
    task = request["task"]
    score = IntegerAnswerScorer().score(
        BenchmarkTask(task["id"], task["problem"], task["gold"]),
        AgentResponse(answer=request["answer"]),
    )
    if score.correct is None or score.score is None:
        raise ValueError("Diana returned an unscoreable result; do not convert it to zero")
    print(
        json.dumps(
            {"correct": score.correct, "score": score.score, "protocol": "apollo.integer_answer.v1"}
        )
    )


if __name__ == "__main__":
    main()

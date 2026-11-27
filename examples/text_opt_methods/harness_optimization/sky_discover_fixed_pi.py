"""Run or resume one 18-solve Fixed Pi control for SkyDiscover."""

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    # Preserve direct script invocation without shadowing an installed Hebe.
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from examples.text_opt_methods.harness_optimization.skydiscover.rounds import (  # noqa: E402
    METRICS,
    run_fixed_pi,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=METRICS, required=True)
    parser.add_argument("--skydiscover", type=Path, required=True)
    parser.add_argument("--solver-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_fixed_pi(
        task_id=args.task,
        repository=args.skydiscover,
        output=args.output,
        solver=json.loads(args.solver_config.read_text()),
        api_key=os.environ["SKYDISCOVER_SOLVER_API_KEY"],
    )


if __name__ == "__main__":
    main()

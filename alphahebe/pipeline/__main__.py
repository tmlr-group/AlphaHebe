"""Run a complete declared pipeline: python -m alphahebe.pipeline recipe.yaml."""

from __future__ import annotations

import argparse
import json

from alphahebe.pipeline.config import load_pipeline_config
from alphahebe.pipeline.runtime import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe")
    parser.add_argument(
        "--validate", action="store_true", help="Compile configuration without effects"
    )
    args = parser.parse_args()
    config = load_pipeline_config(args.recipe)
    result = config.identity if args.validate else run_pipeline(config)
    print(json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

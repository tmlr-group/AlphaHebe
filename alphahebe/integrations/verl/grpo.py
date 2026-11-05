"""Historical module export for alphahebe.backends.verl.grpo."""

if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    from alphahebe.backends.verl.grpo import run_request

    run_request(json.loads(Path(sys.argv[1]).read_text()))
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.verl.grpo")

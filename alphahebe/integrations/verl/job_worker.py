"""Historical module export for alphahebe.backends.verl.job_worker."""

if __name__ == "__main__":
    import json
    import signal
    import sys
    from pathlib import Path

    from alphahebe.backends.verl.job_worker import _cancel, run_job

    signal.signal(signal.SIGTERM, _cancel)
    run_job(json.loads(Path(sys.argv[1]).read_text()))
else:
    import sys
    from importlib import import_module

    sys.modules[__name__] = import_module("alphahebe.backends.verl.job_worker")

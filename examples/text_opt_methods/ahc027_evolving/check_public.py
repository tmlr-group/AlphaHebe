"""Run a workspace candidate on the five search-visible public inputs."""

import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path


def check(candidate, case, output, error):
    def limit_output():
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_048_576, 1_048_576))

    try:
        with case.open("rb") as source, output.open("wb") as result, error.open("wb") as stderr:
            process = subprocess.run(
                [sys.executable, str(candidate)],
                stdin=source,
                stdout=result,
                stderr=stderr,
                timeout=2,
                preexec_fn=limit_output,
            )
    except subprocess.TimeoutExpired:
        return False, "time limit exceeded"
    if process.returncode:
        with error.open(encoding="utf-8", errors="replace") as stderr:
            return False, stderr.read(512).strip() or f"exit {process.returncode}"
    result = subprocess.run(
        ["./tester", str(case), str(output)], text=True, capture_output=True, timeout=3
    )
    score = re.fullmatch(r"Score = (\d+)\s*", result.stderr)
    if result.returncode or not score:
        return False, (result.stderr or "tester returned no score").strip()[:512]
    return True, int(score[1])


def main():
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python3 check_public.py [candidate.py]")
    candidate = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("solution.py")
    if not candidate.is_file() or candidate.name != str(candidate):
        raise SystemExit("Pass a Python filename in the current workspace")
    scores = []
    with tempfile.TemporaryDirectory(dir=".") as scratch:
        output = Path(scratch) / "output.txt"
        error = Path(scratch) / "stderr.txt"
        for seed in range(5):
            accepted, result = check(candidate, Path(f"public-{seed}.in"), output, error)
            print(f"seed {seed} | {'AC' if accepted else 'FAIL'} | {result}")
            if accepted:
                scores.append(result)
    if len(scores) != 5:
        raise SystemExit(1)
    print(f"5/5 AC | total dirt {sum(scores)}")


if __name__ == "__main__":
    main()

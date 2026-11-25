"""Run a workspace candidate on the five search-visible public inputs."""

import argparse
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path


def check(candidate, case, output, error):
    try:
        with case.open("rb") as source, output.open("wb") as result, error.open("wb") as stderr:
            process = subprocess.run(
                [sys.executable, str(candidate)],
                stdin=source,
                stdout=result,
                stderr=stderr,
                timeout=2,
                close_fds=False,
            )
    except subprocess.TimeoutExpired:
        return False, "time limit exceeded"
    if process.returncode:
        with error.open(encoding="utf-8", errors="replace") as stderr:
            return False, stderr.read(512).strip() or f"exit {process.returncode}"
    result = subprocess.run(
        ["./tester", str(case), str(output)],
        text=True,
        capture_output=True,
        timeout=3,
        close_fds=False,
    )
    score = re.fullmatch(r"Score = (\d+)\s*", result.stderr)
    if result.returncode or not score:
        return False, (result.stderr or "tester returned no score").strip()[:512]
    return True, int(score[1])


def score_all(candidate, scratch):
    scores = []
    print(f"Checking {candidate.name}")
    for seed in range(5):
        accepted, result = check(
            candidate, Path(f"public-{seed}.in"), scratch / "output.txt", scratch / "stderr.txt"
        )
        print(f"seed {seed} | {'AC' if accepted else 'FAIL'} | {result}")
        if accepted:
            scores.append(result)
    if len(scores) != 5:
        return None
    print(f"5/5 AC | total dirt {sum(scores)}")
    return sum(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, nargs="?", default=Path("solution.py"))
    parser.add_argument(
        "--adopt",
        action="store_true",
        help="Replace solution.py only if the candidate improves and passes",
    )
    args = parser.parse_args()
    candidate = args.candidate
    incumbent = Path("solution.py")
    if not candidate.is_file() or candidate.name != str(candidate):
        parser.error("Pass a Python filename in the current workspace")
    if args.adopt and candidate == incumbent:
        parser.error("Use a separate filename for a proposed solution")
    # OpenCode's macOS shell stalls on Python's fork path. Establish the inherited
    # size limit here so child launches can use posix_spawn without pre-exec work.
    _, hard_limit = resource.getrlimit(resource.RLIMIT_FSIZE)
    limit = min(1_048_576, hard_limit) if hard_limit != resource.RLIM_INFINITY else 1_048_576
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    with tempfile.TemporaryDirectory(dir=".") as workspace:
        scratch = Path(workspace)
        source = candidate.read_bytes()
        candidate_copy = scratch / "candidate.py"
        candidate_copy.write_bytes(source)
        new_score = score_all(candidate_copy, scratch)
        if not args.adopt:
            return 0 if new_score is not None else 1
        old_score = score_all(incumbent, scratch) if incumbent.is_file() else None
        if new_score is not None and (old_score is None or new_score < old_score):
            replacement = scratch / "replacement.py"
            replacement.write_bytes(source)
            replacement.replace(incumbent)
            print("Adopted candidate as solution.py")
        else:
            print("Kept solution.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

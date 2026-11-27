"""Compare evolving harness guidance with fixed guidance on public ahc027."""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path

from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark
from alphadiana.benchmarks.ale_native import NativeALEProfile
from alphadiana.harness.opencode.agent import OpenCodeAgent
from alphadiana.harness.pi.agent import PiAgent
from solver import (
    EVOLVING_SYSTEM,
    MAX_CANDIDATE_CHECKS,
    MODEL,
    OUTPUT,
    ROUTE_SEARCH_SYSTEM,
    STEPS,
    SYSTEM,
    THINKING,
    TURN_TIMEOUT,
    Gateway,
    best_accepted,
    run_round,
    save,
    sha,
    validate_route_source,
    wrappers,
)

from alphahebe.integrations.diana.runtime.provenance import verify_runtime

HARNESS_GUIDANCE = (
    "Start by reading solution.py and checking it on the public sample. Keep a "
    "runnable legal fallback. "
    "Use the prior feedback and tool results to make a small measurable improvement. "
    "Test the proposed route before deciding which complete implementation to submit."
)
ARMS = ("opencode", "pi")


class PublicJudge:
    def __init__(self, native, task):
        self.profile = NativeALEProfile(native)
        self.task = task
        if task.metadata["native_profile_digest"] != self.profile.digest:
            raise ValueError("Public task and judge have different native profiles")
        data = json.loads(self.asset("data.json"))
        self.seeds = data["seeds"]["public_lite"]
        self.full_seeds = data["seeds"]["public"]
        if self.seeds != [0, 1, 2, 3, 4] or not set(self.seeds) <= set(self.full_seeds):
            raise ValueError("Public search seed set changed")

    def asset(self, name):
        with zipfile.ZipFile(self.profile.archive) as archive:
            (member,) = (path for path in archive.namelist() if path.split("/")[-1] == name)
            return archive.read(member)

    def __call__(self, source, *, lite=True):
        receipt = self.profile.invoke(
            "score", lite_version=lite, code=source, evaluation_mode="public", timeout=160
        )
        if receipt["source_sha256"] != sha(source):
            raise RuntimeError("The public judge did not score the bound source")
        if lite and receipt["public_seeds_digest"] != self.task.metadata["public_seeds_digest"]:
            raise RuntimeError("Official public search seeds changed")
        cases = receipt["result"]["case_results"]
        seeds = self.seeds if lite else self.full_seeds
        return {
            **receipt["metadata"],
            "source_sha256": receipt["source_sha256"],
            "reward": receipt["score"],
            "evaluation_mode": "public",
            "cases": [
                {
                    "seed": seed,
                    "judge_result": case["judge_result"],
                    "absolute_score": case["absolute_score"],
                    "message": case["message"],
                }
                for seed, case in zip(seeds, cases, strict=True)
            ],
        }

    def heldout(self, source):
        result = self(source, lite=False)
        cases = [case for case in result["cases"] if case["seed"] not in self.seeds]
        accepted = [case["absolute_score"] for case in cases if case["judge_result"] == "ACCEPTED"]
        return {
            "case_count": len(cases),
            "accepted": len(accepted),
            "absolute_score": sum(accepted) if len(accepted) == len(cases) else None,
        }

    def search_fixtures(self):
        """Materialize only search-visible seeds before tools can run."""
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "seeds.txt").write_text("".join(f"{seed}\n" for seed in self.seeds))
            subprocess.run(
                [str(self.profile.tools["gen"]), "seeds.txt", "--dir", "inputs"],
                cwd=root,
                timeout=15,
                check=True,
                capture_output=True,
            )
            cases = sorted((root / "inputs").glob("*.txt"))
            fixtures = [
                (f"public-{seed}.in", case.read_bytes(), 0o400)
                for seed, case in zip(self.seeds, cases, strict=True)
            ]
        tool = Path(__file__).with_name("check_public.py").read_bytes()
        return [("check_public.py", tool, 0o400), *fixtures]


class Experiment:
    def __init__(
        self,
        config,
        run,
        *,
        proposal_rounds,
        seed,
        deadline,
        from_incumbent=False,
        search_routes=False,
        solver_steps=None,
        confirmation_reserve=0,
    ):
        self.root = run
        self.config = config
        self.deadline = deadline - confirmation_reserve
        self.confirmation_deadline = deadline
        self.proposal_rounds = proposal_rounds
        self.seed = seed
        self.from_incumbent = from_incumbent
        self.steps = solver_steps or (7 if from_incumbent else STEPS)
        self.turn_timeout = TURN_TIMEOUT * self.steps // STEPS
        self.guidance = (
            "Compare the candidate's total dirt with the parent score in the prompt. "
            "Use the remaining tool calls to debug a failed validation or refine the candidate."
            if from_incumbent
            else HARNESS_GUIDANCE
        )
        native = config["native"]
        tool_bin = Path(native["python"] if search_routes else sys.executable).parent
        os.environ["PATH"] = f"{native['node_bin']}:{tool_bin}:/usr/bin:/bin:/usr/sbin:/sbin"
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        os.environ["HEBE_AHC027_API_KEY"] = "keyless"
        self.provenance = verify_runtime()
        with closing(
            http.client.HTTPConnection("127.0.0.1", config["model_port"], timeout=10)
        ) as model_conn:
            model_conn.request("GET", "/v1/models")
            models = json.loads(model_conn.getresponse().read())["data"]
        (model,) = (row for row in models if row["id"] == MODEL)
        if model["max_model_len"] != 262144:
            raise ValueError("Both harnesses require the main Qwen context of 262144")
        self.model = model
        benchmark = ALEBenchBenchmark()
        evaluation = copy.deepcopy(config["evaluation"])
        scorer_config = evaluation["scorer_config"]
        benchmark_config = evaluation["benchmark_config"]
        if scorer_config["evaluation_mode"] != "public" or benchmark_config["problem_ids"] != [
            "ahc027"
        ]:
            raise ValueError("The campaign only admits public ahc027")
        for section in (scorer_config, benchmark_config):
            section["native"]["python"] = sys.executable
        (task,) = benchmark.load_tasks(benchmark_config)
        self.problem = benchmark.public_task(task)
        self.judge = PublicJudge(scorer_config["native"], task)
        self.swarm = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        self.endpoint = f"http://127.0.0.1:{self.swarm.server_port}/v1"
        wrapper, oc_root, pi_root, sandbox, self.opencode_version = wrappers(
            run, self.endpoint, native
        )
        self.scratch = {"opencode": oc_root, "pi": pi_root}
        common = {
            "model": MODEL,
            "api_base": self.endpoint,
            "api_key": "keyless",
            "max_tokens": OUTPUT,
        }
        context = model["max_model_len"]
        # The gateway owns the request cap. OpenCode's own last step inserts a
        # recap instruction that conflicts with the route submission protocol.
        self.opencode_steps = self.steps + 1 if search_routes else self.steps
        self.agents = {
            "opencode": common
            | {
                "controller_mode": "host",
                "opencode_bin": str(wrapper),
                "context_limit": context,
                "enable_thinking": True,
                "tool_call": True,
                "output_limit": OUTPUT,
                "temperature": config["sampling"]["temperature"],
                "top_p": config["sampling"]["top_p"],
                "agent_md_content": f"---\nmode: primary\nsteps: {self.opencode_steps}\n"
                'permission:\n  "*": deny\n'
                "  read: allow\n  write: allow\n  edit: allow\n  bash: allow\n"
                "---\nUse the supplied scratch workspace for code and tests.\n",
            },
            "pi": common
            | {
                "runtime": "process",
                "process_root": str(pi_root),
                "pi_bin": native["pi"],
                "disable_tools": False,
                "context_window": context,
                "max_turns": self.steps,
                "reasoning": "medium",
                "thinking_budget": THINKING,
                "sampling_params": config["sampling"],
                "macos_sandbox": sandbox,
                "model_compat": {
                    "thinkingFormat": "qwen-chat-template",
                    "thinkingTokenBudgetField": "thinking_budget",
                },
            },
        }
        self.solver_settings = {
            "rounds": proposal_rounds + 1,
            "steps": self.steps,
            "submission_file": "candidate.py" if from_incumbent else "solution.py",
            "seed": seed,
            "sampling": config["sampling"],
            "deadline": self.deadline,
            "model_port": config["model_port"],
            "fixtures": [
                ("sample.in", self.judge.asset("example_input.txt"), 0o400),
                ("tester", self.judge.profile.tools["tester"].read_bytes(), 0o500),
            ],
        }
        self.solver_system = EVOLVING_SYSTEM if from_incumbent else SYSTEM
        self.public_check = from_incumbent or config.get("public_check", False)
        if self.public_check:
            self.solver_settings["fixtures"].extend(self.judge.search_fixtures())
        if self.public_check and not from_incumbent:
            self.solver_system += (
                " Run `python3 check_public.py solution.py` for per-seed and total scores on "
                "the five public search inputs. Write a possible improvement to candidate.py. "
                "Use `python3 check_public.py candidate.py --adopt` to compare both programs "
                "and keep the improved candidate only if it passes all five cases. "
                "Preserve solution.py until that comparison. "
                "Reply FILE_READY when the selected program is already in solution.py."
            )
        self.reference = None
        warm_code = Path(config["warm_start"]).read_text().strip()
        if search_routes:
            template = Path(__file__).with_name("route_portfolio.py").read_text().strip()
            validate_route_source(template, template)
            self.reference = self.measure_warm(warm_code, "original verified DFS")
            warm_code = template
            self.solver_settings["route_template"] = template
            self.solver_system = ROUTE_SEARCH_SYSTEM
            self.guidance = (
                "The existing DFS order already covers all cells. Vary the rooted traversal and "
                "legal shortcuts. Compare exact scores and keep a measured improvement."
            )
        self.warm = self.measure_warm(warm_code, "common warm-start fixture")
        self.thread = threading.Thread(target=self.swarm.serve_forever, daemon=True)
        self.thread.start()

    def measure_warm(self, source, origin):
        score = self.judge(source)
        if score["judge_result"] != "ACCEPTED":
            raise ValueError("Warm-start program did not pass all search seeds")
        return {
            "round": 0,
            "source": source,
            "source_sha256": sha(source),
            "judge_result": score["judge_result"],
            "absolute_score": score["absolute_score"],
            "case_count": 5,
            "public_case_costs": score["cases"],
            "reward": score["reward"],
            "seconds": 0.0,
            "model_requests": 0,
            "submission_origin": origin,
        }

    def close(self):
        self.swarm.shutdown()
        self.thread.join()
        self.swarm.server_close()

    def remaining(self):
        return self.deadline - time.monotonic()

    def solve(self, arm, guidance, rows, directory):
        remaining = int(self.remaining())
        if remaining < 20:
            raise TimeoutError("Campaign wall budget exhausted before a new solver trial")
        agent = {"opencode": OpenCodeAgent, "pi": PiAgent}[arm]()
        system_prompt = self.solver_system + "\n\n" + guidance
        agent.setup(
            self.agents[arm]
            | {
                "system_prompt": system_prompt,
                "timeout": min(self.turn_timeout, remaining),
            }
        )
        directory.mkdir(exist_ok=True)
        number = rows[-1]["round"] + 1 if rows else 1
        (directory / f"harness-{number:02d}.txt").write_text(guidance + "\n")
        try:
            return run_round(
                arm,
                number,
                agent,
                self.problem,
                self.judge,
                self.solver_settings | {"system_prompt": system_prompt},
                rows,
                directory,
                self.scratch[arm],
            )
        finally:
            agent.teardown()


def controls(experiment, arms, *, steps, cold_start=False):
    receipts = {}
    for arm in arms:
        directory = (
            experiment.root
            / ("evolving" if cold_start or experiment.from_incumbent else "control")
            / arm
        )
        directory.mkdir(parents=True)
        rows = [] if cold_start else [experiment.warm]
        for _ in range(steps):
            experiment.solve(arm, experiment.guidance, rows, directory)
        receipts[arm] = rows
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--proposal-rounds", type=int, default=3)
    parser.add_argument("--wall-seconds", type=int, required=True)
    parser.add_argument("--arm", choices=("both", *ARMS), default="both")
    parser.add_argument(
        "--method",
        choices=("all", "gepa", "aflow", "control", "baseline", "evolving"),
        default="all",
    )
    parser.add_argument(
        "--baseline", type=Path, help="Use the measured first solver round of this run"
    )
    parser.add_argument("--baseline-seed", type=int, help="Seed of the shared measured ancestor")
    parser.add_argument(
        "--from-incumbent",
        action="store_true",
        help="Start evolving from a shared verified program and keep the best accepted parent",
    )
    parser.add_argument(
        "--search-routes",
        action="store_true",
        help="Tune the fixed ahc027 route portfolio from its deterministic DFS scaffold",
    )
    parser.add_argument("--solver-steps", type=int, choices=range(3, 8))
    parser.add_argument("--confirmation-reserve", type=int, default=0)
    args = parser.parse_args()
    if args.wall_seconds < 60 or args.proposal_rounds < 1:
        parser.error("Require a positive search and wall budget")
    if not 0 <= args.confirmation_reserve <= args.wall_seconds - 60:
        parser.error("Confirmation reserve must leave at least 60 seconds for search")
    if args.from_incumbent and args.method != "evolving" and not args.search_routes:
        parser.error("An optimizer campaign with --from-incumbent requires --search-routes")
    if args.search_routes and not args.from_incumbent:
        parser.error("--search-routes requires --from-incumbent")
    if args.solver_steps is not None and not args.from_incumbent:
        parser.error("--solver-steps requires --from-incumbent")
    if args.baseline_seed is not None and not (args.baseline and args.search_routes):
        parser.error("--baseline-seed requires a saved route baseline")
    deadline = time.monotonic() + args.wall_seconds
    args.output.mkdir(parents=True, mode=0o700)
    config = json.loads(args.config.read_text())
    experiment = Experiment(
        config,
        args.output.resolve(),
        proposal_rounds=args.proposal_rounds,
        seed=args.seed,
        deadline=deadline,
        from_incumbent=args.from_incumbent,
        search_routes=args.search_routes,
        solver_steps=args.solver_steps,
        confirmation_reserve=args.confirmation_reserve,
    )
    try:
        save(
            experiment.root / "frozen.json",
            {
                "schema": 1,
                "model": experiment.model,
                "sampling": config["sampling"],
                "seed": args.seed,
                "steps_per_solver": experiment.steps,
                "opencode_native_steps": experiment.opencode_steps,
                "output_tokens": OUTPUT,
                "thinking_budget": THINKING,
                "target_timeout": experiment.turn_timeout,
                "method": args.method,
                "arm": args.arm,
                "proposal_rounds": args.proposal_rounds,
                "wall_seconds": args.wall_seconds,
                "confirmation_reserve": args.confirmation_reserve,
                "search_public_seeds": experiment.judge.seeds,
                "public_check": experiment.public_check,
                "submission_file": experiment.solver_settings["submission_file"],
                "max_in_round_candidate_checks": MAX_CANDIDATE_CHECKS if args.from_incumbent else 0,
                "workspace_fixtures": {
                    name: hashlib.sha256(data).hexdigest()
                    for name, data, _mode in experiment.solver_settings["fixtures"]
                },
                "private_cases_scored": 0,
                "warm": experiment.warm,
                "route_search": args.search_routes,
                "baseline": str(args.baseline.resolve()) if args.baseline else None,
                "baseline_seed": args.seed if args.baseline_seed is None else args.baseline_seed,
                "reference": experiment.reference,
                "opencode_version": experiment.opencode_version,
                "diana": experiment.provenance,
                "judge_identity": experiment.judge.profile.identity,
                "config_sha256": sha(args.config.read_text()),
                "source_sha256": {
                    p.name: sha(p.read_text()) for p in Path(__file__).parent.glob("*.py")
                },
                "git_sha": subprocess.check_output(
                    ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], text=True
                ).strip(),
                "adoption": (
                    "Each round inherits the best accepted program, keeping the earlier on ties."
                    if args.from_incumbent
                    else "Each solver round inherits the latest accepted program "
                    "and all prior public verdicts. Before the first acceptance, the latest "
                    "submitted source, if available, is staged for repair."
                ),
            },
        )
        arms = ARMS if args.arm == "both" else (args.arm,)
        if args.method == "baseline":
            controls(experiment, arms, steps=1)
        elif args.method == "evolving":
            rows = controls(
                experiment,
                arms,
                steps=args.proposal_rounds + 1,
                cold_start=not args.from_incumbent,
            )
            summary = {}
            for arm, history in rows.items():
                measured = [row for row in history if row["round"] > 0]
                summary[arm] = {
                    "rounds": len(measured),
                    "judged_rounds": sum(row["case_count"] is not None for row in measured),
                    "best_score": measured[-1]["best_score_so_far"],
                    "model_requests": sum(row["model_requests"] for row in measured),
                }
            save(experiment.root / "summary.json", summary)
            if args.from_incumbent:
                finalists = {arm: best_accepted(results) for arm, results in rows.items()}
                unique = {
                    row["source_sha256"]: row["source"]
                    for row in (experiment.warm, *finalists.values())
                }
                if experiment.reference:
                    unique[experiment.reference["source_sha256"]] = experiment.reference["source"]
                scores = {
                    digest: experiment.judge.heldout(source) for digest, source in unique.items()
                }
                save(
                    experiment.root / "heldout.json",
                    {
                        "baseline": scores[experiment.warm["source_sha256"]],
                        **(
                            {"reference": scores[experiment.reference["source_sha256"]]}
                            if experiment.reference
                            else {}
                        ),
                        "finalists": {
                            arm: {
                                "round": row["round"],
                                "source_sha256": row["source_sha256"],
                                **scores[row["source_sha256"]],
                            }
                            for arm, row in finalists.items()
                        },
                    },
                )
        else:
            from search import run_campaign

            run_campaign(experiment, arms, args.method, args.baseline)
        save(experiment.root / "complete.json", {"status": "complete"})
    except BaseException as exc:
        save(experiment.root / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        experiment.close()


if __name__ == "__main__":
    main()

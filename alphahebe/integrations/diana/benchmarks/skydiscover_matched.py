"""Issue #151 matched SkyDiscover experiments with a durable solver budget."""

from __future__ import annotations

import json

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.evidence.search import SearchNoSubmission, SearchTrialFeedback
from alphahebe.integrations.diana.benchmarks.skydiscover_rounds import (
    DEFAULT_MAX_OUTPUT_RETRIES,
    SkyDiscoverMeasurement,
    run_fixed_pi,
    run_owner,
    summarize,
)
from alphahebe.integrations.diana.pi_workflow import _extension_source
from alphahebe.integrations.openai import OpenAIMessageLLM
from alphahebe.integrations.source_search import validate_prompt_text
from alphahebe.integrations.structured_chat import parse_proposal
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.search.sampling import MessageLLMResult
from alphahebe.search.trials import TrialBudget

METHODS = ("fixed_pi", "gepa", "meta_harness", "aflow", "skillopt", "textgrad")
OUTER_STEPS = 5
SOLVES_PER_HARNESS = 3
NO_SCORE = -1e30  # Required by the optimizer API; never a reported verifier score.


def read_json(path):
    return json.loads(path.read_text())


def journal(path, identity, *, owner=SearchJournal):
    return owner(path, identity, resume=path.exists())


class GEPAJournal(SearchJournal):
    def call(self, request, execute, *, reconcile=None):
        from dataclasses import asdict

        def interrupted(saved):
            return {
                "request": saved,
                "result": asdict(MessageLLMResult("", "", {"outcome": "interrupted_dispatch"})),
            }

        return super().call(
            request,
            execute,
            reconcile=interrupted if request.get("kind") == "reflection" else reconcile,
        )


def _artifact_bindings(method, artifact):
    if method in {"gepa", "textgrad"}:
        return {"prompt": artifact}
    if method == "meta_harness":
        return {"extension": artifact}
    if method == "aflow":
        return {"extension": _extension_source(artifact["config"]["pi_workflow"], 18)}
    if method == "skillopt" and artifact.strip():
        instruction = json.dumps("\n\nGuidance from the current skill:\n" + artifact)
        return {
            "extension": "export default function (pi) {"
            " pi.on('before_agent_start', (event) => ({"
            f" systemPrompt: event.systemPrompt + {instruction} }})); }}"
        }
    return {}


class Measurements:
    """Assign one budgeted three-solve measurement to each distinct harness."""

    def __init__(self, root, measurement, method, identity):
        self.root, self.measurement, self.method = root, measurement, method
        self.index_path = root / "measurements.json"
        self.identity = identity
        if self.index_path.is_file():
            self.state = read_json(self.index_path)
            if digest(self.state["identity"]) != digest(identity):
                raise ValueError("SkyDiscover arm binding changed after dispatch")
        else:
            self.state = {"identity": identity, "entries": []}
            write_json(self.index_path, self.state)
        self.cache = {}
        self.requests = []

    def read(self, artifact):
        key = digest(artifact)
        entries = self.state["entries"]
        if key not in entries:
            if len(entries) == 1 + OUTER_STEPS:
                raise RuntimeError("Exceeded the six distinct harness measurement budget")
            entries.append(key)
            write_json(self.index_path, self.state)
        self.requests.append(key)
        if key not in self.cache:
            root = self.root / f"measurement-{entries.index(key):02d}"
            rows, best = self.measurement.measure(
                root, slots=SOLVES_PER_HARNESS, **_artifact_bindings(self.method, artifact)
            )
            traces = []
            for index, row in enumerate(rows, 1):
                folder = root / f"solve-{index:02d}"
                if "attempts_used" in row:
                    folder /= f"attempt-{row['attempts_used']:04d}"
                path = folder / "generation.json"
                generation = read_json(path) if path.is_file() else {}
                response = generation.get("response", {})
                traces.append(
                    {
                        "round": index,
                        "source": generation.get("source"),
                        "problem": generation.get("problem"),
                        "verdict": row["feedback"],
                        "trajectory": response.get("trajectory", []),
                        "finish_reason": response.get("finish_reason"),
                        "token_usage": response.get("token_usage", {}),
                        "tool_budget": response.get("response_json", {}).get("tool_budget"),
                        "wall_time_sec": response.get("wall_time_sec", 0),
                    }
                )
            self.cache[key] = {"key": key, "rows": rows, "best": best, "traces": traces}
            write_json(root / "public.json", self.cache[key])
        return self.cache[key]

    def seen(self, artifact):
        return digest(artifact) in self.cache

    def finished(self):
        return [self.cache[key] for key in self.state["entries"]]


def _fitness(block, *, combined=False):
    if block["best"] is None:
        return NO_SCORE
    verdict = block["best"]["verdict"]
    return verdict["feedback"]["metrics"]["combined_score"] if combined else verdict["reward"]


def _gepa(
    start,
    measurements,
    reflection,
    seed,
    root,
    *,
    replay_original_feedback=False,
    retry_proposer_output=False,
    max_output_retries=DEFAULT_MAX_OUTPUT_RETRIES,
):
    from alphahebe.search.compute import ComputeBudget
    from alphahebe.text_opt_methods.gepa.workflow import GEPAWorkflowOptimizer

    class Trials:
        trials_used = 0

        @staticmethod
        def run(candidate, *, candidate_id, **_):
            if not candidate.strip():
                return SearchTrialFeedback(candidate_id, digest(candidate), NO_SCORE)
            block = measurements.read(candidate)
            # Preserve an already paid original-format baseline reflection.
            # Other measurements use bounded verifier feedback.
            rounds = (
                block["traces"]
                if replay_original_feedback and candidate == start
                else [
                    {
                        "round": trace["round"],
                        "verdict": trace["verdict"],
                        "finish_reason": trace["finish_reason"],
                        "source_excerpt": (trace["source"] or "")[:4096],
                    }
                    for trace in block["traces"]
                ]
            )
            return SearchTrialFeedback(
                candidate_id, block["key"], _fitness(block), diagnostics={"rounds": rounds}
            )

    def replace_prompt(_parent, prompt):
        if retry_proposer_output:
            try:
                text = validate_prompt_text(prompt)
            except (ValueError, UnicodeError) as exc:
                raise CandidateValidationError("Invalid GEPA prompt") from exc
            if not text:
                raise CandidateValidationError("Empty GEPA prompt")
        return prompt

    workflow = GEPAWorkflowOptimizer(
        read_prompt=lambda candidate: candidate,
        replace_prompt=replace_prompt,
        candidate_digest=digest,
        reflection_llm=reflection,
        steps=OUTER_STEPS,
        compute_budget=ComputeBudget.from_config(
            {
                "task_calls": 32,
                "max_tokens": 131072,
                "verify_calls": 32,
                "reflection_calls": None if retry_proposer_output else OUTER_STEPS,
                "seed": seed,
                "wall_time_s": None,
            }
        ),
        optimizer_config={"reflection_strategy": "standard", "reflection_minibatch_size": 1},
        journal=journal(root / "method-journal.json", measurements.identity, owner=GEPAJournal),
        run_identity=measurements.identity,
        feedback=lambda evidence: evidence.diagnostics,
        retry_rejected_proposals=retry_proposer_output,
        max_proposal_retries=max_output_retries,
    )
    return workflow.optimize(start, budget=TrialBudget(32), run_trial=Trials()).search_record


class _MetaExtension:
    def __init__(self, *, seen=None):
        self.seen = seen

    @staticmethod
    def files(candidate):
        return {"candidate.ts": candidate}

    @staticmethod
    def candidate_digest(candidate):
        return digest(candidate)

    def rebuild(self, parent, files):
        if set(files) != {"candidate.ts"}:
            raise CandidateValidationError("Only candidate.ts is mutable")
        candidate = files["candidate.ts"]
        try:
            checked = validate_prompt_text(candidate)
        except (ValueError, UnicodeError) as exc:
            raise CandidateValidationError("Invalid Pi extension source") from exc
        if not checked or checked == parent.strip():
            raise CandidateValidationError("Pi extension did not change")
        if self.seen is not None and self.seen(candidate):
            raise CandidateValidationError("Duplicate extension")
        return candidate


def _meta(
    start,
    measurements,
    proposer_config,
    root,
    *,
    retry_proposer_output=False,
    max_output_retries=DEFAULT_MAX_OUTPUT_RETRIES,
):
    from alphahebe.integrations.pi.proposer import PiCodeProposer
    from alphahebe.text_opt_methods.meta_harness import MetaHarnessOptimizer

    proposer_config = {**proposer_config, "api_reference": "pi"}
    proposer = PiCodeProposer(workspace=root / "proposer", **proposer_config)

    class Trials:
        trials_used = 0

        @staticmethod
        def run(candidate, *, candidate_id, parent_id):
            if parent_id is not None and measurements.seen(candidate):
                raise SearchNoSubmission("Duplicate extension")
            block = measurements.read(candidate)
            if block["best"] is None:
                raise SearchNoSubmission(json.dumps(block["traces"]))
            value = _fitness(block)
            return SearchTrialFeedback(
                candidate_id,
                block["key"],
                value,
                diagnostics={
                    "per_task": {measurements.measurement.task.task_id: value},
                    "rounds": block["traces"],
                },
            )

    def reconcile(saved):
        from alphahebe.text_opt_methods.meta_harness.contracts import ProposalRequest

        request = ProposalRequest(**saved["input"])
        directory = proposer.workspace / f"iteration-{request.iteration:06d}"
        status_path = directory / "status.json"
        status = read_json(status_path) if status_path.is_file() else {}
        if status.get("status") == "complete":
            result = parse_proposal((directory / "proposal.json").read_text(), request)
            result["interaction"] = {
                "session": str(directory),
                "usage": status["usage"],
                "recovered_from_checked_delivery": True,
            }
        else:
            result = {
                "proposal_failure": {
                    "kind": "interrupted_dispatch",
                    "interaction": {"session": str(directory)},
                }
            }
        return {"request": saved, "result": result}

    method = MetaHarnessOptimizer(
        artifact_adapter=_MetaExtension(seen=measurements.seen if retry_proposer_output else None),
        proposer=proposer,
        objective=(
            "Improve the selected SkyDiscover metric with a general Pi extension change. "
            "The same candidate starts from the task seed and uses three consecutive solves."
        ),
        iterations=OUTER_STEPS,
        allow_unscored_baseline=True,
        reconcile_proposal=reconcile,
        retry_rejected_proposals=retry_proposer_output,
        max_proposal_retries=max_output_retries,
        journal=journal(root / "method-journal.json", measurements.identity),
    )
    return method.optimize(start, budget=TrialBudget(6), run_trial=Trials()).search_record


def run_cell(*, task_id, method, repository, output, settings, api_key):
    retry_solver_output = settings.get("retry_solver_output", False)
    retry_proposer_output = settings.get("retry_proposer_output", False)
    for option, value in (
        ("retry_solver_output", retry_solver_output),
        ("retry_proposer_output", retry_proposer_output),
    ):
        if type(value) is not bool:
            raise ValueError(f"{option} must be a boolean")
    max_output_retries = settings.get("max_output_retries", DEFAULT_MAX_OUTPUT_RETRIES)
    if type(max_output_retries) is not int or max_output_retries < 0:
        raise ValueError("max_output_retries must be a nonnegative integer")
    apollo_pi = settings.get("apollo_pi")
    fixed_method = "fixed_apollo_pi" if apollo_pi is not None else "fixed_pi"
    if method not in (fixed_method, *METHODS[1:]):
        raise ValueError(f"Unsupported SkyDiscover method {method!r} for {fixed_method}")
    solver = settings["solver"]
    if method == fixed_method:
        return run_fixed_pi(
            task_id=task_id,
            repository=repository,
            output=output,
            solver=solver,
            api_key=api_key,
            retry_solver_output=retry_solver_output,
            max_output_retries=max_output_retries,
            apollo_pi=apollo_pi,
        )
    measurement = SkyDiscoverMeasurement(
        task_id=task_id,
        repository=repository,
        solver=solver,
        api_key=api_key,
        retry_solver_output=retry_solver_output,
        max_output_retries=max_output_retries,
        apollo_pi=apollo_pi,
    )
    with run_owner(output) as output:
        identity = measurement.binding | {"method": method, "recipe": settings}
        measurements = Measurements(output, measurement, method, identity)
        reflection_options = settings["reflection"]
        if retry_proposer_output:
            reflection_options = reflection_options | {"allow_missing_output": True}
        reflection = OpenAIMessageLLM(**reflection_options)
        start = solver["system_prompt"]
        if method == "gepa":
            details = _gepa(
                start,
                measurements,
                reflection,
                settings["seed"],
                output,
                replay_original_feedback=settings.get("gepa_feedback_projection") == "original",
                retry_proposer_output=retry_proposer_output,
                max_output_retries=max_output_retries,
            )
        elif method == "meta_harness":
            details = _meta(
                "export default function (_pi: unknown) {}\n",
                measurements,
                settings["meta_harness"],
                output,
                retry_proposer_output=retry_proposer_output,
                max_output_retries=max_output_retries,
            )
        else:
            from alphahebe.integrations.diana.benchmarks.skydiscover_methods import run_method

            details = run_method(method, start, measurements, reflection, settings, output)
        write_json(output / "method.json", dict(details))
        blocks = measurements.finished()
        best = max(
            (block["best"] | {"measurement_id": block["key"]} for block in blocks if block["best"]),
            default=None,
            key=lambda entry: entry["verdict"]["reward"],
        )
        rows = [row for block in blocks for row in block["rows"]]
        return summarize(
            output,
            task_id=task_id,
            method=method,
            measurement=measurement,
            rows=rows,
            best=best,
        )

"""Historical #151 method schedules, with explicit block-count configuration.

Run only in the frozen historical wheel environment recorded by campaign.json.
This preserves the prior GEPA and Meta-Harness implementations for comparison.
"""

import json

from alphahebe._internal.json_file import digest
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.evidence.search import SearchNoSubmission, SearchTrialFeedback
from alphahebe.integrations.diana.benchmarks.skydiscover_matched import (
    DEFAULT_MAX_OUTPUT_RETRIES,
    GEPAJournal,
    _fitness,
    _MetaExtension,
    journal,
    read_json,
)
from alphahebe.integrations.source_search import validate_prompt_text
from alphahebe.integrations.structured_chat import parse_proposal
from alphahebe.search.trials import TrialBudget

NO_SCORE = -1e30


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
        steps=measurements.outer_steps,
        compute_budget=ComputeBudget.from_config(
            {
                "task_calls": 32,
                "max_tokens": 131072,
                "verify_calls": 32,
                "reflection_calls": None if retry_proposer_output else measurements.outer_steps,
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
            "Improve this task's selected public metric with a general Pi extension change. "
            "Each candidate receives three consecutive solves, starting from the run-wide "
            "best valid solution and public feedback. Only newly evaluated solves "
            "determine its score."
        ),
        iterations=measurements.outer_steps,
        allow_unscored_baseline=True,
        reconcile_proposal=reconcile,
        retry_rejected_proposals=retry_proposer_output,
        max_proposal_retries=max_output_retries,
        journal=journal(root / "method-journal.json", measurements.identity),
    )
    return method.optimize(
        start, budget=TrialBudget(1 + measurements.outer_steps), run_trial=Trials()
    ).search_record

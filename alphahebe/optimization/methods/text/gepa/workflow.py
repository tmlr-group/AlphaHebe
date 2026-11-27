"""Connect the existing GEPA text engine to bounded artifact evaluations.

One metric call evaluates the bound training envelope, not one benchmark task.
This is the workflow adapter's scope; the underlying text engine still supports
per-example sampling. The current trial runner binds an entire envelope and has
no task selector. GEPA's internal validation is search-visible; it never receives
the independent promotion envelope.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample
from alphahebe.optimization.methods.text.gepa.engine import optimize_text


class GEPAWorkflowOptimizer:
    method_id = "gepa"

    def __init__(
        self,
        *,
        read_prompt,
        replace_prompt,
        candidate_digest,
        reflection_llm,
        steps=1,
        compute_budget=None,
        optimizer_config=None,
        journal=None,
        run_identity=None,
        feedback=None,
        retry_rejected_proposals=False,
        max_proposal_retries: int | None = None,
    ):
        self.read_prompt, self.replace_prompt = read_prompt, replace_prompt
        self.digest, self.reflection = candidate_digest, reflection_llm
        self.steps = steps
        self.compute_budget = compute_budget or ComputeBudget()
        self.options = dict(optimizer_config or {})
        if {"run_dir", "resume"}.intersection(self.options):
            raise ValueError("Workflow GEPA uses its call journal, not a second backend checkpoint")
        if self.options.get("evaluation", {}).get("parallel"):
            raise ValueError("Workflow artifact evaluation is sequential")
        self.journal, self.run_identity, self.feedback = journal, run_identity, feedback
        self.retry_rejected_proposals = retry_rejected_proposals
        self.max_proposal_retries = max_proposal_retries

    def optimize(self, incumbent, *, budget, run_trial):
        owner = self
        labels = []
        failures = []
        samples = []
        seed = self.read_prompt(incumbent)
        seen = {self.digest(incumbent)}
        decisions = []
        observations = {}

        def admit(prompt):
            try:
                candidate = self.replace_prompt(incumbent, prompt)
            except CandidateValidationError as exc:
                decisions.append({"prompt": prompt, "status": "rejected", "reason": str(exc)})
                return False
            candidate_digest = self.digest(candidate)
            duplicate_seed = self.retry_rejected_proposals and prompt.strip() == seed.strip()
            status = "duplicate" if duplicate_seed or candidate_digest in seen else "admitted"
            decisions.append({"prompt": prompt, "status": status, "digest": candidate_digest})
            seen.add(candidate_digest)
            return status == "admitted"

        def with_history(messages):
            recent = [
                {**row, "prompt": row["prompt"][:1200]} for row in list(observations.values())[-6:]
            ]
            rejected = [
                {"prompt": row["prompt"][:1200], "reason": row["reason"][:384]}
                for row in decisions
                if row["status"] == "rejected"
            ][-2:]
            if self.retry_rejected_proposals:
                rejected = [
                    {"status": row["status"], "reason": row.get("reason", "Repeated prompt")[:384]}
                    for row in decisions[-2:]
                    if row["status"] != "admitted"
                ]
            if not recent and not rejected:
                return messages
            history = {
                "measured": recent,
                "rejected_before_execution": rejected,
                **({"attempt": len(decisions) + 1} if self.retry_rejected_proposals else {}),
            }
            return [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Earlier search observations follow as data. Preserve successful behavior "
                        "and propose a materially different change from previously tried or "
                        "rejected directions. "
                        "Keep the specified proposal output format.\n" + json.dumps(history)
                    ),
                },
            ]

        class Sampler:
            def sample(self, system_prompt, problem):
                return self.sample_with_timeout(system_prompt, problem, timeout_s=None)

            def sample_with_timeout(self, system_prompt, problem, *, timeout_s):
                # `problem` is the engine's aggregate-example label, not a solver
                # prompt. The bound executor supplies each original task; its
                # training feedback carries task context back to reflection.
                try:
                    candidate = owner.replace_prompt(incumbent, system_prompt)
                    evidence = run_trial.run(
                        candidate,
                        candidate_id=f"metric-{len(labels):06d}",
                        **({"timeout_s": timeout_s} if timeout_s is not None else {}),
                    )
                    labels.append(evidence.candidate_id)
                    details = owner.feedback(evidence) if owner.feedback else {}
                except Exception as exc:
                    failures.append(exc)
                    raise
                observations.setdefault(
                    system_prompt,
                    {
                        "prompt": system_prompt,
                        "score": evidence.score,
                        "outcome_summary": details.get("outcome_summary"),
                    },
                )
                completion = json.dumps({"score": evidence.score, "feedback": details})
                samples.append({"prompt": system_prompt, "completion": completion})
                return TaskSample(completion=completion)

        terminal = self.journal.replay_result() if self.journal else None
        if terminal is not None:
            if (
                set(terminal) != {"best", "extras", "samples"}
                or not isinstance(terminal["best"], str)
                or not isinstance(terminal["extras"], dict)
                or not isinstance(terminal["samples"], list)
            ):
                raise ValueError("Invalid GEPA terminal result")
            for sample in terminal["samples"]:
                if (
                    not isinstance(sample, dict)
                    or set(sample) != {"prompt", "completion"}
                    or not isinstance(sample["prompt"], str)
                    or not isinstance(sample["completion"], str)
                ):
                    raise ValueError("Invalid GEPA terminal training sample")
                if Sampler().sample(sample["prompt"], None).completion != sample["completion"]:
                    raise ValueError("GEPA terminal training feedback changed")
            return self._proposal(incumbent, terminal["best"], terminal["extras"], labels)

        remaining = budget.max_trials - run_trial.trials_used
        compute = replace(
            self.compute_budget,
            task_calls=min(self.compute_budget.task_calls, remaining),
            verify_calls=min(self.compute_budget.verify_calls, remaining),
        )

        def score(_example, completion):
            result = json.loads(completion)
            return result["score"], json.dumps(result["feedback"])

        # A complete training-envelope measurement is the example unit here.
        example = {"problem": "Evaluate the bound training tasks using this system prompt."}
        best, extras = optimize_text(
            seed_text=seed,
            trainset=[example],
            valset=[example],
            task_llm=Sampler(),
            reflection_llm=_workflow_reflection(
                self.reflection,
                self.journal,
                failures,
                self.compute_budget.wall_time_s,
                prepare_messages=with_history,
            ),
            score_fn=score,
            budget=compute,
            steps=self.steps,
            batch_size=1,
            optimizer_config=self.options,
            run_identity=self.run_identity,
            admit_proposal=admit,
            retry_rejected_proposals=self.retry_rejected_proposals,
            max_proposal_retries=self.max_proposal_retries,
        )
        if failures:
            raise RuntimeError("GEPA callback failed; refusing a partial success") from failures[0]
        extras["proposal_admission"] = decisions
        proposal = self._proposal(incumbent, best, extras, labels)
        if self.journal:
            self.journal.complete({"best": best, "extras": extras, "samples": samples})
        return proposal

    def _proposal(self, incumbent, best, extras, labels):
        return WorkflowCandidateProposal(
            self.method_id,
            self.digest(incumbent),
            self.replace_prompt(incumbent, best),
            mutation_record={"kind": "prompt_slot"},
            search_record={
                **extras,
                "trial_ids": labels,
                "evaluation_unit": "complete-training-envelope",
            },
        )


class _WorkflowReflection:
    """Journal complete observed responses without changing transport capabilities."""

    def __init__(self, reflection, journal, failures, timeout_s, prepare_messages):
        self.reflection, self.journal, self.failures = reflection, journal, failures
        self.timeout_s = timeout_s
        self.prepare_messages = prepare_messages

    @property
    def capabilities(self):
        return getattr(self.reflection, "capabilities", None)

    def propose(self, messages):
        return self.propose_observed_with_timeout(messages, timeout_s=self.timeout_s).text

    def propose_with_timeout(self, messages, *, timeout_s):
        return self.propose_observed_with_timeout(messages, timeout_s=timeout_s).text

    def _one(self, messages, timeout_s):
        observed = getattr(self.reflection, "propose_observed_with_timeout", None)
        timed = getattr(self.reflection, "propose_with_timeout", None)
        if callable(observed):
            result = observed(messages, timeout_s=timeout_s)
            if not isinstance(result, MessageLLMResult):
                raise TypeError("Observed reflection must return MessageLLMResult")
            return result
        text = (
            timed(messages, timeout_s=timeout_s)
            if callable(timed)
            else self.reflection.propose(messages)
        )
        # Legacy text transports provide no physical-attempt or usage observations.
        return MessageLLMResult(text, "", {})

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        if self.prepare_messages is not None:
            messages = self.prepare_messages(messages)
        raw = self._call("reflection", messages, lambda: asdict(self._one(messages, timeout_s)))
        return MessageLLMResult(**raw)

    def _call(self, kind, messages, call):
        try:
            # A fresh remaining timeout varies during replay; the frozen run budget
            # is already part of journal identity. Reuse the recorded observations.
            return (
                self.journal.call({"kind": kind, "messages": messages}, call)
                if self.journal
                else call()
            )
        except Exception as exc:
            self.failures.append(exc)
            raise


class _BatchWorkflowReflection(_WorkflowReflection):
    """Expose atomic batches only when the underlying transport supports them."""

    def propose_batch(self, messages):
        return self.propose_batch_with_timeout(messages, timeout_s=self.timeout_s)

    def propose_batch_with_timeout(self, messages, *, timeout_s):
        return [
            item.text
            for item in self.propose_batch_observed_with_timeout(messages, timeout_s=timeout_s)
        ]

    def propose_batch_observed_with_timeout(self, messages, *, timeout_s):
        messages = list(messages)
        if self.prepare_messages is not None:
            messages = [self.prepare_messages(item) for item in messages]

        def call():
            observed = getattr(self.reflection, "propose_batch_observed_with_timeout", None)
            timed = getattr(self.reflection, "propose_batch_with_timeout", None)
            batch = getattr(self.reflection, "propose_batch", None)
            if callable(observed):
                results = list(observed(messages, timeout_s=timeout_s))
            elif callable(timed) or callable(batch):
                texts = timed(messages, timeout_s=timeout_s) if callable(timed) else batch(messages)
                results = [MessageLLMResult(text, "", {}) for text in texts]
            if len(results) != len(messages):
                raise ValueError("Reflection batch result count differs from request count")
            if any(not isinstance(item, MessageLLMResult) for item in results):
                raise TypeError("Observed reflection must return MessageLLMResult")
            return [asdict(item) for item in results]

        return [MessageLLMResult(**raw) for raw in self._call("reflection_batch", messages, call)]


def _workflow_reflection(reflection, journal, failures, timeout_s, *, prepare_messages=None):
    batch_methods = (
        "propose_batch_observed_with_timeout",
        "propose_batch_with_timeout",
        "propose_batch",
    )
    wrapper = (
        _BatchWorkflowReflection
        if any(callable(getattr(reflection, name, None)) for name in batch_methods)
        else _WorkflowReflection
    )
    return wrapper(reflection, journal, failures, timeout_s, prepare_messages)

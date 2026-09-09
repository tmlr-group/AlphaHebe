"""Connect the existing GEPA text engine to bounded artifact evaluations.

One metric call evaluates the bound training envelope. GEPA's internal validation
is search-visible; it never receives the independent promotion envelope.
"""

from __future__ import annotations

import json
from dataclasses import replace

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.methods.gepa.engine import optimize_text
from alphahebe.search.compute import ComputeBudget
from alphahebe.search.prompt.sampling import TaskSample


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

    def optimize(self, incumbent, *, budget, run_trial):
        owner = self
        labels = []
        failures = []

        class Sampler:
            def sample(self, system_prompt, problem):
                try:
                    candidate = owner.replace_prompt(incumbent, system_prompt)
                    evidence = run_trial.run(candidate, candidate_id=f"metric-{len(labels):06d}")
                    labels.append(evidence.candidate_id)
                    details = owner.feedback(evidence) if owner.feedback else {}
                except Exception as exc:
                    failures.append(exc)
                    raise
                return TaskSample(
                    completion=json.dumps({"score": evidence.score, "feedback": details})
                )

        class Reflection:
            @property
            def capabilities(self):
                return getattr(owner.reflection, "capabilities", None)

            def propose(self, messages):
                return self.propose_with_timeout(
                    messages, timeout_s=owner.compute_budget.wall_time_s
                )

            def propose_with_timeout(self, messages, *, timeout_s):
                def call():
                    method = getattr(owner.reflection, "propose_with_timeout", None)
                    return (
                        method(messages, timeout_s=timeout_s)
                        if method
                        else owner.reflection.propose(messages)
                    )

                return self._call("reflection", messages, call)

            def propose_batch_with_timeout(self, messages, *, timeout_s):
                def call():
                    method = getattr(owner.reflection, "propose_batch_with_timeout", None)
                    return (
                        method(messages, timeout_s=timeout_s)
                        if method
                        else [owner.reflection.propose(message) for message in messages]
                    )

                return self._call("reflection_batch", messages, call)

            def propose_batch(self, messages):
                return self.propose_batch_with_timeout(
                    messages, timeout_s=owner.compute_budget.wall_time_s
                )

            def _call(self, kind, messages, call):
                try:
                    return (
                        owner.journal.call({"kind": kind, "messages": messages}, call)
                        if owner.journal
                        else call()
                    )
                except Exception as exc:
                    failures.append(exc)
                    raise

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
            seed_text=self.read_prompt(incumbent),
            trainset=[example],
            valset=[example],
            task_llm=Sampler(),
            reflection_llm=Reflection(),
            score_fn=score,
            budget=compute,
            steps=self.steps,
            batch_size=1,
            optimizer_config=self.options,
            run_identity=self.run_identity,
        )
        if failures:
            raise RuntimeError("GEPA callback failed; refusing a partial success") from failures[0]
        if self.journal:
            self.journal.finish()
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

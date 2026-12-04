"""The numeric job-store capability for the existing improver campaign contract."""

from __future__ import annotations

from pathlib import Path

from alphahebe.optimization.lifecycle.contracts.improvement import (
    ImprovementJob,
    ImprovementPlan,
    JobUsage,
    MethodCapability,
    Observation,
)
from alphahebe.optimization.lifecycle.contracts.training import TrainingCost
from alphahebe.workflows.numeric._internal.publication import parent_configuration
from alphahebe.workflows.numeric.jobs import NumericJobs
from alphahebe.workflows.numeric.objective import fixed_recipe


class NumericImprovementJobs:
    """Project existing worker receipts; never execute work from status or recovery.

    One declared job permits six search executions, one independent repeat and
    two post-publication measurements. Its sole optimizer session is distinct
    from the outer improver's decision turn. Training and other numeric methods
    are not capabilities of this adapter.
    """

    supports_job_deadline = True

    def __init__(self, jobs: NumericJobs, optimizer, *, _session_factory=None):
        fixed_recipe(optimizer, output=jobs.root / "capability-check", run_id="capability")
        self.jobs, self.optimizer = jobs, optimizer
        self._session_factory = _session_factory

    def capabilities(self):
        return (
            MethodCapability(
                method="numeric-configuration",
                target_kind="harness",
                supported_artifacts=frozenset({"workflow"}),
                available=True,
                configuration_schema={
                    "type": "object",
                    "properties": {
                        "seed": {
                            "type": "integer",
                            "minimum": 0,
                            "description": (
                                "Reproducibility control for the optimization run; "
                                "not an objective variable."
                            ),
                        },
                        "timeout_seconds": {
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "maximum": 600,
                            "description": (
                                "Actual wall-time deadline for the whole owned numeric job, "
                                "including pipeline startup, optimizer model/tool rounds, "
                                "search executions, independent repeat and publication "
                                "measurements. This is an execution control, not an objective "
                                "variable or the separate 30-second per-measurement timeout. "
                                "Increasing plan budget.wall_seconds alone does not extend "
                                "this deadline. The bound optimizer has configured session "
                                f"timeout_seconds={self.optimizer.timeout_seconds!r} and "
                                "request_timeout_seconds="
                                f"{self.optimizer.request_timeout_seconds!r}; these are ceilings, "
                                "not duration estimates, required minima or selected job "
                                "deadlines. A shorter job deadline can terminate the optimizer "
                                "before either ceiling is reached."
                            ),
                        },
                    },
                    "required": ["seed", "timeout_seconds"],
                    "additionalProperties": False,
                    "description": (
                        "This capability accepts improve_harness plans whose parent_version_id "
                        "is the observed numeric configuration. evidence_refs may contain only "
                        "that parent version ID or its artifact reference; "
                        "data_refs must be empty. "
                        'Validation must be {"measurement": "objective", "criteria": '
                        '{"direction": "minimize", "comparison": "strict"}}. '
                        "The plan budget requires improver_calls >= 1, optimizer_calls >= 1, "
                        "target_measurements >= 9, wall_seconds >= timeout_seconds, and "
                        "training_steps equal to 0 or null. Nine measurements cover six search "
                        "executions, one independent repeat and two publication measurements. "
                        "Submission does not guarantee improvement; inspect the measured result. "
                        "If the observed evidence or remaining budget does not justify this "
                        "capability, retain or stop remains a valid decision."
                    ),
                },
            ),
        )

    def submit(self, plan: ImprovementPlan, job_id: str, run_id: str) -> ImprovementJob:
        if not isinstance(plan, ImprovementPlan):
            raise TypeError("numeric submission requires ImprovementPlan")
        version, parent = parent_configuration(self.jobs.repository, run_id, plan.parent_version_id)
        plan.check_against(
            Observation(
                run_id,
                version.version_id,
                "harness_config",
                True,
                permitted_measurements=("objective",),
            ),
            self.capabilities()[0],
        )
        if set(plan.configuration) != {"seed", "timeout_seconds"} or plan.data_refs:
            raise ValueError("numeric capability accepts only seed and timeout_seconds")
        if dict(plan.validation.criteria) != {"direction": "minimize", "comparison": "strict"}:
            raise ValueError("numeric validation requires strict objective minimization")
        if any(ref not in {version.version_id, version.artifact_ref} for ref in plan.evidence_refs):
            raise ValueError("numeric evidence reference is not the bound parent artifact")
        budget = plan.budget
        if (
            budget.optimizer_calls < 1
            or budget.improver_calls < 1
            or budget.target_measurements < 9
            or budget.training_steps not in (None, 0)
            or budget.wall_seconds < plan.configuration["timeout_seconds"]
        ):
            raise ValueError("numeric budget must cover one session and nine measurements")
        record = self.jobs.submit(
            job_id=job_id,
            run_id=run_id,
            request_digest=plan.request_digest,
            plan_digest=plan.digest,
            optimizer=self.optimizer,
            initial_x=parent["config"]["x"],
            seed=plan.configuration["seed"],
            timeout_seconds=plan.configuration["timeout_seconds"],
            parent_version_id=version.version_id,
            _session_factory=self._session_factory,
        )
        return self._project(record)

    def status(self, job_id: str) -> ImprovementJob:
        return self._project(self.jobs.reconcile(job_id))

    def cancel(self, job_id: str) -> ImprovementJob:
        return self._project(self.jobs.cancel(job_id))

    def _project(self, job):
        if job.inputs.get("parent_version_id") is None:
            raise ValueError("numeric campaign job lacks its canonical parent version")
        config = job.inputs["configuration"]["configuration"]
        fields = {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "plan_digest": job.plan_digest,
            "request_digest": job.request_digest,
            "status": job.state,
            "effective_configuration": {
                "seed": config["run"]["seed"],
                "timeout_seconds": job.inputs["timeout_seconds"],
            },
        }
        if job.state == "succeeded":
            receipt = self.jobs.result(job.job_id)
            publication = receipt["publication"]
            version = self.jobs.repository.get_version(publication["selected"]["version_id"])
            measurement = str(Path(job.inputs["directory"]) / "execution/private/publication.json")
            fields.update(
                outcome=publication["outcome"],
                validated=True,
                effective_version_id=version.version_id,
                artifacts=(version.artifact_ref,),
                measurement_refs=(measurement,),
                usage=JobUsage(**receipt["usage"]),
                # The numeric target invokes no model/tools; optimizer token
                # usage remains in its own original session record.
                cost=TrainingCost(
                    prompt_tokens=0, completion_tokens=0, model_calls=0, tool_calls=0
                ),
            )
        elif job.state == "failed":
            fields.update(
                failure_kind="execution_error",
                error=job.error,
                usage=JobUsage(wall_seconds=job.receipt.get("wall_seconds")),
            )
        elif job.state == "uncertain":
            fields["error"] = job.error
        return ImprovementJob(**fields)

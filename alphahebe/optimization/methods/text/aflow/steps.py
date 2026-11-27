"""Composable AFlow tree steps with the official selection and experience rules.

The complete upstream scheduler remains available as the reference route. These
steps operate on its controller components; they never replace its tree with a
flat list. A failed external operation is not implicitly retried.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import count
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted
from alphahebe.optimization.methods.text.aflow.upstream import AbortAFlowDispatch, AFlowAdapterError
from alphahebe.optimization.skills import load_skill

REJECTED_PROPOSAL_PREFIX = "AFlow proposal rejected: "


def component_identity():
    return {
        "recipe": "aflow-component-steps-v2",
        "source": digest(Path(__file__).read_text()),
        "skills": {"mutation/workflow-edit": load_skill("mutation/workflow-edit").sha256},
        "resume_supported": False,
    }


class WorkflowEditGuidance:
    """Deliver only the installed workflow mutation skill to each model call."""

    def __init__(self, model):
        self.model = model
        self.bundle = load_skill("mutation/workflow-edit")

    def propose(self, messages):
        return self.model.propose(
            [{"role": "system", "content": self.bundle.instructions}, *messages]
        )


@dataclass(frozen=True)
class TreeParent:
    sample: dict
    directory: str


@dataclass(frozen=True)
class TreeExperience:
    parent: TreeParent
    processed: dict
    prompt: str


@dataclass(frozen=True)
class TreeProposal:
    experience: TreeExperience
    response: dict


@dataclass(frozen=True)
class TreeMeasurement:
    proposal: TreeProposal
    experience: dict
    score: float


class AFlowSteps:
    """One tree round, exposing each selection/evidence/edit/measurement boundary."""

    def __init__(self, optimizer, upstream):
        self.owner, self.upstream = optimizer, upstream
        self.graph_path = f"{optimizer.root_path}/workflows"
        self.data = None
        self.phase = "ready"
        self.pending = None
        self.pending_digest = None
        self.events = []

    def _bind(self, receipt, phase):
        self.pending, self.phase = receipt, phase
        self.pending_digest = digest(asdict(receipt))
        self.events.append({"phase": phase, "receipt_digest": self.pending_digest})
        return receipt

    def _require(self, receipt, phase):
        if (
            self.phase != phase
            or receipt is not self.pending
            or digest(asdict(receipt)) != self.pending_digest
        ):
            raise ValueError(f"AFlow {phase} requires this round's unmodified receipt")
        self.phase = "failed"

    async def bootstrap(self):
        if self.phase != "ready":
            raise ValueError("AFlow bootstrap requires a fresh round")
        self.phase = "failed"
        owner = self.owner
        self.data = owner.data_utils.load_results(self.graph_path)
        if owner.round == 1:
            directory = owner.graph_utils.create_round_directory(self.graph_path, owner.round)
            owner.graph = owner.graph_utils.load_graph(owner.round, self.graph_path)
            await owner.evaluation_utils.evaluate_graph(
                owner, directory, owner.validation_rounds, self.data, initial=True
            )
        self.phase = "select"

    def select_parent(self):
        if self.phase != "select":
            raise ValueError("AFlow parent selection requires bootstrap or a rejected proposal")
        self.phase = "failed"
        owner = self.owner
        directory = owner.graph_utils.create_round_directory(self.graph_path, owner.round + 1)
        items = owner.data_utils.get_top_rounds(owner.sample)
        parent = owner.data_utils.select_round(items)
        if parent not in items:
            raise AFlowAdapterError("AFlow selected a parent outside the official tree frontier")
        return self._bind(TreeParent(deepcopy(parent), str(directory)), "parent")

    def assemble_experience(self, parent):
        self._require(parent, "parent")
        owner = self.owner
        prompt, source = owner.graph_utils.read_graph_files(parent.sample["round"], self.graph_path)
        graph = owner.graph_utils.extract_solve_graph(source)
        processed = owner.experience_utils.load_experience()
        experience = owner.experience_utils.format_experience(processed, parent.sample["round"])
        operators = owner.graph_utils.load_operators_description(owner.operators)
        log = owner.data_utils.load_log(parent.sample["round"])
        request = owner.graph_utils.create_graph_optimize_prompt(
            experience, parent.sample["score"], graph[0], prompt, operators, owner.type, log
        )
        return self._bind(TreeExperience(parent, deepcopy(processed), request), "experience")

    def _reject(self, reason):
        self.events.append({"phase": "rejected", "reason": reason})
        self.phase, self.pending = "select", None

    def retry_proposal(self, original, *, attempt, reason):
        if self.phase != "select":
            self._reject(reason)
        experience = replace(
            original,
            prompt=(
                f"{original.prompt}\n\nProposal attempt {attempt}. "
                f"The previous edit was rejected: {reason[:384]}. "
                "Return a different complete edit in the required format."
            ),
        )
        return self._bind(experience, "experience")

    async def propose(self, experience):
        self._require(experience, "experience")
        owner, module = self.owner, self.upstream.optimizer_module
        try:
            response = await owner.optimize_llm.call_with_format(
                experience.prompt, module.XmlFormatter.from_model(module.GraphOptimize)
            )
        except self.upstream.format_error_type:
            self._reject("response did not match the native proposal format")
            return None
        if any(
            not isinstance(response.get(k), str) or not response[k].strip()
            for k in ("modification", "graph")
        ):
            self._reject("proposal omitted a modification or a complete artifact")
            return None
        accepted = owner.experience_utils.check_modification(
            experience.processed, response["modification"], experience.parent.sample["round"]
        )
        if not accepted:
            self._reject("modification was already tried for this parent")
            return None
        return self._bind(TreeProposal(experience, deepcopy(dict(response))), "proposal")

    async def execute(self, proposal):
        self._require(proposal, "proposal")
        owner = self.owner
        directory = proposal.experience.parent.directory
        try:
            owner.graph_utils.write_graph_files(
                directory, proposal.response, owner.round + 1, owner.dataset
            )
        except CandidateValidationError as exc:
            self._reject(str(exc))
            return None
        experience = owner.experience_utils.create_experience_data(
            proposal.experience.parent.sample, proposal.response["modification"]
        )
        owner.graph = owner.graph_utils.load_graph(owner.round + 1, self.graph_path)
        score = await owner.evaluation_utils.evaluate_graph(
            owner, directory, owner.validation_rounds, self.data, initial=False
        )
        return self._bind(TreeMeasurement(proposal, deepcopy(experience), score), "measured")

    def update_experience(self, measurement):
        self._require(measurement, "measured")
        directory = measurement.proposal.experience.parent.directory
        self.owner.experience_utils.update_experience(
            directory, measurement.experience, measurement.score
        )
        write_json(
            Path(directory) / "component-steps.json",
            {
                "identity": component_identity(),
                "parent": measurement.proposal.experience.parent.sample,
                "score": measurement.score,
                "events": self.events,
            },
        )
        self.phase, self.pending = "complete", None
        return measurement.score


async def run_round(optimizer, upstream, *, proposal_attempt_limit):
    """Compose extracted steps inside the unchanged official round scheduler."""
    steps = AFlowSteps(optimizer, upstream)
    try:
        await steps.bootstrap()
        for _ in range(proposal_attempt_limit):
            parent = steps.select_parent()
            experience = steps.assemble_experience(parent)
            proposal = await steps.propose(experience)
            if proposal is not None:
                measurement = await steps.execute(proposal)
                if measurement is not None:
                    return steps.update_experience(measurement)
        write_json(
            Path(parent.directory) / "error.json",
            {
                "error": REJECTED_PROPOSAL_PREFIX + steps.events[-1]["reason"],
                "events": steps.events,
            },
        )
        return None
    except Exception as exc:
        # Upstream retries ordinary exceptions. A step with possibly committed
        # effects must instead stop; replay requires explicit reconciliation.
        raise AbortAFlowDispatch from exc


async def run_single_proposal_round(
    optimizer,
    upstream,
    *,
    accept,
    retry_rejected=False,
    max_proposal_retries=None,
):
    """Keep one official parent and treat rejected edits as attempts within its round."""
    steps = AFlowSteps(optimizer, upstream)
    try:
        await steps.bootstrap()
        parent = steps.select_parent()
        original = experience = steps.assemble_experience(parent)
        for attempt in count(1):
            try:
                return await _measure_single_proposal(steps, experience, accept)
            except RejectedWorkflow as exc:
                if not retry_rejected:
                    write_json(
                        Path(parent.directory) / "error.json",
                        {"round": optimizer.round + 1, "error": str(exc)},
                    )
                    return None
                if max_proposal_retries is not None and attempt > max_proposal_retries:
                    raise OutputRetryExhausted(
                        "proposer", attempt, logical_round=optimizer.round
                    ) from exc
                experience = steps.retry_proposal(original, attempt=attempt + 1, reason=str(exc))
    except Exception as exc:
        raise AbortAFlowDispatch from exc


async def _measure_single_proposal(steps, experience, accept):
    proposal = await steps.propose(experience)
    if proposal is None:
        raise RejectedWorkflow(steps.events[-1]["reason"])
    parent = experience.parent
    parent_artifact = steps.owner.graph_utils.load_graph(parent.sample["round"], steps.graph_path)
    try:
        candidate, _ = accept(parent_artifact, proposal.response["graph"])
    except (TypeError, ValueError, PermissionError) as exc:
        raise RejectedWorkflow(str(exc)) from exc
    if candidate is None:
        raise RejectedWorkflow("duplicate workflow")
    measurement = await steps.execute(proposal)
    if measurement is None:
        raise RejectedWorkflow(steps.events[-1]["reason"])
    return steps.update_experience(measurement)


class RejectedWorkflow(ValueError):
    """A proposal attempt that produced no new workflow measurement."""

"""Train, validation selection and frozen Test through the Diana execution port."""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    ProposalRejected,
    ProposalRequest,
)
from alphahebe.workflows.baselines.config import BENCHMARK_PLUGINS
from alphahebe.workflows.baselines.runner import _PUBLIC_BENCHMARK_METADATA
from alphahebe.workflows.baselines.unified import UnifiedSpecificationError

ENGINEERING_METHODS = {
    "none",
    "meta_harness",
    "tthe_frozen",
    "skillopt",
    "gepa",
    "ahe",
    "autosaddler",
    "rrsi",
}


def prepare_engineering(plan):
    """Validate frozen split IDs without starting workers or loading private tasks."""
    from alphahebe.workflows.baselines.dispatch import _proposer

    if plan.method not in ENGINEERING_METHODS:
        raise UnifiedSpecificationError(
            f"Engineering currently supports {', '.join(sorted(ENGINEERING_METHODS))}"
        )
    if plan.declared.get("search", {}).keys() - {"iterations"}:
        raise UnifiedSpecificationError("Engineering owns batch size and candidate capacity")
    if plan.target.get("runtime", "diana") != "diana":
        raise UnifiedSpecificationError("Engineering runtime must be diana")
    if plan.training or plan.run_budget or plan.budgets.as_dict():
        raise UnifiedSpecificationError("Engineering budgets belong to measurement.engineering")
    if set(plan.declared.get("measurement", {})) != {"engineering"}:
        raise UnifiedSpecificationError("Engineering owns the three evaluation envelopes")
    optimizer_fields = {"objective", "engine"} if plan.method == "skillopt" else {"objective"}
    if plan.optimizer.keys() - optimizer_fields:
        raise UnifiedSpecificationError(
            f"Engineering optimizer accepts {', '.join(sorted(optimizer_fields))}"
        )
    if (
        plan.artifact.get("kind") != "prompt"
        or set(plan.artifact) - {"kind", "prompt", "constraints", "immutable"}
        or plan.artifact.get("constraints")
        or plan.artifact.get("immutable")
    ):
        raise UnifiedSpecificationError("Engineering edits the solver system_prompt text")
    spec = copy.deepcopy(plan.measurement["engineering"])
    allowed = {"train", "validation", "test", "batch_size", "epochs", "seed"}
    if set(spec) != allowed:
        raise UnifiedSpecificationError(f"Engineering requires exactly {sorted(allowed)}")
    for key in ("batch_size", "epochs", "seed"):
        if type(spec[key]) is not int or spec[key] < (0 if key == "seed" else 1):
            raise UnifiedSpecificationError(f"Invalid engineering {key}")
    inventories = []
    provenance_modes = set()
    for split in ("train", "validation", "test"):
        envelope = EvaluationEnvelope(**spec[split])
        cfg = envelope.configuration
        ids = spec[split]["configuration"].get("benchmark_config", {}).get("task_ids", [])
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(i, str) and i for i in ids)
            or len(ids) != len(set(ids))
        ):
            raise UnifiedSpecificationError(f"{split} requires unique explicit task_ids")
        prefix = {"terminal_bench2": "tb2_", "swe_bench": "swe_"}.get(cfg["benchmark_name"], "")
        if any(i != i.strip() or (prefix and i.startswith(prefix)) for i in ids):
            raise UnifiedSpecificationError("Use canonical task_ids without adapter prefixes")
        if {"max_tasks", "dataset_indices", "taskset_path"} & cfg["benchmark_config"].keys():
            raise UnifiedSpecificationError("Engineering owns the exact task inventory")
        if cfg.get("num_samples", 1) != 1 or cfg.get("task_retries", 0) != 0:
            raise UnifiedSpecificationError(
                "Engineering uses one rollout per task and no task retries"
            )
        provenance_modes.add(envelope.provenance_mode)
        inventories.append(set(ids))
    if len(provenance_modes) != 1:
        raise UnifiedSpecificationError(
            "Train, Validation and Test must share one Diana provenance mode"
        )
    if any(inventories[i] & inventories[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise UnifiedSpecificationError("Train, Validation and Test task IDs must be disjoint")
    cfgs = [spec[k]["configuration"] for k in ("train", "validation", "test")]
    benchmark_name = cfgs[0]["benchmark_name"]
    for split in ("train", "validation", "test"):
        spec[split].setdefault("imports", (BENCHMARK_PLUGINS[benchmark_name],))
        spec[split].setdefault(
            "public_metadata_keys",
            _PUBLIC_BENCHMARK_METADATA.get(benchmark_name, ()),
        )

    def shared(cfg):
        value = copy.deepcopy(cfg)
        value["benchmark_config"].pop("task_ids")
        return value

    if not all(shared(c) == shared(cfgs[0]) for c in cfgs[1:]):
        raise UnifiedSpecificationError("Split envelopes must share dataset and scoring settings")
    execution = [
        {key: value for key, value in spec[k].items() if key != "configuration"}
        for k in ("train", "validation", "test")
    ]
    if any(value != execution[0] for value in execution[1:]):
        raise UnifiedSpecificationError("Split envelopes must share execution settings")
    target = plan.target
    pairs = {
        "terminal_bench2": {"terminus2", "terminus2_native"},
        "swe_bench": {"mini_swe_agent"},
    }
    if target["harness"] not in pairs.get(cfgs[0]["benchmark_name"], set()):
        raise UnifiedSpecificationError("Engineering benchmark and native solver must match")
    if set(target) - {"harness", "runtime", "version", "model", "config"}:
        raise UnifiedSpecificationError(
            "Engineering target accepts explicit agent and model settings"
        )
    model = target.get("model", {})
    if set(model) - {"name", "api_base", "api_key_env"}:
        raise UnifiedSpecificationError("Unsupported engineering model settings")
    agent = {
        "name": target["harness"],
        "version": target.get("version") or "1",
        "config": copy.deepcopy(target["config"]),
    }
    for source, dest in (("name", "model"), ("api_base", "api_base")):
        if source in model:
            if dest in agent["config"] and agent["config"][dest] != model[source]:
                raise UnifiedSpecificationError(f"Conflicting target model {dest}")
            agent["config"][dest] = model[source]
    if "prompt" in plan.artifact:
        if (
            "system_prompt" in agent["config"]
            and agent["config"]["system_prompt"] != plan.artifact["prompt"]
        ):
            raise UnifiedSpecificationError("Conflicting starting prompt")
        agent["config"]["system_prompt"] = plan.artifact["prompt"]
    DianaAgentConfigCodec().validate(agent)
    for split in ("train", "validation", "test"):
        refs = spec[split].setdefault("credential_env", {})
        key = model.get("api_key_env")
        if key:
            if "api_key" in refs and refs["api_key"] != key:
                raise UnifiedSpecificationError("Conflicting credential reference")
            refs["api_key"] = key
    proposer = None
    skillopt_engine = None
    if plan.method != "none":
        if set(plan.internal_models) != {"proposer"}:
            raise UnifiedSpecificationError("Engineering requires one explicit proposer binding")
        proposer = _proposer(plan.internal_models["proposer"], base_dir=plan.base_dir)
        if proposer["kind"] not in {"codex", "codex_remote", "structured_chat"}:
            raise UnifiedSpecificationError("Engineering requires Codex or structured_chat")
        if not plan.optimizer.get("objective", "").strip():
            raise UnifiedSpecificationError("Engineering optimizer requires objective")
        if plan.method == "skillopt":
            if proposer["kind"] not in {"codex", "codex_remote"}:
                raise UnifiedSpecificationError("Full SkillOpt engineering requires Codex")
            skillopt_engine = copy.deepcopy(plan.optimizer.get("engine", {}))
            allowed_engine = {
                "execution_mode",
                "num_epochs",
                "use_slow_update",
                "slow_update_samples",
                "slow_update_gate_with_selection",
                "use_meta_skill",
            }
            missing_engine = allowed_engine - set(skillopt_engine)
            if missing_engine:
                raise UnifiedSpecificationError(
                    f"Full SkillOpt requires engine settings: {sorted(missing_engine)}"
                )
            if set(skillopt_engine) - allowed_engine:
                raise UnifiedSpecificationError(
                    f"Unsupported SkillOpt engine settings: "
                    f"{sorted(set(skillopt_engine) - allowed_engine)}"
                )
            if skillopt_engine["execution_mode"] != "reference":
                raise UnifiedSpecificationError(
                    "Full SkillOpt engineering requires execution_mode=reference"
                )
            if skillopt_engine["num_epochs"] != spec["epochs"]:
                raise UnifiedSpecificationError(
                    "SkillOpt num_epochs must match measurement.engineering.epochs"
                )
            for key in (
                "use_slow_update",
                "slow_update_gate_with_selection",
                "use_meta_skill",
            ):
                if type(skillopt_engine[key]) is not bool:
                    raise UnifiedSpecificationError(f"SkillOpt {key} must be a boolean")
            slow_samples = skillopt_engine["slow_update_samples"]
            if type(slow_samples) is not int or slow_samples <= 0:
                raise UnifiedSpecificationError(
                    "SkillOpt slow_update_samples must be a positive integer"
                )
            if not skillopt_engine["use_slow_update"]:
                raise UnifiedSpecificationError("Full SkillOpt requires the epoch-end slow review")
            if not skillopt_engine["slow_update_gate_with_selection"]:
                raise UnifiedSpecificationError(
                    "Full SkillOpt slow reviews require validation gating"
                )
            if not skillopt_engine["use_meta_skill"]:
                raise UnifiedSpecificationError("Full SkillOpt requires optimizer memory")
    elif plan.internal_models or plan.optimizer:
        raise UnifiedSpecificationError("Fixed engineering baseline has no proposer")
    slots = spec["epochs"] * ((len(inventories[0]) + spec["batch_size"] - 1) // spec["batch_size"])
    if plan.method != "none" and plan.search["iterations"] != slots:
        raise UnifiedSpecificationError(
            "search.iterations must equal epochs times batches per epoch"
        )
    return {
        "method": plan.method,
        "agent": agent,
        "schedule": spec,
        "proposer": proposer,
        "objective": plan.optimizer.get("objective"),
        "candidate_slots": slots,
        "skillopt_engine": skillopt_engine,
    }


def run_engineering(
    config,
    output,
    *,
    evaluate=None,
    proposer=None,
    skillopt_optimizer=None,
    skillopt_reflection=None,
):
    """Run one fresh experiment, stopping on incomplete effects instead of replaying them."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_json(root / "configuration.json", config)
    if evaluate is None:
        evaluate = DianaMeasurement(root / "measurements")
    if config["method"] == "skillopt":
        from alphahebe.integrations.diana.optimization.engineering_skillopt import (
            run_skillopt_engineering,
        )

        return run_skillopt_engineering(
            config,
            root,
            evaluate=evaluate,
            optimizer=skillopt_optimizer,
            reflection=skillopt_reflection,
        )
    if config["method"] != "none" and proposer is None:
        from alphahebe.integrations.providers.codex import CodexProposer
        from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer

        settings = dict(config["proposer"])
        kind = settings.pop("kind")
        from alphahebe.integrations.providers.codex_remote import RemoteCodexProposer

        providers = {
            "codex": CodexProposer,
            "codex_remote": RemoteCodexProposer,
            "structured_chat": StructuredChatCodeProposer,
        }
        if kind not in providers:
            raise ValueError("Engineering supports Codex and structured_chat proposers")
        proposer = providers[kind](workspace=root / "proposals", **settings)
    schedule = config["schedule"]
    incumbent = copy.deepcopy(config["agent"])
    candidates = {"baseline": incumbent}
    selected = best = "baseline"
    observations, ledger = [], []
    seen = {digest(incumbent)}

    method_objective = {
        "ahe": (
            "Diagnose each task trajectory, synthesize a cross-task diagnosis, then "
            "propose exactly one attributed prompt edit."
        ),
        "autosaddler": (
            "Diagnose failed trajectories and propose one minimal prompt patch that "
            "can be matched on the same Train batch."
        ),
        "gepa": (
            "Reflect on successful and failed trajectories and propose one diverse "
            "prompt improvement."
        ),
        "rrsi": (
            "Screen the current behavior for the largest reusable failure mode and "
            "propose one conservative prompt revision for matched reruns."
        ),
    }.get(config["method"], "")
    objective = config["objective"]
    if method_objective:
        objective = f"{objective}\n\n{method_objective}"

    def measure(agent, split, ids, label):
        entry = {
            "label": label,
            "split": split,
            "tasks": list(ids),
            "artifact_digest": digest(agent),
            "cost": None,
            "score": None,
            "status": "dispatched",
        }
        ledger.append(entry)
        write_json(root / "rollouts.json", ledger)
        result = evaluate(agent, schedule[split], ids, label)
        entry.update({key: result[key] for key in ("cost", "score", "status")})
        write_json(root / "rollouts.json", ledger)
        if result["status"] != "complete":
            raise RuntimeError(f"Incomplete {split} measurement {label}")
        return result

    test_ids = schedule["test"]["configuration"]["benchmark_config"]["task_ids"]
    if config["method"] != "none":
        val_ids = schedule["validation"]["configuration"]["benchmark_config"]["task_ids"]
        best_score = measure(incumbent, "validation", val_ids, "baseline-val")["score"]
        rng = random.Random(schedule["seed"])
        iteration = 0
        for epoch in range(schedule["epochs"]):
            train_ids = list(schedule["train"]["configuration"]["benchmark_config"]["task_ids"])
            rng.shuffle(train_ids)
            for start in range(0, len(train_ids), schedule["batch_size"]):
                iteration += 1
                name = f"candidate-{iteration:06d}"
                batch = train_ids[start : start + schedule["batch_size"]]
                train = measure(incumbent, "train", batch, name + "-train")
                feedback = train["feedback"]
                observations.append(
                    {"candidate": selected, "epoch": epoch + 1, "feedback": feedback}
                )
                population = (
                    candidates
                    if config["method"] in {"gepa", "meta_harness"}
                    else {selected: incumbent}
                )
                request = ProposalRequest(
                    iteration,
                    objective,
                    {
                        key: {"candidate.txt": value["config"].get("system_prompt", "")}
                        for key, value in population.items()
                    },
                    tuple(copy.deepcopy(observations)),
                    {},
                )
                if config["method"] == "tthe_frozen":
                    from alphahebe.optimization.methods.text.tthe.proposal import (
                        request as tthe_request,
                    )

                    request = tthe_request(
                        iteration, config["objective"], selected, incumbent, observations
                    )
                try:
                    scope = getattr(proposer, "proposal_scope", None)
                    if callable(scope):
                        with scope():
                            proposal = proposer.propose(request)
                    else:
                        proposal = proposer.propose(request)
                    if proposal.parent not in population or set(proposal.files) != {
                        "candidate.txt"
                    }:
                        raise CandidateValidationError("Unknown parent or prompt file")
                    text = proposal.files["candidate.txt"]
                    if not isinstance(text, str) or "\0" in text or len(text.encode()) > 65536:
                        raise CandidateValidationError("Invalid solver prompt")
                    child = copy.deepcopy(population[proposal.parent])
                    child["config"]["system_prompt"] = text
                    if digest(child) in seen:
                        raise CandidateValidationError("Duplicate candidate")
                except (ProposalRejected, CandidateValidationError) as error:
                    write_json(
                        root / (name + ".json"), {"status": "rejected", "reason": str(error)}
                    )
                    continue
                seen.add(digest(child))
                candidates[name] = child
                write_json(
                    root / (name + ".json"),
                    {"proposal": asdict(proposal), "status": "awaiting_validation"},
                )
                if config["method"] == "autosaddler":
                    rerun = measure(child, "train", batch, name + "-train-rerun")
                    write_json(
                        root / (name + ".json"),
                        {
                            "proposal": asdict(proposal),
                            "matched_train_rerun": {
                                "score": rerun["score"],
                                "cost": rerun["cost"],
                            },
                            "status": "awaiting_validation",
                        },
                    )
                elif config["method"] == "rrsi":
                    reruns = [
                        measure(child, "train", batch, name + f"-train-rerun-{index}")
                        for index in (1, 2)
                    ]
                    means = [float(result["score"]) for result in reruns]
                    screening = {
                        "baseline_score": train["score"],
                        "rerun_scores": means,
                        "mean_score": sum(means) / len(means),
                        "accepted_for_validation": sum(means) / len(means) > float(train["score"]),
                    }
                    write_json(
                        root / (name + ".json"),
                        {
                            "proposal": asdict(proposal),
                            "rrsi_screening": screening,
                            "status": (
                                "awaiting_validation"
                                if screening["accepted_for_validation"]
                                else "screened_out"
                            ),
                        },
                    )
                    if not screening["accepted_for_validation"]:
                        continue
                score = measure(child, "validation", val_ids, name + "-val")["score"]
                write_json(
                    root / (name + ".json"),
                    {"proposal": asdict(proposal), "validation_score": score},
                )
                # The single-branch study adaptation carries its child; Validation freezes export.
                if config["method"] == "tthe_frozen":
                    incumbent = child
                    selected = name
                if score > best_score:
                    best_score, best = score, name
                if config["method"] in {"gepa", "meta_harness"}:
                    selected = best
                    incumbent = candidates[best]
        selected = best
        incumbent = candidates[selected]
    write_json(
        root / "frozen.json",
        {"selected": selected, "agent": incumbent, "digest": digest(incumbent)},
    )
    final = measure(incumbent, "test", test_ids, "frozen-test")
    return {
        "selected": selected,
        "artifact_digest": digest(incumbent),
        "test": final,
        "new_candidates": len(seen) - 1,
        "rollouts": ledger,
    }


class DianaMeasurement:
    """Submit the full solver configuration to Diana and expose only Train traces."""

    def __init__(self, root):
        self.root = root

    def __call__(self, agent, envelope, task_ids, label):
        settings = copy.deepcopy(envelope)
        settings["configuration"]["benchmark_config"]["task_ids"] = list(task_ids)
        executor = DianaExecutor(self.root / label, EvaluationEnvelope(**settings))
        evidence = executor.execute(DianaAgentConfigCodec().dump(agent), candidate_id=label)
        feedback = {"traces": []}
        if evidence.status == "complete":
            (ref,) = evidence.trajectory_refs
            if not re.fullmatch(r"diana://[a-f0-9]{32}", ref):
                raise ValueError("Execution has no exact Diana result reference")
            records = json.loads(
                (executor.root / ref.removeprefix("diana://") / "result.json").read_text()
            )
            if (
                records["runtime"] != executor.runtime
                or tuple(float(row["score"]) for row in records["records"]) != evidence.rewards
            ):
                raise ValueError("Records differ from the verified execution")
            prefix = {"terminal_bench2": "tb2_", "swe_bench": "swe_"}[
                settings["configuration"]["benchmark_name"]
            ]
            actual = [(row["task_id"], row["sample_index"]) for row in records["records"]]
            expected = [(prefix + task_id, 0) for task_id in task_ids]
            if len(actual) != len(expected) or set(actual) != set(expected):
                raise ValueError("Diana did not measure the exact requested task inventory")
        if label.endswith("-train") and evidence.status == "complete":
            from alphahebe.integrations.diana.optimization.diagnosis import diagnostic_traces

            # Keep complete public execution traces. The small prompt optimizer's
            # two-message summary discards the tool feedback needed on these tasks.
            traces = diagnostic_traces(records["records"], label)
            feedback = {
                "traces": [
                    {
                        "task_id": row["task_id"],
                        "score": row["score"],
                        "trajectory": trace.raw_trajectory,
                    }
                    for row, trace in zip(records["records"], traces, strict=True)
                ]
            }
        return {
            "status": evidence.status,
            "score": evidence.score,
            "cost": asdict(evidence.cost),
            "feedback": feedback,
        }

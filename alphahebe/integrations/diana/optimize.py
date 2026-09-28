"""Bounded GEPA and basic Meta-Harness composition over pinned Diana artifacts.

Usage: python -m alphahebe.integrations.diana.optimize CONFIG --output NEW_DIRECTORY
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import secrets
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.control import WorkflowOptimizationController
from alphahebe.control.recording import RepositoryEvidenceCollector
from alphahebe.control.resuming import JournalEvidenceCollector
from alphahebe.integrations.diana.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.execution import (
    DianaEvidenceCollector,
    DianaExecutor,
    EvaluationEnvelope,
)
from alphahebe.integrations.diana.search_feedback import TrainingFeedback
from alphahebe.integrations.source import SourceMutationPolicy, SourceSelector
from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.runs import RunRepository
from alphahebe.runs.operations import export_artifact
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.search import TrialBudget
from alphahebe.search.compute import ComputeBudget


def _envelopes(config):
    envelopes = [EvaluationEnvelope(**config[name]) for name in ("search", "promotion")]
    search, promotion = envelopes
    if search.configuration["benchmark_name"] != promotion.configuration["benchmark_name"]:
        raise ValueError("Search and promotion must evaluate the same benchmark family")
    name = search.configuration["benchmark_name"]
    if name == "custom":
        # Explicit custom task lists keep split isolation provable before any
        # candidate/model runs. Programmatic executor APIs retain other benchmarks.
        task_sets = []
        for envelope in envelopes:
            tasks = envelope.configuration["benchmark_config"]["problems"]
            task_sets.append(({row["id"] for row in tasks}, {row["problem"] for row in tasks}))
        if any(a & b for a, b in zip(task_sets[0], task_sets[1], strict=True)):
            raise ValueError("Search and promotion tasks must have disjoint IDs and problems")
    elif name == "ale_bench":
        _ale_bench_split(search, promotion)
    elif name == "evox_problems":
        _evox_problems_split(search, promotion)
    elif name == "hle_verified":
        raise ValueError(
            "HLE-Verified keeps its protected final-audit role; it cannot drive "
            "optimization search or promotion selection"
        )
    else:
        raise ValueError(
            f"Benchmark {name!r} has no frozen optimization split; ALE-Bench uses "
            "public/private seed modes and EvoX problems use train/test modes"
        )
    return envelopes


def _ale_bench_split(search, promotion):
    for envelope in (search, promotion):
        if not isinstance(envelope.configuration.get("benchmark_config"), Mapping):
            raise ValueError("ALE-Bench envelopes require benchmark_config")
    if dict(search.configuration["benchmark_config"]) != dict(
        promotion.configuration["benchmark_config"]
    ):
        raise ValueError("ALE-Bench search and promotion must load the same problem set")
    for envelope in (search, promotion):
        if not isinstance(envelope.configuration.get("scorer_config"), Mapping):
            raise ValueError("ALE-Bench envelopes require a mapping scorer_config")
    modes = {
        authority: envelope.configuration.get("scorer_config").get("evaluation_mode")
        for authority, envelope in (("search", search), ("promotion", promotion))
    }
    if modes != {"search": "public", "promotion": "private"}:
        raise ValueError(
            "ALE-Bench optimization requires public-seed search and private-seed promotion"
        )


def _evox_problems_split(search, promotion):
    def normalized(envelope):
        if not isinstance(envelope.configuration.get("benchmark_config"), Mapping):
            raise ValueError("EvoX envelopes require benchmark_config")
        config = dict(envelope.configuration["benchmark_config"])
        if "repository_path" not in config or "revision" not in config:
            raise ValueError("EvoX envelopes require a pinned repository_path and revision")
        problems = config.get("problems")
        if not isinstance(problems, (list, tuple)) or not problems:
            raise ValueError("EvoX envelopes require a non-empty problems list")
        entries = []
        seen = set()
        for item in problems:
            if not isinstance(item, Mapping) or not item.get("id"):
                raise ValueError("EvoX problem entries require a non-empty id")
            if item.get("mode") not in {"train", "test"}:
                raise ValueError(f"EvoX problem {item.get('id')!r} needs mode train or test")
            if item["id"] in seen:
                raise ValueError(f"EvoX problem {item['id']!r} repeats within one envelope")
            seen.add(item["id"])
            entries.append({key: value for key, value in item.items() if key != "mode"})
        config["problems"] = entries
        return config

    # The whole benchmark configuration except problem modes must match, so
    # the authorities materialize identical tasks; only modes may diverge.
    configurations = {
        authority: normalized(envelope)
        for authority, envelope in (("search", search), ("promotion", promotion))
    }
    roots = {
        authority: (config["repository_path"], config["revision"])
        for authority, config in configurations.items()
    }
    if roots["search"] != roots["promotion"]:
        raise ValueError("EvoX search and promotion must use the same pinned checkout")
    if configurations["search"] != configurations["promotion"]:
        raise ValueError("EvoX search and promotion must cover the same problem definitions")
    modes = {
        authority: {item["mode"] for item in envelope.configuration["benchmark_config"]["problems"]}
        for authority, envelope in (("search", search), ("promotion", promotion))
    }
    if modes != {"search": {"train"}, "promotion": {"test"}}:
        raise ValueError("EvoX optimization requires train-mode search and test-mode promotion")


OPTIMIZER_OPTION_FIELDS = {
    "gepa": frozenset({"steps", "budget", "engine", "reflection"}),
    "meta_harness": frozenset({"iterations", "objective", "proposer"}),
}
"""The single authority for per-method optimizer option keys; experiments
specification validation pins itself against this mapping."""


def run(config: dict, output: Path, *, resume: bool = False, reflection=None, proposer=None):
    """Run a frozen composition; injected models support deterministic contract tests."""
    allowed = {"method", "artifact", "search", "promotion", "optimizer", "max_trials"}
    optional = {"run_id"}
    if set(config) - allowed - optional or not allowed <= set(config):
        raise ValueError("Expected method, artifact, search, promotion, optimizer and max_trials")
    if config["method"] not in {"gepa", "meta_harness"}:
        raise ValueError("Expected a gepa or meta_harness method")
    if "run_id" in config and not isinstance(config["run_id"], str) or (config.get("run_id") == ""):
        raise ValueError("Optional run_id must be a non-empty string")
    option_fields = OPTIMIZER_OPTION_FIELDS[config["method"]]
    if not isinstance(config["optimizer"], dict) or set(config["optimizer"]) - option_fields:
        raise ValueError("Unknown optimizer options")
    envelopes = _envelopes(config)
    budget = TrialBudget(config["max_trials"])
    output = Path(output).resolve()
    if resume and not output.is_dir():
        raise FileNotFoundError("Resume output is missing")
    if resume:
        # Reject before touching anything: symlinked containers or gated files
        # would redirect the entire durable state of another output, and each
        # missing record makes the resume impossible anyway. The stat calls
        # below need search permission, so refuse unreadable containers first.
        for container in (output, output / "history", output / "private"):
            if container.exists() and not os.access(container, os.R_OK | os.X_OK):
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
        if (output / "history").is_symlink() or (output / "private").is_symlink():
            raise FileNotFoundError(
                "Resume requires the original output tree; rerun into a fresh output"
            )
        required_records = (
            ("history/run.sqlite3", "an existing run history"),
            ("private/history-access", "the original output's access token"),
            ("private/baseline.json", "the original output's baseline record"),
            ("private/search-calls.json", "the original output's call journals"),
            ("private/promotion-calls.json", "the original output's call journals"),
            ("private/method-calls.json", "the original output's call journals"),
        )
        for relative, description in required_records:
            record = output / relative
            if not record.is_file():
                raise FileNotFoundError(f"Resume requires {description}; rerun into a fresh output")
        # The history database is mutated in place; a hard link shares its
        # storage with another tree, so resuming would write past this lock.
        if (output / "history" / "run.sqlite3").stat().st_nlink != 1:
            raise FileNotFoundError(
                "Resume requires the original output tree; rerun into a fresh output"
            )
        # Everything this run may write must be absent or of the right kind,
        # and nothing anywhere in the tree may be a symlink: both would
        # redirect new durable state past this output's lock.
        for relative in (
            "private/search.json",
            "private/promotion.json",
            "private/search-result.json",
            "summary.json",
            "experiment.json",
        ):
            path = output / relative
            if path.exists() and not path.is_file():
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
        for relative in (
            "selected",
            "history/blobs",
            "private/search",
            "private/promotion",
            "private/proposer",
        ):
            path = output / relative
            if path.exists() and not path.is_dir():
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
        if not os.access(output, os.R_OK):
            raise FileNotFoundError(
                "Resume requires the original output tree; rerun into a fresh output"
            )
        for path in output.rglob("*"):
            # rglob silently skips unlistable directories, so an unreadable
            # directory would hide symlinks from this sweep; listing also needs
            # search permission for the lstat calls below to succeed.
            if path.is_symlink() or (path.is_dir() and not os.access(path, os.R_OK | os.X_OK)):
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
    output.mkdir(parents=True, exist_ok=resume, mode=0o700)
    lock_path = output / ".lock"
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise RuntimeError("Optimization lock path is not a regular file")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Optimization run is already owned by another process") from exc
        return _run_locked(config, output, envelopes, budget, resume, reflection, proposer)


def _run_locked(config, output, envelopes, budget, resume, reflection, proposer):
    private = output / "private"
    private.mkdir(exist_ok=True, mode=0o700)
    access_path = private / "history-access"
    if not resume:
        with access_path.open("x") as stream:
            access_path.chmod(0o600)
            stream.write(secrets.token_hex(32))
    access_token = access_path.read_text()
    repository = RunRepository(output / "history", protected_access_token=access_token)
    run_id = config.get("run_id") or config["method"]
    if resume:
        # A rejected resume must leave no repository rows or journal writes
        # behind: validate the target run and the persisted call identity
        # before any further construction.
        from alphahebe.runs import UnknownRecordError

        try:
            repository.get_run(run_id)
        except UnknownRecordError as exc:
            raise ValueError(
                f"Resume target run {run_id!r} not found; rerun into a fresh output"
            ) from exc
        for authority in ("search", "promotion"):
            journal_path = private / f"{authority}-calls.json"
            if journal_path.exists():
                persisted = json.loads(journal_path.read_text())["state"]["identity"]
                if persisted.get("config_digest") != digest(config):
                    raise ValueError(f"{authority.capitalize()} resume identity changed")
    artifact = config["artifact"]
    options = config["optimizer"]
    executors = []
    if config["method"] == "gepa":
        if set(artifact) != {"kind", "agent"} or artifact["kind"] != "configuration":
            raise ValueError("GEPA CLI requires a configuration artifact with one prompt slot")
        policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "system_prompt"))}))
        adapter = ConfigurationArtifactAdapter(
            repository, run_id, policy=policy, method_id=config["method"]
        )
        for authority, envelope in zip(("search", "promotion"), envelopes, strict=True):
            executors.append(DianaExecutor(private / authority, envelope))
        if reflection is None:
            from alphahebe.integrations.openai import OpenAIMessageLLM

            reflection = OpenAIMessageLLM(**options["reflection"])
        proposer_identity = reflection.run_identity
        from alphahebe.methods.gepa.provenance import backend_identity

        proposer_identity = {"reflection": proposer_identity, "backend": backend_identity()}
    else:
        from alphahebe.integrations.diana.harness_source import HarnessSourceDianaExecutor
        from alphahebe.integrations.diana.source import SourceArtifactAdapter

        if set(artifact) != {"kind", "workspace", "revision", "entrypoint", "agent"}:
            raise ValueError("Source artifact requires workspace, revision, entrypoint and agent")
        if artifact["kind"] != "source":
            raise ValueError("Meta-Harness CLI requires a source artifact")
        policy = SourceMutationPolicy(
            frozenset({SourceSelector(artifact["entrypoint"], "replace_file")})
        )
        adapter = SourceArtifactAdapter(
            repository,
            run_id,
            revision=artifact["revision"],
            policy=policy,
            method_id=config["method"],
        )
        for authority, envelope in zip(("search", "promotion"), envelopes, strict=True):
            executors.append(
                HarnessSourceDianaExecutor(
                    private / authority,
                    envelope,
                    materializer=adapter.materializer,
                    agent=artifact["agent"],
                    entrypoint=artifact["entrypoint"],
                )
            )
        if proposer is None:
            proposer_options = dict(options["proposer"])
            kind = proposer_options.pop("kind", "codex")
            if kind == "codex":
                from alphahebe.integrations.codex import CodexProposer

                proposer = CodexProposer(workspace=private / "proposer", **proposer_options)
            elif kind == "structured_chat":
                from alphahebe.integrations.structured_chat import StructuredChatCodeProposer

                proposer = StructuredChatCodeProposer(**proposer_options)
            else:
                raise ValueError(f"Unknown source proposer kind: {kind!r}")
        proposer_identity = proposer.identity
    identity = {
        "config_digest": digest(config),
        "method": config["method"],
        "search": executors[0].identity,
        "promotion": executors[1].identity,
        "proposer": proposer_identity,
    }
    # Run creation is idempotent only for an exactly matching immutable manifest.
    repository.create_run(run_id, identity)
    if resume:
        baseline_id = json.loads((private / "baseline.json").read_text())["version"]
        baseline = repository.get_version(baseline_id)
    else:
        if config["method"] == "meta_harness":
            source = adapter.materializer.load(artifact["workspace"])
            if set(source.files) != {artifact["entrypoint"]}:
                raise ValueError("Pi optimization requires a single self-contained extension tree")
        baseline = adapter.seed(
            artifact["agent"] if config["method"] == "gepa" else artifact["workspace"]
        )
        write_json(private / "baseline.json", {"version": baseline.version_id})
    journals, collectors = [], []
    for authority, executor, envelope in zip(
        ("search", "promotion"), executors, envelopes, strict=True
    ):
        path = private / f"{authority}.json"
        if path.exists() and json.loads(path.read_text()) != json.loads(
            json.dumps(asdict(envelope))
        ):
            raise ValueError("Persisted evaluation envelope changed")
        write_json(path, asdict(envelope))
        journal = SearchJournal(private / f"{authority}-calls.json", identity, resume=resume)
        journals.append(journal)
        collectors.append(
            JournalEvidenceCollector(
                RepositoryEvidenceCollector(
                    DianaEvidenceCollector(repository, executor),
                    repository,
                    run_id=run_id,
                    authority=authority,
                    envelope=executor.identity,
                ),
                journal,
                repository,
                run_id,
                authority,
                access_token=access_token if authority == "promotion" else None,
            )
        )
    method_journal = SearchJournal(private / "method-calls.json", identity, resume=resume)
    feedback = TrainingFeedback(collectors[0], executors[0])
    if config["method"] == "gepa":
        from alphahebe.methods.gepa.workflow import GEPAWorkflowOptimizer

        def replace_prompt(parent, prompt):
            child = copy.deepcopy(parent)
            child["config"]["system_prompt"] = prompt
            adapter.validate_candidate(parent, child, policy)
            return child

        method = GEPAWorkflowOptimizer(
            read_prompt=lambda candidate: candidate["config"]["system_prompt"],
            replace_prompt=replace_prompt,
            candidate_digest=adapter.candidate_digest,
            reflection_llm=reflection,
            steps=options.get("steps", 1),
            compute_budget=ComputeBudget.from_config(options.get("budget")),
            optimizer_config=options.get("engine"),
            journal=method_journal,
            run_identity=identity,
            feedback=feedback,
        )
    else:
        from alphahebe.integrations.source_search import SourceFileAdapter
        from alphahebe.methods.meta_harness import MetaHarnessOptimizer

        method = MetaHarnessOptimizer(
            artifact_adapter=SourceFileAdapter(adapter.materializer),
            proposer=proposer,
            objective=options["objective"],
            iterations=options.get("iterations", 1),
            journal=method_journal,
            feedback=feedback,
        )
    result = WorkflowOptimizationController(
        method,
        adapter,
        budget=budget,
        mutation_policy=policy,
        search_collector=collectors[0],
        promotion_collector=collectors[1],
        repository=repository,
        run_id=run_id,
    ).run(baseline)
    if result.reason != "no_change" and result.candidate_version is None:
        raise RuntimeError(f"Optimization failed: {result.reason}; inspect recorded rejection")
    if result.reason == "no_change":
        # An unchanged winner still needs a held-out baseline measurement and a
        # valid export/replay target. Do not rerun it as a fictitious new candidate.
        heldout = collectors[1].collect(baseline, "incumbent")
        if heldout.status != "complete":
            raise RuntimeError("Promotion execution failed; inspect private evidence")
        execution_id = collectors[1].execution_id_for("incumbent")
    else:
        if result.incumbent.status != "complete" or result.candidate.status != "complete":
            raise RuntimeError("Promotion execution failed; inspect private evidence")
        execution_id = collectors[1].execution_id_for(
            "candidate" if result.promoted else "incumbent"
        )
        repository.record_promotion(
            run_id=run_id,
            incumbent_execution_id=collectors[1].execution_id_for("incumbent"),
            candidate_execution_id=collectors[1].execution_id_for("candidate"),
            selected_version_id=result.selected_version.version_id,
            outcome="promoted" if result.promoted else "retained",
            reason=result.reason,
            idempotency_key="final-promotion",
        )
    for journal in journals:
        journal.finish()
    snapshot = {
        "method": config["method"],
        "run_id": run_id,
        "search_record": dict(result.proposal.search_record) if result.proposal else {},
        "mutation_record": dict(result.proposal.mutation_record) if result.proposal else {},
        "call_journals": {
            journal.path.name: digest(journal.state) for journal in [*journals, method_journal]
        },
    }
    write_json(private / "search-result.json", snapshot)
    repository.link_method_checkpoint(
        run_id=run_id,
        method_id=config["method"],
        checkpoint_ref="private/search-result.json",
        checkpoint_digest=digest(snapshot),
        repository_high_water_mark=repository.high_water_mark(run_id),
    )
    selected_path = output / "selected"
    if not selected_path.exists():
        export_artifact(repository, result.selected_version.version_id, selected_path)
    else:
        manifest = json.loads((selected_path / "manifest.json").read_text())
        if (
            hashlib.sha256((selected_path / "payload.bin").read_bytes()).hexdigest()
            != result.selected_version.artifact_digest
            or manifest["version"]["version_id"] != result.selected_version.version_id
        ):
            raise ValueError("Existing export differs from the selected artifact")
    summary = {
        "run_id": run_id,
        "selected_version": result.selected_version.version_id,
        "selected_execution": execution_id,
        "baseline_version": baseline.version_id,
        "promoted": result.promoted,
        "reason": result.reason,
        "trial_count": result.trial_count,
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if "workspace" in config.get("artifact", {}):
        config["artifact"]["workspace"] = str(
            (args.config.resolve().parent / config["artifact"]["workspace"]).resolve()
        )
    print(json.dumps(run(config, args.output, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()

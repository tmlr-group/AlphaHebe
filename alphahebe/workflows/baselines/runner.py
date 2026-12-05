"""One frozen experiment arm: evaluation, harness optimization or model training.

The runner owns no optimization logic. It resolves the frozen specification into
the existing executor, optimization-controller and training boundaries, then
persists one report with the selected artifact locations.
"""

from __future__ import annotations

import os
import re
import secrets
import subprocess
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.ale_bench import bind_pi_ale_workspace
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    DianaExecutor,
    EvaluationEnvelope,
)
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.runs import RepositoryError, RunRepository
from alphahebe.runs.models import export_model
from alphahebe.runs.operations import export_artifact
from alphahebe.workflows.baselines.config import (
    BENCHMARK_PLUGINS,
    IMAGE_ENV,
    MODEL_ALGORITHMS,
    SCHEMA,
    BaselineSpec,
    SpecificationError,
    _authority_problems,
    spec_digest,
    task_ids,
)

_IMAGE = re.compile(r"^sha256:[0-9a-f]{64}$")

_PUBLIC_BENCHMARK_METADATA = {
    "terminal_bench2": (
        "docker_image",
        "tests_dir",
        "category",
        "difficulty",
        "build_timeout_sec",
        "timeout_sec",
        "task_dir",
        "execution_id",
    ),
    "swe_bench": (
        "source",
        "dataset_index",
        "instance_id",
        "repo",
        "base_commit",
        "version",
        "environment_setup_commit",
        "execution_id",
    ),
}


def run_baseline(
    spec: BaselineSpec, output: str | Path, *, resume: bool = False, scorer_preflight=None
) -> dict:
    """Execute one arm end to end and persist its report under ``output``."""
    output = Path(output).resolve()
    if resume and not output.is_dir():
        raise FileNotFoundError("Resume requires an existing run directory")
    algorithm = spec.algorithm.name
    if resume and algorithm not in ("gepa", "meta_harness"):
        raise ValueError(
            "Only optimization arms support resume; evaluation and training reruns "
            "must be explicit linked replays instead"
        )
    if algorithm == "none":
        result = _run_evaluation_arm(spec, output, scorer_preflight=scorer_preflight)
    elif algorithm in MODEL_ALGORITHMS:
        result = _run_model_arm(spec, output, scorer_preflight=scorer_preflight)
    else:
        from alphahebe.integrations.diana.optimization.optimize import run as run_optimization

        result = run_optimization(_optimize_config(spec), output, resume=resume)
        # The optimizer owns output creation and all recovery admission checks.
        if scorer_preflight is not None:
            write_json(output / "scorer-preflight.json", scorer_preflight)
    experiment = {
        "schema": SCHEMA,
        "spec_digest": spec_digest(spec),
        "spec": spec.resolved(),
        "result": result,
    }
    write_json(output / "experiment.json", experiment)
    return experiment


def _image_id(spec: BaselineSpec) -> str:
    value = spec.harness.image
    if value is None and spec.harness.image_env is not None:
        value = os.environ.get(spec.harness.image_env)
    elif value is None:
        value = os.environ.get(IMAGE_ENV.get(spec.harness.name, ""))
    value = (value or "").strip()
    if not value:
        expected = spec.harness.image_env or IMAGE_ENV.get(spec.harness.name)
        raise SpecificationError(
            "harness image is required: set harness.image or export the image-ID "
            f"environment variable {expected!r}"
        )
    if not _IMAGE.fullmatch(value):
        raise SpecificationError(
            f"harness image {value!r} must be an installed sha256:<64 hex> image ID"
        )
    return value


def _api_base(spec: BaselineSpec) -> str:
    model = spec.model
    value = (model.api_base or "").strip() or (
        (os.environ.get(model.api_base_env) or "").strip() if model.api_base_env else ""
    )
    if not value:
        raise SpecificationError(
            "model endpoint is required: set model.api_base or export "
            f"{(model.api_base_env or 'OPENAI_BASE_URL')!r}"
        )
    return _public_endpoint(value, "model.api_base")


def _public_endpoint(value: str, label: str) -> str:
    """Reject credentials in a URL before it can enter a durable specification."""
    if not isinstance(value, str) or not value.strip():
        raise SpecificationError(f"{label} must be an absolute HTTP(S) URL")
    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise SpecificationError(f"{label} must be an absolute HTTP(S) URL") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise SpecificationError(f"{label} must be an absolute HTTP(S) URL")
    if parsed.username is not None or parsed.password is not None:
        raise SpecificationError(f"{label} must not contain URL userinfo or credentials")
    if parsed.query or parsed.fragment:
        raise SpecificationError(f"{label} must not contain a query or fragment")
    return value


def _agent_material(spec: BaselineSpec) -> dict:
    settings = dict(spec.harness.config)
    images = {}
    model = spec.model.name
    if spec.harness.name == "opencode":
        # OpenCode's `model` is a CLI provider/model selector, while the baseline
        # model name is the literal serving ID (which may itself contain '/').
        model = f"custom/{spec.model.name}"
        settings.setdefault("model_name", spec.model.name)
        explicit_image = spec.harness.image is not None or spec.harness.image_env is not None
        container = settings.get("controller_mode", "host") in {"docker", "podman"}
        if explicit_image or (
            container and "controller_image" not in settings and "prepared_runtime" not in settings
        ):
            if "controller_image" in settings or "prepared_runtime" in settings:
                raise SpecificationError(
                    "OpenCode image has multiple authorities; use harness.image/image_env "
                    "or controller_image/prepared_runtime"
                )
            images["controller_image"] = _image_id(spec)
    elif (
        spec.harness.name in {"pi", "deepseek_harness"}
        and settings.get("runtime", "podman") == "podman"
    ):
        # Terminal-Bench and SWE-bench native agents own a benchmark-specific
        # task image selected by Diana for each instance.
        images["image"] = _image_id(spec)
    config = {
        **settings,
        # Frozen specification inputs win over any passthrough harness settings.
        **images,
        "model": model,
        "api_base": _api_base(spec),
    }
    material = {"name": spec.harness.name, "version": spec.harness.version, "config": config}
    DianaAgentConfigCodec().validate(material)
    if spec.harness.name == "opencode":
        from alphahebe.integrations.diana.runtime.native import validate_target_config

        validate_target_config(material)
    return material


def _reject_task_cap(config: dict, inventory: int, authority: str) -> None:
    """A task cap may never silently shrink an explicitly frozen inventory.

    Mirrors the plugins' ``int(max_tasks)`` coercion: quoted or float caps
    truncate on the worker, so they are coerced and checked here too instead
    of bypassing the guard.
    """
    cap = config.get("max_tasks")
    if cap is None:
        return
    if isinstance(cap, bool):
        raise SpecificationError(
            f"benchmark.config.max_tasks={cap!r} must be an integer task cap, not a boolean"
        )
    try:
        cap = int(cap)
    except (TypeError, ValueError, OverflowError):
        raise SpecificationError(
            f"benchmark.config.max_tasks={config['max_tasks']!r} is not an integer task cap"
        ) from None
    if cap < inventory:
        raise SpecificationError(
            f"benchmark.config.max_tasks={cap} would truncate the frozen "
            f"{authority} inventory of {inventory} problems; raise the cap or "
            "shrink the declared split instead of silently changing the "
            "evaluated task set"
        )


def _benchmark_config(spec: BaselineSpec, authority: str) -> dict:
    config = dict(spec.benchmark.config)
    if spec.benchmark.name == "ale_bench":
        problems = _authority_problems(spec, authority)
        if not problems:
            raise SpecificationError(f"{authority} has an empty ALE-Bench problem set")
        _reject_task_cap(config, len(problems), authority)
        config["problem_ids"] = list(problems)
    elif spec.benchmark.name == "evox_problems":
        mode = "train" if authority in ("search", "training") else "test"
        selected = set(_authority_problems(spec, authority))
        problems = [item for item in config.get("problems", []) if item["id"] in selected]
        if not problems:
            raise SpecificationError(f"{authority} has an empty EvoX problem set")
        # No cap check here: load_spec rejects a max_tasks key for evox as
        # dead configuration the plugin would never honor.
        config["problems"] = [{**item, "mode": mode} for item in problems]
    return config


def _scorer_config(spec: BaselineSpec, authority: str) -> dict:
    config = dict(spec.benchmark.scorer_config)
    if config.get("api_base") is not None:
        config["api_base"] = _public_endpoint(
            config["api_base"], "benchmark.scorer_config.api_base"
        )
    if spec.benchmark.name == "ale_bench":
        config["evaluation_mode"] = "public" if authority in ("search", "training") else "private"
    return config


def _envelope_kwargs(spec: BaselineSpec, authority: str, *, credentials: bool) -> dict:
    benchmark = spec.benchmark
    configuration = {
        "benchmark_name": benchmark.name,
        "scorer_name": benchmark.name,
        "benchmark_config": _benchmark_config(spec, authority),
        "scorer_config": _scorer_config(spec, authority),
        "num_samples": benchmark.num_samples,
        "task_retries": benchmark.task_retries,
        **({"max_concurrent": benchmark.max_concurrent} if benchmark.max_concurrent != 1 else {}),
    }
    if benchmark.ale_feedback is not None:
        configuration.update(ale_feedback=benchmark.ale_feedback, task_retries=0)
        configuration["scorer_config"]["evaluation_mode"] = "private"
    if spec.algorithm.name not in MODEL_ALGORITHMS:
        configuration = bind_pi_ale_workspace(
            configuration, agent_name=spec.harness.name, agent_config=spec.harness.config
        )
    kwargs = {
        "configuration": configuration,
        "imports": (BENCHMARK_PLUGINS[benchmark.name],),
        "timeout_seconds": benchmark.timeout_seconds,
        "provenance_mode": benchmark.provenance_mode,
        "public_metadata_keys": _PUBLIC_BENCHMARK_METADATA.get(benchmark.name, ()),
    }
    if not credentials:
        return kwargs
    # The target agent credential always enters through the agent channel; the
    # HLE semantic judge additionally reads its key through the scorer channel.
    kwargs["credential_env"] = {"api_key": spec.model.api_key_env}
    if benchmark.name == "hle_verified":
        judge = spec.proposer
        key_env = (judge.api_key_env if judge and judge.api_key_env else None) or (
            spec.model.api_key_env
        )
        kwargs["scorer_credential_env"] = {"api_key": key_env}
    elif benchmark.name == "evox_problems" and benchmark.scorer_config.keys() & {
        "sky_festival",
        "hotpot_qa",
    }:
        kwargs["scorer_credential_env"] = {"api_key": "SKYDISCOVER_SCORER_API_KEY"}
    return kwargs


def _git(workspace: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(workspace), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


def _source_revision(workspace: Path, entrypoint: str, *, full_harness: bool = False) -> str:
    """Validate the meta-harness workspace against its own pinned git repository."""
    try:
        toplevel = _git(workspace, "rev-parse", "--show-toplevel")
        tracked = _git(workspace, "ls-files").splitlines()
        dirty = _git(workspace, "status", "--porcelain", "--untracked-files=all")
        revision = _git(workspace, "rev-parse", "HEAD")
    except (subprocess.CalledProcessError, OSError) as exc:
        raise SpecificationError(
            f"harness.source.workspace {str(workspace)!r} is not a usable git repository; "
            "prepare it with git init && git add <entrypoint> && git commit"
        ) from exc
    if Path(toplevel).resolve() != workspace.resolve():
        raise SpecificationError(
            f"harness.source.workspace {str(workspace)!r} is tracked by the enclosing "
            f"repository {toplevel!r}; prepare a standalone single-file git workspace"
        )
    if (not full_harness and tracked != [entrypoint]) or (
        full_harness and entrypoint not in tracked
    ):
        raise SpecificationError(
            f"meta_harness requires one tracked source file; tracked files: {tracked or ['<none>']}"
        )
    if dirty:
        raise SpecificationError(
            "harness.source.workspace must be clean (commit or remove untracked "
            f"files); status: {dirty.splitlines()[:3]}"
        )
    return revision


def _proposer_base_url(spec: BaselineSpec) -> str:
    proposer = spec.proposer
    value = (proposer.api_base or "").strip() or (
        (os.environ.get(proposer.api_base_env) or "").strip() if proposer.api_base_env else ""
    )
    if not value:
        raise SpecificationError(
            "proposer endpoint is required: set proposer.api_base or export "
            f"{(proposer.api_base_env or 'OPENAI_BASE_URL')!r}"
        )
    return _public_endpoint(value, "proposer.api_base")


def _optimize_config(spec: BaselineSpec) -> dict:
    algorithm = spec.algorithm.name
    agent = _agent_material(spec)
    options = dict(spec.algorithm.optimizer)
    proposer = spec.proposer
    # A ChatGPT-login meta proposer authenticates through its read-only auth
    # file and has no endpoint at all; resolving one would force deployments
    # to configure a placeholder URL. Explicitly mixing auth_file with
    # endpoint overrides stays a configuration error.
    override = options.get("proposer")
    auth_login = (
        algorithm != "gepa"
        and isinstance(override, dict)
        and override.get("kind", "codex") == "codex"
        and bool(override.get("auth_file"))
    )
    if auth_login and ("base_url" in override or "api_key_env" in override):
        raise SpecificationError(
            "optimizer.proposer.auth_file excludes explicit endpoint overrides"
        )
    pi_proposer = (
        algorithm == "meta_harness" and isinstance(override, dict) and override.get("kind") == "pi"
    )
    remote_proposer = isinstance(override, dict) and override.get("kind") == "codex_remote"
    base_url = "" if auth_login or pi_proposer or remote_proposer else _proposer_base_url(spec)
    if algorithm == "gepa":
        reflection = {
            "base_url": base_url,
            "model": proposer.model,
            "api_key_env": proposer.api_key_env or "OPENAI_API_KEY",
            "max_tokens": proposer.max_tokens,
            "request_timeout_s": proposer.request_timeout_s,
        }
        reflection.update(options.pop("reflection", {}))
        reflection["base_url"] = _public_endpoint(
            reflection["base_url"], "optimizer.reflection.base_url"
        )
        options["reflection"] = reflection
        artifact = {"kind": "configuration", "agent": agent}
    else:
        if pi_proposer:
            proposer_config = {}
        elif auth_login or remote_proposer:
            proposer_config = {
                "model": proposer.model,
                "timeout_seconds": proposer.timeout_seconds,
            }
        else:
            proposer_config = {
                "base_url": base_url,
                "model": proposer.model,
                "api_key_env": proposer.api_key_env or "OPENAI_API_KEY",
                "timeout_seconds": proposer.timeout_seconds,
            }
        if isinstance(override, dict) and override.get("kind") == "structured_chat":
            proposer_config.update(
                max_tokens=proposer.max_tokens, request_timeout_s=proposer.request_timeout_s
            )
        proposer_config.update(options.pop("proposer", {}))
        if "base_url" in proposer_config:
            proposer_config["base_url"] = _public_endpoint(
                proposer_config["base_url"], "optimizer.proposer.base_url"
            )
        options["proposer"] = proposer_config
        source = spec.harness.source or {}
        workspace = Path(source["workspace"]).resolve()
        entrypoint = source["entrypoint"]
        artifact = {
            "kind": "source",
            "workspace": str(workspace),
            "revision": _source_revision(workspace, entrypoint),
            "entrypoint": entrypoint,
            "agent": agent,
        }
    result = {
        "method": algorithm,
        "artifact": artifact,
        "search": _envelope_kwargs(spec, "search", credentials=True),
        "optimizer": options,
        "max_trials": spec.max_trials,
        "run_id": spec.run_id or spec.default_run_id,
    }
    if spec.acceptance.promotion == "disabled":
        result["acceptance"] = {"promotion": "disabled"}
    else:
        result["promotion"] = _envelope_kwargs(spec, "promotion", credentials=True)
    return result


def _new_repository(output: Path) -> RunRepository:
    private = output / "private"
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    access_path = private / "history-access"
    if not access_path.exists():
        with access_path.open("x") as stream:
            access_path.chmod(0o600)
            stream.write(secrets.token_hex(32))
    return RunRepository(output / "history", protected_access_token=access_path.read_text())


def _execution_cost(repository: RunRepository, execution_id: str) -> dict | None:
    """Report a recorded execution's measured cost, preserving unknown as null."""
    try:
        record = repository.get_execution(execution_id)
    except (RepositoryError, KeyError):
        return None
    cost = record.cost
    return dict(cost) if isinstance(cost, Mapping) and cost else None


def _run_evaluation_arm(spec: BaselineSpec, output: Path, *, scorer_preflight=None) -> dict:
    material = _agent_material(spec)
    envelope = EvaluationEnvelope(**_envelope_kwargs(spec, "promotion", credentials=True))
    authority = "promotion" if envelope.provenance_mode == "verified" else "search"
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    if scorer_preflight is not None:
        write_json(output / "scorer-preflight.json", scorer_preflight)
    repository = _new_repository(output)
    run_id = spec.run_id or spec.default_run_id
    executor = DianaExecutor(output / "private" / authority, envelope)
    repository.create_run(
        run_id,
        {
            "schema": "alphahebe.baseline-evaluation.v1",
            "spec_digest": spec_digest(spec),
            authority: executor.identity,
        },
    )
    attempt = repository.record_attempt(
        run_id=run_id, method_id="baseline", status="materialized", idempotency_key="baseline"
    )
    baseline = repository.commit_artifact(
        run_id=run_id,
        attempt_id=attempt.attempt_id,
        payload=DianaAgentConfigCodec().dump(material),
        idempotency_key="baseline",
    )
    collector = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, executor),
        repository,
        run_id=run_id,
        authority=authority,
        envelope=executor.identity,
    )
    evidence = collector.collect(baseline, "baseline")
    if evidence.status != "complete":
        raise RuntimeError(
            "Baseline evaluation failed; inspect the private execution record "
            "before rerunning anything"
        )
    export_artifact(repository, baseline.version_id, output / "selected")
    # Coverage counts distinct tasks, never task x sample records; the
    # executor validates the reward vector as a clean cross-product. ALE and
    # EvoX count against their frozen id-mapped inventories. HLE-Verified
    # deliberately has no Diana task-id mapping (dataset identity governs
    # it), so its task count is derived from the validated cross-product
    # itself: records / declared samples-per-task.
    records = len(evidence.rewards)
    if spec.benchmark.name == "hle_verified":
        # The structured field is the only knob that governs sampling (it is
        # the envelope's validated top-level num_samples); benchmark.config
        # copies are rejected at load time as dead configuration.
        samples_per_task = spec.benchmark.num_samples
        task_count, remainder = divmod(records, samples_per_task)
    else:
        covered = task_ids(spec, "promotion")
        task_count = len(covered)
        samples_per_task, remainder = divmod(records, task_count) if task_count else (0, records)
    summary = {
        "run_id": run_id,
        "algorithm": "none",
        "selected_version": baseline.version_id,
        "selected_execution": collector.execution_id_for("baseline"),
        "score": evidence.score,
        "task_count": task_count,
        "samples_per_task": samples_per_task if remainder == 0 else None,
        "successful_samples": sum(evidence.successes),
        "cost": {
            "prompt_tokens": evidence.cost.prompt_tokens,
            "completion_tokens": evidence.cost.completion_tokens,
            "wall_seconds": evidence.cost.wall_seconds,
        },
        "artifacts": {
            "selected": str(output / "selected"),
            "history": str(output / "history"),
            "private": str(output / "private"),
        },
    }
    write_json(output / "summary.json", summary)
    return summary


def _run_model_arm(spec: BaselineSpec, output: Path, *, scorer_preflight=None) -> dict:
    from alphahebe.backends.verl.runtime.distributed import DistributedTraining
    from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
    from alphahebe.integrations.bindings.huggingface import capture_checkpoint
    from alphahebe.integrations.diana.models.config import ModelHarnessConfig
    from alphahebe.integrations.diana.models.evaluation import DianaModelEvaluator
    from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
    from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
    from alphahebe.optimization.lifecycle.model import ModelOptimizationController
    from alphahebe.optimization.methods.model.sft.selection import SFTSelection

    training = spec.training
    algorithm = spec.algorithm.name
    checkpoint = capture_checkpoint(spec.model.checkpoint_path)
    harness = ModelHarnessConfig(training.harness, config=dict(training.harness_config))
    training_envelope = EvaluationEnvelope(**_envelope_kwargs(spec, "training", credentials=False))
    promotion_envelope = EvaluationEnvelope(
        **_envelope_kwargs(spec, "promotion", credentials=False)
    )
    plan = SamplingPlan(
        f"{algorithm}-round-1",
        checkpoint.policy,
        task_ids(spec, "training"),
        training.group_size,
        training.max_new_tokens,
        training.temperature,
        training.seed,
    )
    request = ModelTrainingRequest(
        algorithm,
        checkpoint,
        plan,
        training.total_steps,
        training.learning_rate,
        training.micro_batch_size,
        training.max_prompt_tokens,
        data_selection=SFTSelection(**training.selection) if algorithm == "sft" else None,
        lora=training.lora,
        max_rollout_logprob_error=training.max_rollout_logprob_error,
        replay_rollout_routes=training.replay_rollout_routes,
        codapo=training.codapo,
    )
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    if scorer_preflight is not None:
        write_json(output / "scorer-preflight.json", scorer_preflight)
    repository = _new_repository(output)
    run_id = spec.run_id or spec.default_run_id
    evaluator = DianaModelEvaluator(
        repository,
        output / "private-evaluation",
        promotion_envelope,
        task_ids=task_ids(spec, "promotion"),
        max_new_tokens=training.max_new_tokens,
        temperature=training.temperature,
        seed=training.seed,
        device=training.device,
        harness=harness,
        python=training.python,
        gpu=training.gpu,
        library_path=training.library_path,
    )
    # The local-model GRPO baseline uses Diana's native single-turn token client.
    # Explicit multi-turn harnesses remain the sampling authority for training
    # and promotion; selecting Pi must never fall back to the single-turn path.
    trainer = VerlTrainingBackend(
        training.python,
        output / "jobs",
        training_envelope,
        gpu=training.gpu,
        harness=None if algorithm != "sft" and harness.name == "hebe_local_model" else harness,
        timeout_seconds=training.timeout_seconds,
        library_path=training.library_path,
        allocator_strategy=training.allocator_strategy,
        **(
            {"distributed": DistributedTraining.from_dict(training.distributed)}
            if training.distributed is not None
            else {}
        ),
    )
    result = ModelOptimizationController(repository, trainer, evaluator).run(run_id, request)
    # The selected version is the deliverable; the final trained candidate is
    # exported under its own name only when the gate did not select it.
    exported = export_model(
        repository, result.selected_version.version_id, output / "exported-model"
    )
    final_candidate = result.candidate_versions[-1]
    selected_is_candidate = result.selected_version.version_id == final_candidate.version_id
    exported_candidate = (
        export_model(repository, final_candidate.version_id, output / "exported-candidate")
        if not selected_is_candidate
        else None
    )
    summary = {
        "run_id": run_id,
        "algorithm": algorithm,
        "training_execution": result.training_execution_id,
        "selected_version": result.selected_version.version_id,
        "candidate_version": final_candidate.version_id,
        "decision": {
            "outcome": result.decision.outcome,
            "reason": result.decision.reason,
            "incumbent_execution": result.decision.incumbent_execution_id,
            "candidate_execution": result.decision.candidate_execution_id,
        },
        # Aggregate numeric outcomes for the unified report; item-level
        # protected evidence stays in the private repository records, and
        # unknown values are preserved as null rather than guessed.
        "metrics": {
            "incumbent_score": result.incumbent_score,
            "candidate_score": result.candidate_score,
            "selected_score": (
                result.candidate_score if selected_is_candidate else result.incumbent_score
            ),
        },
        "costs": {
            "training": _execution_cost(repository, result.training_execution_id),
            "incumbent_evaluation": _execution_cost(
                repository, result.decision.incumbent_execution_id
            ),
            "candidate_evaluation": _execution_cost(
                repository, result.decision.candidate_execution_id
            ),
        },
        "artifacts": {
            "exported_model": str(exported),
            **(
                {"exported_candidate": str(exported_candidate)}
                if exported_candidate is not None
                else {}
            ),
            "history": str(output / "history"),
            "jobs": str(output / "jobs"),
        },
    }
    write_json(output / "summary.json", summary)
    return summary

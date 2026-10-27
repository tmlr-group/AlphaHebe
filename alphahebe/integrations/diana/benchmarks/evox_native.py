"""Original EvoX verifiers calling candidate-only native sandbox RPC proxies.

The trusted process imports only pinned evaluator/helper code. Candidate source
is never imported, executed or unpickled here. The two legacy pickle transports
are replaced at their transport function, leaving their verifier/scoring bodies
unchanged. Prepared task data remains scorer-private, including ARC solutions.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.abc
import importlib.util
import inspect
import io
import json
import math
import os
import re
import sys
import tempfile
import types
import uuid
from collections.abc import Mapping
from pathlib import Path

from alphadiana.benchmarks.base import Benchmark, BenchmarkTask
from alphadiana.benchmarks.registry import BenchmarkRegistry
from alphadiana.scorer.base import Scorer, ScoreResult
from alphadiana.scorer.registry import ScorerRegistry

from alphahebe.integrations.diana.artifacts import canonical_bytes

from . import _evox_native_codec
from ._evox_native_codec import Codec
from .evox_problems import EvoXEvaluationError, _tree_digest, _verify_checkout

NAME = "evox_native"
CANDIDATE_INPUT_CONTRACT = (
    "Candidate functions receive call-by-value snapshots of their public arguments. "
    "The verifier retains immutable original inputs. In-place changes reach verification "
    "only through explicit returned values; return every required array, tensor, table "
    "or topology. PRISM placement returns references to original input Models; changing "
    "a Model's model_size, req_rate, slo or other input fields cannot change verification. "
    "This is an isolated adapter protocol, not identical to unrestricted in-process execution."
)
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_AUTHORITIES = {"search", "promotion", "final_held_out"}


def _verdict_excerpt(value):
    """Expose the candidate verdict, not its private sandbox traceback paths."""
    text = str(value).strip()
    try:
        diagnostic = json.loads(text)
    except (ValueError, TypeError):
        diagnostic = None
    if isinstance(diagnostic, dict):
        category = diagnostic.get("exception_type")
        if isinstance(category, str) and category.isidentifier() and len(category) <= 128:
            return category + ": candidate execution failed"
    exception = re.search(r"\b([A-Za-z_]\w*(?:Error|Exception|Interrupt)):", text)
    if exception:
        return exception.group(1) + ": candidate execution failed"
    if "Traceback (most recent call last):" in text:
        text = text.splitlines()[-1]
    return re.sub(r"/(?:[^\s'\"]+/)*[^\s'\"]+", "<path>", text)[:2000]


def _correctness(task, metrics, has_candidate_error):
    if task["id"] == "arc_agi_2":
        key = "combined_score" if task["authority"] == "final_held_out" else "train_pass_at_2_score"
        return (
            not has_candidate_error and metrics.get(key) == 1.0,
            "all original held-out pass@2 cases correct"
            if task["authority"] == "final_held_out"
            else "all original training pass@2 cases correct",
        )
    return (
        not has_candidate_error and metrics.get("validity", 1) != 0,
        "original feasibility/validity verdict; not objective optimality",
    )


def _file(value, expected, label):
    path = Path(value).resolve(strict=True)
    if not path.is_file() or not isinstance(expected, str) or not _SHA256.fullmatch(expected):
        raise ValueError(f"{label} requires a regular file and exact sha256")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{label} content changed")
    return str(path)


def validate_native_task(spec, authority="search"):
    """Resolve one prepared task before model contact and again before scoring."""
    if authority not in _AUTHORITIES or not isinstance(spec, Mapping):
        raise ValueError("Native task requires a declared evidence authority")
    task = json.loads(canonical_bytes(spec))
    if not isinstance(task.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,95}", task["id"]):
        raise ValueError("Native task id must be a safe label")
    _verify_checkout(task["source_repository"], task["source_revision"])
    task["seed_file"] = _file(task["seed_file"], task["seed_sha256"], "Seed")
    prompt = task["public_prompt"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode()) > 200_000:
        raise ValueError("Native task requires a bounded nonempty public prompt")
    if "PLACEHOLDER_REPLACED_BY_GENERATE_CONFIG" in prompt:
        raise ValueError("ARC task prompt was not prepared")
    if hashlib.sha256(prompt.encode()).hexdigest() != task["public_prompt_sha256"]:
        raise ValueError("Native public prompt digest changed")
    if "official_config" in task:
        task["official_config"] = _file(
            task["official_config"], task["official_config_sha256"], "Official config"
        )
    binding = task.get("mode_bindings", {}).get(authority, {})
    if not isinstance(binding, dict):
        raise ValueError("Native mode binding must be a mapping")
    for key in ("evaluator_file", "evaluator_sha256", "evaluator_tree_sha256"):
        if key in binding:
            task[key] = binding[key]
    task["evaluator_file"] = _file(task["evaluator_file"], task["evaluator_sha256"], "Evaluator")
    evaluator_tree = Path(task.get("evaluator_tree", Path(task["evaluator_file"]).parent))
    if "evaluator_tree" in binding:
        evaluator_tree = Path(binding["evaluator_tree"])
    if _tree_digest(evaluator_tree) != task["evaluator_tree_sha256"]:
        raise ValueError("Native evaluator assets changed")
    task["evaluator_tree"] = str(evaluator_tree.resolve())
    helpers, digests = task.get("helper_files", {}), task.get("helper_sha256", {})
    if not isinstance(helpers, dict) or set(helpers) != set(digests):
        raise ValueError("Every candidate helper requires its own digest")
    for name, path in helpers.items():
        if Path(name).name != name or not name.endswith(".py") or name == "evox_codec.py":
            raise ValueError("Candidate helpers must be explicit Python basenames")
        helpers[name] = _file(path, digests[name], "Candidate helper")
    env = binding.get("evaluator_env", task.get("evaluator_env", {}))
    if not isinstance(env, dict) or any(
        key
        not in {
            "DATA_ROOT",
            "ARC_TASK_FILE",
            "TASK_NUM",
            "ARC_EVAL_INCLUDE_TEST",
            "ARC_EVAL_USE_TEST_FOR_SCORE",
        }
        or not isinstance(value, str)
        for key, value in env.items()
    ):
        raise ValueError("Native evaluator environment is not allowlisted")
    task["evaluator_env"] = env
    # External prepared data are not covered by the source Git revision.
    data_files = binding.get("data_files", task.get("data_files", {}))
    if not isinstance(data_files, dict):
        raise ValueError("Native data assets require exact file digests")
    for path, digest in data_files.items():
        _file(path, digest, "Evaluator data")
    task["authority"] = authority
    return task


class EvoXNativeBenchmark(Benchmark):
    name = NAME

    def load_tasks(self, config):
        if set(config) != {"task", "authority"}:
            raise ValueError("Native benchmark requires exactly task and authority")
        task = validate_native_task(config["task"], config["authority"])
        seed = Path(task["seed_file"]).read_text()
        prompt = (
            task["public_prompt"]
            + "\n\nSeed program:\n```python\n"
            + seed
            + "\n```\n\nFixed candidate input contract:\n"
            + CANDIDATE_INPUT_CONTRACT
        )
        return [
            BenchmarkTask(
                task_id="evox_" + task["id"],
                problem=prompt,
                ground_truth="<protected original EvoX evaluator>",
                metadata={"native_task": task},
            )
        ]

    def default_scorer(self):
        return NAME


class CandidateProgramError(RuntimeError):
    """An attributable exception from the restricted candidate, not verifier machinery."""


class _CandidateModule(types.ModuleType):
    def __init__(self, session):
        super().__init__("hebe_candidate_proxy")
        self.session = session
        self.errors = []
        self.machinery_errors = []
        self.calls = 0
        self.Evolved = lambda: types.SimpleNamespace(
            reorder=lambda *a, **kw: self.call("Evolved.reorder", a, kw)
        )

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.call(name, args, kwargs)

    def call(self, function, args=(), kwargs=None, timeout_seconds=None):
        codec = Codec()
        try:
            request = {
                "function": function,
                "args": codec.encode(tuple(args)),
                "kwargs": codec.encode(kwargs or {}),
            }
        except Exception as exc:
            self.machinery_errors.append(exc)
            raise
        self.calls += 1
        try:
            result = self.session.call(request, timeout_seconds=timeout_seconds)
        except Exception as exc:
            self.machinery_errors.append(exc)
            raise
        if result.candidate_error:
            self.errors.append(str(result.candidate_error)[:2000])
            raise CandidateProgramError("Candidate execution failed: " + self.errors[-1])
        try:
            return codec.decode(result.value)
        except Exception as exc:
            self.machinery_errors.append(exc)
            raise


class _ProxyLoader(importlib.abc.Loader):
    def __init__(self, proxy):
        self.proxy = proxy

    def create_module(self, spec):
        return self.proxy

    def exec_module(self, module):
        error = getattr(self.proxy.session, "initialization_error", None)
        if error:
            self.proxy.errors.append(str(error)[:2000])
            raise CandidateProgramError("Candidate import failed: " + self.proxy.errors[-1])
        return None


class _ProxyFinder(importlib.abc.MetaPathFinder):
    def __init__(self, name, proxy):
        self.name, self.proxy = name, proxy

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.name:
            return importlib.util.spec_from_loader(fullname, _ProxyLoader(self.proxy))
        return None


@contextlib.contextmanager
def _trusted_verifier_context(task, proxy, candidate_path, work):
    """Redirect only the exact generated module; other imports remain original."""
    previous_path, previous_argv = list(sys.path), list(sys.argv)
    previous_finders = list(sys.meta_path)
    previous_bytecode = sys.dont_write_bytecode
    previous_cwd = Path.cwd()
    previous_spec = importlib.util.spec_from_file_location
    previous_modules = dict(sys.modules)
    env = task["evaluator_env"]
    previous_env = {key: os.environ.get(key) for key in env}

    def candidate_spec(name, location, *args, **kwargs):
        if Path(location).resolve() == candidate_path:
            return importlib.util.spec_from_loader(name, _ProxyLoader(proxy))
        return previous_spec(name, location, *args, **kwargs)

    evaluator_dir = Path(task["evaluator_file"]).parent
    try:
        sys.dont_write_bytecode = True
        os.environ.update(env)
        os.chdir(work)
        sys.path[:0] = [str(evaluator_dir), str(evaluator_dir.parent)]
        for name in ("evaluator", "utils", "simulator", "broadcast", "initial_program", "solver"):
            sys.modules.pop(name, None)
        sys.meta_path.insert(0, _ProxyFinder(candidate_path.stem, proxy))
        importlib.util.spec_from_file_location = candidate_spec
        yield
    finally:
        importlib.util.spec_from_file_location = previous_spec
        sys.path[:], sys.argv[:] = previous_path, previous_argv
        sys.meta_path[:] = previous_finders
        sys.dont_write_bytecode = previous_bytecode
        os.chdir(previous_cwd)
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        # Evaluator siblings have generic names (utils, simulator, evaluator).
        # Do not let one task's module leak into the next task's verification.
        roots = (evaluator_dir, evaluator_dir.parent)
        for name, module in list(sys.modules.items()):
            origin = getattr(module, "__file__", None)
            local = origin and any(Path(origin).resolve().is_relative_to(root) for root in roots)
            if name == candidate_path.stem or local:
                if name in previous_modules:
                    sys.modules[name] = previous_modules[name]
                else:
                    sys.modules.pop(name, None)
        for name in ("evaluator", "utils", "simulator", "broadcast", "initial_program", "solver"):
            if name in previous_modules:
                sys.modules[name] = previous_modules[name]


def _load_verifier(task):
    path = Path(task["evaluator_file"])
    if path.name == "post_discovery_eval.py":
        support = _file(
            task["arc_support_evaluator_file"],
            task["arc_support_evaluator_sha256"],
            "ARC support evaluator",
        )
        support_spec = importlib.util.spec_from_file_location("evaluator", support)
        support_module = importlib.util.module_from_spec(support_spec)
        sys.modules["evaluator"] = support_module
        support_spec.loader.exec_module(support_module)
    name = "hebe_original_verifier_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(name, None)


def _evaluate_original(task, session):
    """Preserve original verifier logic, changing candidate transport only."""
    proxy = _CandidateModule(session)
    with tempfile.TemporaryDirectory(prefix="hebe-verifier-") as directory:
        work = Path(directory).resolve()
        candidate_path = work / ("candidate_" + uuid.uuid4().hex + ".py")
        # The trusted ARC post-discovery loader checks existence before import.
        candidate_path.touch(mode=0o600)
        output = io.StringIO()
        with (
            _trusted_verifier_context(task, proxy, candidate_path, work),
            contextlib.redirect_stdout(output),
        ):
            module = _load_verifier(task)
            if (
                hasattr(module, "run_with_timeout")
                and next(iter(inspect.signature(module.run_with_timeout).parameters), None)
                == "program_path"
            ):
                function = (
                    "get_random_costs"
                    if "txn_scheduling" in str(task["evaluator_file"])
                    else "run_packing"
                )
                module.run_with_timeout = lambda path, timeout_seconds=20: proxy.call(
                    function, timeout_seconds=timeout_seconds
                )
            if Path(task["evaluator_file"]).name == "post_discovery_eval.py":
                module.load_program_module = lambda: proxy
                result = module.evaluate()
            elif hasattr(module, "evaluate"):
                result = module.evaluate(str(candidate_path))
            elif hasattr(module, "main") and hasattr(module, "run_program"):
                sys.argv[:] = [str(task["evaluator_file"]), str(candidate_path)]
                module.main()
                result = json.loads(output.getvalue().splitlines()[-1])
            else:
                raise ValueError("Original evaluator has no supported evaluation entrypoint")
    if proxy.machinery_errors:
        raise RuntimeError("Candidate RPC transport failed") from proxy.machinery_errors[-1]
    if proxy.calls == 0 and not proxy.errors:
        raise RuntimeError("Original evaluator did not execute a candidate function")
    if hasattr(result, "metrics") and hasattr(result, "artifacts"):
        metrics, artifacts = result.metrics, result.artifacts
    elif isinstance(result, dict) and "metrics" in result:
        metrics, artifacts = result["metrics"], result.get("artifacts", {})
    elif isinstance(result, dict):
        metrics, artifacts = result, {}
    else:
        raise TypeError("Original evaluator returned an unsupported result")
    if not isinstance(metrics, dict) or not isinstance(artifacts, dict):
        raise TypeError("Original evaluator result fields must be mappings")
    return metrics, artifacts, proxy


class EvoXNativeScorer(Scorer):
    name = NAME

    def setup(self, config):
        from alphahebe.integrations.diana.native_program import (
            NativeProgramConfig,
            NativePythonRunner,
        )

        if set(config) != {"native", "runtime_identity"}:
            raise ValueError("Native scorer requires native and runtime_identity")
        self.runner = NativePythonRunner(
            NativeProgramConfig(**config["native"]),
            control_root=Path.cwd() / "native-processes",
        )
        self.runtime_identity = config["runtime_identity"]
        if not isinstance(self.runtime_identity, dict) or not self.runtime_identity:
            raise ValueError("Native scorer requires a completed runtime preflight")

    def score(self, task, response):
        source = response.answer
        if not isinstance(source, str) or not source.strip():
            raise EvoXEvaluationError(
                response, "source", "Native source must contain nonempty text"
            )
        # Never parse or strip presentation. Even fenced/invalid Python reaches
        # the original verifier's candidate-import guard as these exact bytes;
        # that is an attributable candidate error, not an infrastructure fault.
        try:
            spec = task.metadata["native_task"]
            bound = validate_native_task(spec, spec["authority"])
            if canonical_bytes(self.runner.preflight()) != canonical_bytes(self.runtime_identity):
                raise RuntimeError("Native runtime differs from its declared preflight")
            helpers = {name: Path(path).read_text() for name, path in bound["helper_files"].items()}
            helpers["evox_codec.py"] = Path(_evox_native_codec.__file__).read_text()
            with self.runner.start(
                source, helper_sources=helpers, dispatch_module="evox_codec"
            ) as session:
                metrics, artifacts, proxy = _evaluate_original(bound, session)
            score = float(metrics["combined_score"])
            if not math.isfinite(score):
                raise ValueError("Original evaluator returned a non-finite combined_score")
            numeric = {
                key: float(value)
                for key, value in metrics.items()
                if type(value) in (float, int) and math.isfinite(float(value))
            }
            verdict = metrics.get("error") or artifacts.get("error")
            if verdict is not None and not isinstance(verdict, str):
                raise ValueError("Original evaluator error verdict is not text")
            correct, correct_definition = _correctness(
                bound, metrics, bool(verdict or proxy.errors)
            )
            metadata = {
                "backend": "original-evaluator-candidate-only-native-rpc-v1",
                "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                "evaluator_sha256": bound["evaluator_sha256"],
                "evaluator_tree_sha256": bound["evaluator_tree_sha256"],
                "source_revision": bound["source_revision"],
                "authority": bound["authority"],
                "metrics": numeric,
                "correct_definition": correct_definition,
                "candidate_calls": proxy.calls,
                "transport_only_overrides": "legacy-run_with_timeout-and-exact-module-import",
                "candidate_input_semantics": (
                    "call-by-value-immutable-verifier-inputs-returned-values-only-v1"
                ),
                "runtime_identity": self.runtime_identity,
            }
            if verdict or proxy.errors:
                metadata["candidate_error"] = _verdict_excerpt(
                    proxy.errors[-1] if proxy.errors else verdict
                )
            return ScoreResult(
                correct,
                score,
                task.ground_truth,
                "<submitted source>",
                "",
                metadata,
            )
        except EvoXEvaluationError:
            raise
        except Exception as exc:
            raise EvoXEvaluationError(
                response, "native_verifier", f"Native evaluation failed ({type(exc).__name__})"
            ) from exc


BenchmarkRegistry.register(NAME, EvoXNativeBenchmark)
ScorerRegistry.register(NAME, EvoXNativeScorer)

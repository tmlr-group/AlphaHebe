"""Bind immutable source candidates to native Podman harnesses owned by Diana."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.immutable import freeze_mapping
from alphahebe.integrations.bindings.source import SourceWorkspaceMaterializer
from alphahebe.integrations.bindings.source_search import PromptSourceMutation
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope


def _mock_provider_host(settings):
    """Address the mock from the process that actually opens the model connection."""
    if settings.get("runtime") == "process" or settings.get("network_isolation"):
        return "127.0.0.1"
    return "10.0.2.2"


class HarnessSourceDianaExecutor(DianaExecutor):
    """Load one allowlisted extension/plugin from CAS in a disposable container.

    The agent template and entrypoint belong to the evaluation binding. The
    candidate cannot replace images, dependency installation or launch commands.
    """

    def __init__(
        self,
        output_root: str | Path,
        envelope: EvaluationEnvelope,
        *,
        materializer: SourceWorkspaceMaterializer,
        agent: dict,
        entrypoint: str,
    ):
        from alphahebe.integrations.diana.runtime.native import (
            native_harness,
            validate_target_config,
        )

        native = native_harness()

        fixed = DianaAgentConfigCodec().load(agent)
        self.entrypoint = native.relative_file(entrypoint)
        self.bundle_scope = self.entrypoint.endswith(".json")
        if self.bundle_scope and fixed["name"] != "pi":
            raise ValueError("Full harness bundles require Pi")
        self.prompt_mutation = (
            PromptSourceMutation(materializer) if self.entrypoint.endswith(".txt") else None
        )
        if fixed["name"] not in (
            {"pi", "opencode"} if self.prompt_mutation else {"pi", "deepseek_harness"}
        ):
            raise ValueError(
                "Text prompts support Pi/OpenCode; executable source supports Pi/DeepSeek"
            )
        owned = {
            "candidate_root",
            "candidate_entry",
            "candidate_digest",
            "_execution_id",
            "candidate_system_prompt",
        }
        if owned.intersection(fixed["config"]):
            raise ValueError("Source binding owns candidate paths and execution identifiers")
        if self.prompt_mutation:
            from alphahebe.integrations.diana.harnesses import prompt_harness

            if self.prompt_mutation.slot.path != self.entrypoint:
                raise ValueError("Prompt entry must match the allowlisted text slot")
            prompt_harness.validate_prompt_target(fixed)
            envelope = replace(
                envelope, imports=tuple(dict.fromkeys((*envelope.imports, prompt_harness.__name__)))
            )
        else:
            if not self.bundle_scope and not self.entrypoint.endswith((".ts", ".js", ".mjs")):
                raise ValueError("Harness candidate entry must be a TypeScript/JavaScript module")
            for selector in materializer.policy.allowed_selectors:
                if (
                    selector.operation != "replace_file"
                    or (
                        not self.bundle_scope and not selector.path.endswith((".ts", ".js", ".mjs"))
                    )
                    or "node_modules" in Path(selector.path).parts
                ):
                    raise ValueError(
                        "Native candidates may only replace allowlisted JS/TS source files"
                    )
            validate_target_config(fixed)
        self.materializer = materializer
        self.agent = freeze_mapping(fixed)
        super().__init__(output_root, envelope)
        policy = materializer.policy
        self.identity.update(
            source_executor="packaged_prompt_v1" if self.prompt_mutation else "native_harness",
            source_revision=materializer.revision,
            source_policy={
                **{
                    key: value
                    for key, value in asdict(policy).items()
                    if key != "allowed_selectors"
                },
                "allowed_selectors": [
                    asdict(selector) for selector in sorted(policy.allowed_selectors, key=repr)
                ],
            },
            source_agent=self.agent,
            source_entrypoint=self.entrypoint,
        )
        if self.bundle_scope:
            self.identity["edit_scope"] = "full_harness"
        self.identity = json.loads(canonical_bytes(self.identity))
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    @contextmanager
    def _staged_candidate(self, tree):
        from alphahebe.integrations.diana.runtime.native import native_harness

        native = native_harness()

        material = json.loads(canonical_bytes(self.agent))
        if self.entrypoint not in tree.files:
            raise ValueError("Candidate entrypoint is missing from the source artifact")
        if self.prompt_mutation:
            from alphahebe.integrations.diana.harnesses.prompt_harness import package_prompt

            yield package_prompt(material, self.prompt_mutation.read_prompt(tree))
            return
        with tempfile.TemporaryDirectory(prefix="alphahebe-native-") as directory:
            # Container uid can traverse the read-only bind source.
            Path(directory).chmod(0o755)
            workspace = self.materializer.export(tree, Path(directory) / "candidate")
            workspace.chmod(0o755)
            for path in workspace.rglob("*"):
                executable = (
                    not path.is_dir()
                    and tree.modes[path.relative_to(workspace).as_posix()] == "100755"
                )
                path.chmod(0o755 if path.is_dir() or executable else 0o644)
            material["config"].update(
                candidate_root=str(workspace),
                candidate_entry=self.entrypoint,
                candidate_digest=native.tree_digest(workspace),
            )
            yield material

    def execute(self, payload, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        with self._staged_candidate(self.materializer.load(payload)) as material:
            return self._execute_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )

    def candidate_effect(self, parent, candidate):
        """Exercise the bound runtime with a synthetic task and local provider."""
        from alphahebe.integrations.diana._internal.harness_hooks import invalid_pi_extension_api

        if not self.prompt_mutation and not self.bundle_scope and self.agent["name"] == "pi":
            source = candidate.files[self.entrypoint].decode("utf-8")
            if reason := invalid_pi_extension_api(source):
                return reason

        from alphadiana.benchmarks.base import BenchmarkTask
        from alphadiana.harness.pi.agent import PiAgent

        from alphahebe.integrations.diana._internal.harness_preflight import (
            FIXTURE_ANSWER,
            harness_mock_provider,
            unchanged_request_reason,
        )

        def capture(tree):
            with (
                self._staged_candidate(tree) as material,
                harness_mock_provider(exercise_tools=self.prompt_mutation is None) as probe,
            ):
                port, requests = probe
                config = material["config"]
                if self.prompt_mutation:
                    from alphahebe.integrations.diana.harnesses.prompt_harness import (
                        PackagedPromptAgent,
                    )

                    target = config["target"]
                    settings = config["settings"]
                    agent = PackagedPromptAgent()
                else:
                    target = material["name"]
                    settings = config
                    agent = PiAgent()
                config["api_key"] = "hebe-fixture-only"
                settings["timeout"] = 30
                if target == "opencode":
                    settings.update(api_base=f"http://127.0.0.1:{port}/v1", capture_logprobs=False)
                else:
                    host = _mock_provider_host(settings)
                    settings.update(api_base=f"http://{host}:{port}/v1", max_turns=4)
                    for field in ("training", "tool_session"):
                        settings.pop(field, None)
                    if "bash_timeout" in settings:
                        settings["bash_timeout"] = min(settings["bash_timeout"], 5)
                    if "runtime_settings" in settings:
                        settings["runtime_settings"]["transient_retries"] = 0
                agent.setup(config)
                try:
                    result = agent.solve(
                        BenchmarkTask(
                            task_id="hebe-extension-preflight",
                            problem=_PROBE_TASK,
                            ground_truth=None,
                        )
                    )
                finally:
                    agent.teardown()
                completed = (
                    {"", "stop", "completed"} if target == "opencode" else {"stop", "completed"}
                )
                if result.finish_reason not in completed or (
                    result.answer.strip() != FIXTURE_ANSWER
                ):
                    raise RuntimeError(
                        "Harness candidate preflight did not finish the mock exchange"
                    )
                if self.prompt_mutation:
                    return _solver_system_messages(requests, target)
                return requests

        baseline, proposed = capture(parent), capture(candidate)
        if self.envelope.configuration.get("ale_feedback"):
            from alphahebe._internal.json_file import write_json

            candidate_hash = hashlib.sha256(self.materializer.dump(candidate).content).hexdigest()
            parent_hash = hashlib.sha256(self.materializer.dump(parent).content).hexdigest()
            write_json(
                self.root / f"effect-{parent_hash}-{candidate_hash}.json",
                {
                    "parent_source_sha256": parent_hash,
                    "candidate_source_sha256": candidate_hash,
                    "parent_requests_sha256": hashlib.sha256(canonical_bytes(baseline)).hexdigest(),
                    "candidate_requests_sha256": hashlib.sha256(
                        canonical_bytes(proposed)
                    ).hexdigest(),
                    "effective": baseline != proposed,
                },
            )
        if self.prompt_mutation:
            before_text = self.prompt_mutation.read_prompt(parent)
            after_text = self.prompt_mutation.read_prompt(candidate)
            entered = (
                any(after_text in text for text in proposed)
                if after_text
                else (
                    any(before_text in text for text in baseline)
                    and not any(before_text in text for text in proposed)
                )
            )
            if baseline == proposed or before_text == after_text or not entered:
                return "No effect observed in the solver system prompt; no ALE trial was run."
            return None
        return unchanged_request_reason(baseline, proposed)


_PROBE_TASK = "Hebe fixture task: exercise the shell if available, then finish."
_OPENCODE_TEMP_CWD = re.compile(r"(?m)^( +Working directory: )/[^\n]*/opencode-task-[\w-]+$")


def _solver_system_messages(requests, harness):
    # Use the solver's first request, not the OpenCode title-generation request
    # (which wraps the task with title instructions in a separate user message).
    for request in requests:
        user = [message["content"] for message in request["messages"] if message["role"] == "user"]
        if harness == "pi" or any(_is_solver_task(value) for value in user):
            system = [
                message["content"]
                for message in request["messages"]
                if message["role"] in {"system", "developer"}
            ]
            if system and all(isinstance(value, str) for value in system):
                if harness == "opencode":
                    return [
                        _OPENCODE_TEMP_CWD.sub(r"\1<owned-task-directory>", text) for text in system
                    ]
                return system
    raise RuntimeError("Mock did not capture the solver's system messages")


def _is_solver_task(content):
    if isinstance(content, str):
        # OpenCode's CLI can retain surrounding quotes in the user payload.
        return content.rstrip().removesuffix('"').endswith(_PROBE_TASK)
    if isinstance(content, list):
        return any(_is_solver_task(part.get("text")) for part in content if isinstance(part, dict))
    return False

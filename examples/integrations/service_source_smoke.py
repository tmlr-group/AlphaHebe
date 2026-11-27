"""Public real-model acceptance for a Python target's controlled service calls.

This does not optimize or benchmark model quality. It checks that changing an
allowlisted workflow changes actual model requests, without exporting credentials
or using the optimizer's Skills/tools in target model sessions.
"""

import argparse
from dataclasses import replace
from pathlib import Path

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.bindings.target_workspace import TargetWorkspace
from alphahebe.integrations.diana.harnesses.container_source import DockerSourceRunner
from alphahebe.integrations.diana.runtime.container_program import (
    ContainerProgramConfig,
    DockerPythonRunner,
)
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.integrations.pi.target import HARNESS_SCHEMA, TargetPiRunner

if __package__:
    from ._service_source_demo import namespace_program, service_source
else:
    from _service_source_demo import namespace_program, service_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    execution = parser.add_mutually_exclusive_group(required=True)
    execution.add_argument("--image")
    execution.add_argument("--namespace-runtime", type=Path)
    parser.add_argument("--sdk-path", type=Path, required=True)
    parser.add_argument("--codex-auth-file", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    config = PiOptimizerConfig(
        provider="openai-codex",
        model=args.model,
        node=args.node,
        sdk_path=args.sdk_path,
        codex_auth_file=args.codex_auth_file,
        thinking_level="low",
        timeout_seconds=120,
    )
    session = PiOptimizerSession(config)
    session.preflight()
    events = []

    def invoke(payload, *, timeout_s):
        if not isinstance(payload, dict) or set(payload) != {"problem", "system_prompt"}:
            raise ValueError("Model service requires only problem and system_prompt")
        result = TargetPiRunner(PiOptimizerSession(replace(config, timeout_seconds=timeout_s))).run(
            payload["problem"],
            {
                "schema": HARNESS_SCHEMA,
                "system_prompt": payload["system_prompt"],
                "stages": ["Follow the task and submit the answer."],
                "submit_description": "Submit the requested answer as text.",
            },
            on_event=events.append,
        )
        return {"answer": result.answer}

    backend = (
        namespace_program.NamespacePythonRunner(
            namespace_program.NamespaceProgramConfig(str(args.namespace_runtime))
        )
        if args.namespace_runtime is not None
        else DockerPythonRunner(ContainerProgramConfig(args.image))
    )
    runtime = DockerSourceRunner(backend)
    runner = service_source.ServiceSourceRunner(
        runtime,
        {
            "model": service_source.HostService(
                {"session": session.identity, "contract": "public-text-v1"}, invoke
            )
        },
        max_calls=2,
        on_event=events.append,
    )
    workspace = TargetWorkspace("b" * 40, ("workflow.py",), ("main.py",), "main.py")
    workflow = (
        "from hebe_services import call\n"
        "def run(x):\n"
        "    return call('model', {'problem': x, 'system_prompt': "
        "'Return exactly ALPHA, with no punctuation.'})['answer']\n"
    )
    baseline = workspace.snapshot(
        SourceTree(
            "b" * 40,
            {
                "main.py": b"from workflow import run\n",
                "workflow.py": workflow.encode(),
            },
        )
    )
    candidate = workspace.adapter().rebuild(
        baseline, {"workflow.py": workflow.replace("ALPHA", "BETA")}
    )
    before = workspace.execute(runner, baseline, public_input="Follow your system instructions.")
    after = workspace.execute(runner, candidate, public_input="Follow your system instructions.")
    if before.value.strip() != "ALPHA" or after.value.strip() != "BETA":
        raise RuntimeError("Real target did not follow the changed workflow prompt")
    if len(before.service_trace) != 1 or len(after.service_trace) != 1:
        raise RuntimeError("Unexpected real model call count")
    write_json(
        args.output,
        {
            "schema": "alphahebe.public-service-source-smoke.v1",
            "status": "passed",
            "runtime": runner.identity,
            "baseline": before.value,
            "candidate": after.value,
            "baseline_trace": list(before.service_trace),
            "candidate_trace": list(after.service_trace),
            "target_events": events,
        },
    )
    print("Public real-model workspace acceptance passed")


if __name__ == "__main__":
    main()

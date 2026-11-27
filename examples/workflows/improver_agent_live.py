"""Live improver agent: real GPT-5.6 (terra-xhigh) through Pi in Podman (issue #9, A).

The model and the agent loop are live; the execution side (observation
adapter, job store) is still the controlled fixture, and every result of that
side is a fixture result. B's integration replaces the fixtures; this script's
path (loopback provider, restricted Pi tools, contract enforcement) does not
change.

Requirements (all env-gated):
- ALPHAHEBE_PI_IMAGE: sha256 ID of the built Diana native-harness image
- ~/.codex/auth.json with a valid Codex login (GPT-5.6 access)
- rootless Podman; the shared lab HTTP proxy for codex egress

Run: python -m examples.workflows.improver_agent_live [--output runs/improver-live]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from alphahebe.optimization.lifecycle.admission import ImproverToolBackend, ToolServer
from alphahebe.optimization.lifecycle.contracts.improvement import ImprovementBudget
from alphahebe.workflows.improvement import ImproverCampaign, replay_campaign
from examples.workflows._improver_demo.codex_loopback import CodexLoopback
from examples.workflows._improver_demo.pi_podman import PiPodmanRuntime, container_loopback_url
from examples.workflows.fixtures import (
    FixtureJobStore,
    FixtureObservationSource,
    ScriptedJob,
    fixture_sft_catalog,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/improver-live"))
    parser.add_argument("--model", default="gpt-5.6-terra")
    parser.add_argument("--effort", default="xhigh")
    parser.add_argument(
        "--network",
        default=os.environ.get("ALPHAHEBE_PI_NETWORK") or None,
        help="explicit container network; omitted selects the connected Podman server's "
        "isolated loopback mode. 'host' remains an explicit isolation deviation",
    )
    args = parser.parse_args()

    image = os.environ.get("ALPHAHEBE_PI_IMAGE", "")
    if not image:
        raise SystemExit(
            "set ALPHAHEBE_PI_IMAGE to the built native-harness image sha256 "
            "(see docs/guides/native-harness.md)"
        )

    from alphacore.execution.container_runtime.podman_cli import PodmanCLI

    network = args.network if args.network is not None else PodmanCLI().host_loopback_network()

    journal = args.output / "journal"
    backend = ImproverToolBackend(
        run_id="run-live-demo",
        observation_source=FixtureObservationSource(_observation()),
        catalog=fixture_sft_catalog(),
        jobs=FixtureJobStore(ScriptedJob(outcome="no_improvement")),
        journal_dir=journal,
        budget=ImprovementBudget(
            improver_calls=3, wall_seconds=7200.0, target_measurements=3, training_steps=16
        ),
    )
    tools = ToolServer(backend=backend)
    tools.start()
    loopback = CodexLoopback(effort_pin=args.effort)
    loopback.start()
    print(f"[live] tool server: {tools.url()} | loopback: {loopback.url()}")
    print("[live] model:", args.model, "| effort:", args.effort)
    try:
        runtime = PiPodmanRuntime(
            image=image,
            api_base=container_loopback_url(loopback.url(), network=network),
            tool_base_url=container_loopback_url(tools.url(), network=network),
            session_token=tools.session_token,
            model=args.model,
            reasoning=args.effort,
            network=network,
            api_key=loopback.api_token,
        )
        if network == "host":
            print("[live] isolation deviation: container shares the host network namespace")
            backend.journal(
                "isolation_deviation",
                {"network": "host", "reason": "explicit caller-selected host networking"},
            )
        backend.journal(
            "runtime_network",
            {"network": network, "selection": "explicit" if args.network else "server_default"},
        )
        campaign = ImproverCampaign(backend=backend, runtime=runtime, max_turns=3)
        state = campaign.run()
        print(f"[live] terminal: {state.terminal} | turns: {state.turns}")
        print(f"[live] incumbent: {backend.incumbent_version}")
        for decision in state.decisions:
            print(f"  decision [{decision['action']}]: {decision['rationale'][:120]}")
        if state.errors:
            print("[live] turn errors:", *state.errors, sep="\n  ")
        recovered = replay_campaign(journal, "run-live-demo")
        print(f"[live] journal replay recovered {len(recovered['decisions'])} decisions")
    finally:
        tools.stop()
        loopback.stop()


def _observation():
    from alphahebe.optimization.lifecycle.contracts.improvement import (
        ExecutionReference,
        Observation,
    )

    return Observation(
        run_id="run-live-demo",
        target_version_id="version-baseline",
        target_kind="model",
        valid=True,
        permitted_measurements=("dev_exact_match",),
        measured={"dev_exact_match": 0.5},
        executions=(ExecutionReference("execution-live-1", "measurement", "complete"),),
    )


if __name__ == "__main__":
    main()

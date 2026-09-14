"""Pi as the improver runtime: one disposable Podman session per turn.

This is the controlled improver entry point for Pi, distinct from the Diana
target-agent execution path: it reuses the pinned Diana container image and
its bridge protocol unchanged, but drives them from AlphaHebe with the
improver extension tree (restricted tool permissions, session-bound tool
server) and the loopback GPT-5.6 provider. No Diana files are modified.
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path

from alphahebe.improver.session import ToolClient, TurnResult

_TEMPLATE = Path(__file__).with_name("extension_template.ts")
SYSTEM_PROMPT = (
    "You are the AlphaHebe improver agent. Diagnose the target run from the "
    "evidence the registered tools expose, decide whether to improve the "
    "model or the harness, and act only through those tools. Finish with "
    "exactly one JSON decision line."
)


class PiRuntimeError(RuntimeError):
    """Pi session failures enter the campaign error path, never a zero score."""


class PiPodmanRuntime:
    """Runs one improver turn inside the pinned Pi container image.

    ``image`` must be the immutable sha256 ID of the Diana native-harness
    image (``ALPHADIANA_NATIVE_IMAGE``). ``api_base`` and ``tool_base_url``
    must already be container-reachable host-loopback URLs (10.0.2.2 with
    slirp4netns ``allow_host_loopback``).
    """

    def __init__(
        self,
        image: str,
        api_base: str,
        tool_base_url: str,
        session_token: str,
        model: str = "gpt-5.6-terra",
        reasoning: str = "xhigh",
        timeout: float = 900.0,
        max_tokens: int = 4096,
        system_prompt: str = SYSTEM_PROMPT,
        network: str = "slirp4netns:allow_host_loopback=true",
    ) -> None:
        # "host" is the fallback for hosts whose firewall rejects slirp4netns
        # host-loopback traffic; the extension still blocks every non-improver
        # tool, but the container then shares the host network namespace —
        # record it as an isolation deviation when used.
        from alphadiana.harness._internal.podman_agent import validate_config

        self._request_config = {
            "image": image,
            "model": model,
            "api_base": api_base,
            "system_prompt": system_prompt,
            "timeout": timeout,
            "max_tokens": max_tokens,
            "reasoning": reasoning,
        }
        self._tool_base_url = tool_base_url
        self._session_token = session_token
        self._network = network
        validate_config(self._request_config)

    def run_turn(
        self, instructions: str, tools: ToolClient, context: Mapping[str, object]
    ) -> TurnResult:
        from alphadiana.engine.container_runtime.podman_cli import PodmanCLI
        from alphadiana.harness._internal.podman_agent import (
            remove_container,
            tree_digest,
            validate_config,
        )

        runtime = PodmanCLI()
        if not runtime.rootless():
            raise PiRuntimeError("the improver Pi session requires rootless Podman")
        with tempfile.TemporaryDirectory(prefix="hebe-improver-pi-") as directory:
            root = Path(directory)
            root.chmod(0o755)
            candidate = root / "candidate"
            candidate.mkdir()
            extension = self._extension_source()
            (candidate / "extension.ts").write_text(extension, encoding="utf-8")
            # The container uid must traverse and read the mounted extension
            # tree; tempfile defaults to 0700 which reads as nonexistent.
            candidate.chmod(0o755)
            (candidate / "extension.ts").chmod(0o644)
            config = {
                **self._request_config,
                "candidate_root": str(candidate),
                "candidate_entry": "extension.ts",
                "candidate_digest": tree_digest(candidate),
            }
            validate_config(config)
            request = json.dumps(
                {
                    "harness": "pi",
                    "problem": instructions,
                    "config": {
                        key: value
                        for key, value in config.items()
                        if key not in {"candidate_root", "image"}
                    },
                }
            )
            name = f"hebe-improver-{uuid.uuid4().hex}"
            execution_id = uuid.uuid4().hex
            try:
                runtime.create(
                    config["image"],
                    name=name,
                    remove=False,
                    command=["/opt/runtime/bin/python", "/opt/bridge.py"],
                    user="1000:1000",
                    workdir="/work",
                    network=self._network,
                    volumes=[f"{candidate.resolve()}:/candidate:ro"],
                    env={"HOME": "/tmp/home", "PYTHONDONTWRITEBYTECODE": "1"},
                    extra_args=[
                        "--pull=never",
                        "--http-proxy=false",
                        "--interactive",
                        "--read-only",
                        "--stop-timeout=0",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges",
                        "--tmpfs=/work:rw,mode=1777",
                        "--tmpfs=/tmp:rw,mode=1777",
                        "--label",
                        f"alphadiana.execution={execution_id}",
                    ],
                    timeout=30,
                )
                result = runtime.start_attached(
                    name, input_text=request, timeout=config["timeout"] + 60
                )
            except Exception as exc:  # PodmanError shapes differ across pins
                raise PiRuntimeError(f"improver Pi session failed: {exc}") from exc
            finally:
                remove_container(runtime, name)
            return self._parse(result.stdout)

    def _extension_source(self) -> str:
        source = _TEMPLATE.read_text(encoding="utf-8")
        replaced = source.replace("__TOOL_BASE_URL__", self._tool_base_url).replace(
            "__SESSION_TOKEN__", self._session_token
        )
        if re.search(r"__[A-Z_]+__", replaced):
            raise PiRuntimeError("extension template substitution is incomplete")
        return replaced

    def _parse(self, stdout: str) -> TurnResult:
        try:
            response = json.loads(stdout)
        except ValueError as exc:
            raise PiRuntimeError("Pi session returned no JSON protocol response") from exc
        answer = response.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise PiRuntimeError("Pi session returned no final assistant answer")
        calls = []
        for step in response.get("trajectory") or []:
            for call in step.get("tool_calls") or []:
                calls.append({"tool": call.get("tool"), "arguments": call.get("input")})
        return TurnResult(final_text=answer, tool_calls=tuple(calls))


def container_loopback_url(host_url: str) -> str:
    """Rewrite a host loopback URL to the slirp4netns host gateway address."""

    return re.sub(r"^http://127\.0\.0\.1:", "http://10.0.2.2:", host_url)

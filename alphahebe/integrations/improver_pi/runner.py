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
from urllib.parse import urlsplit, urlunsplit

from alphahebe.search.decision import ToolClient, TurnResult

_TEMPLATE = Path(__file__).with_name("extension_template.ts")
# The per-turn instructions in alphahebe.workflows.improvement are the single
# authority for the improver role and its decision schema; the Pi system
# prompt only anchors the role across the session boundary.
SYSTEM_PROMPT = (
    "You are the AlphaHebe improver agent. Follow the per-turn instructions "
    "exactly; they define the registered tools and the required JSON "
    "decision line."
)


class PiRuntimeError(RuntimeError):
    """Pi session failures enter the campaign error path, never a zero score."""


class PiPodmanRuntime:
    """Runs one improver turn inside the pinned Pi container image.

    ``image`` must be the immutable sha256 ID of the Diana native-harness
    image (``ALPHADIANA_NATIVE_IMAGE``). ``api_base`` and ``tool_base_url``
    must already be container-reachable URLs for the selected network. An
    omitted network uses Diana's public server-version-aware isolated loopback
    selection at execution. Explicit networks and endpoints are never changed.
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
        network: str | None = None,
        api_key: str = "keyless",
    ) -> None:
        # "host" is only an explicit caller choice, never an automatic fallback.
        # It shares the host namespace and must be recorded as an isolation
        # deviation by the application selecting it.
        from alphahebe.integrations.diana.native import native_harness

        self._request_config = {
            "image": image,
            "model": model,
            "api_base": api_base,
            "api_key": api_key,
            "system_prompt": system_prompt,
            "timeout": timeout,
            "max_tokens": max_tokens,
            "reasoning": reasoning,
        }
        self._tool_base_url = tool_base_url
        self._session_token = session_token
        self._network = network
        native_harness().validate_config(self._request_config)

    def run_turn(
        self, instructions: str, tools: ToolClient, context: Mapping[str, object]
    ) -> TurnResult:
        from alphacore.execution.container_runtime.podman_cli import PodmanCLI

        from alphahebe.integrations.diana.native import native_harness

        native = native_harness()
        runtime = PodmanCLI()
        if not runtime.rootless():
            raise PiRuntimeError("the improver Pi session requires rootless Podman")
        network = runtime.host_loopback_network() if self._network is None else self._network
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
                "candidate_digest": native.tree_digest(candidate),
            }
            native_harness().validate_config(config)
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
                    network=network,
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
                native.remove_container(runtime, name)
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
        return TurnResult(final_text=answer)


def container_loopback_url(
    host_url: str, *, network: str = "slirp4netns:allow_host_loopback=true"
) -> str:
    """Map an explicit HTTP loopback endpoint for one declared network.

    The historical no-keyword call retains its slirp gateway. Pasta uses
    Podman's host alias. Explicit host/custom networks and non-loopback URLs
    remain caller-owned and unchanged; this function selects no network.
    """
    gateway = {
        "slirp4netns:allow_host_loopback=true": "10.0.2.2",
        "pasta": "host.containers.internal",
    }.get(network)
    if gateway is None:
        return host_url
    url = urlsplit(host_url)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.password is not None
    ):
        return host_url
    authority = gateway + (f":{url.port}" if url.port is not None else "")
    return urlunsplit(url._replace(netloc=authority))

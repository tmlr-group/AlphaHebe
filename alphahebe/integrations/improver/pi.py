"""Pi SDK transport for one canonical local improver decision session."""

from pathlib import Path

from alphahebe.integrations.improver.local import LocalImproverRuntime
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession


class PiSdkRuntime(LocalImproverRuntime):
    """Keep the Pi constructor and journal identity over the shared tool adapter."""

    def __init__(
        self,
        config: PiOptimizerConfig,
        journal_path: Path,
        *,
        max_tool_calls: int = 32,
        status_wait_seconds: float = 0,
        poll_interval: float = 0.25,
        _session=None,
    ):
        if not isinstance(config, PiOptimizerConfig) or config.timeout_seconds is None:
            raise ValueError("A finite Pi session timeout is required")
        super().__init__(
            _session if _session is not None else PiOptimizerSession(config),
            journal_path,
            timeout_seconds=config.timeout_seconds,
            journal_schema="alphahebe.pi-improver-session.v1",
            max_tool_calls=max_tool_calls,
            status_wait_seconds=status_wait_seconds,
            poll_interval=poll_interval,
        )

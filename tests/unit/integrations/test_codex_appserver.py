"""Native app-server startup failure reporting without external inference."""

import sys
import time

import pytest

from alphahebe.integrations.providers import codex_appserver


@pytest.mark.parametrize("buffer_size", [0, -1])
def test_exited_child_during_initial_send_preserves_failure(tmp_path, monkeypatch, buffer_size):
    original = codex_appserver.subprocess.Popen

    def exited_child(command, **kwargs):
        process = original(command, **kwargs, bufsize=buffer_size)
        process.wait(timeout=5)
        return process

    monkeypatch.setattr(codex_appserver.subprocess, "Popen", exited_child)
    events_path = tmp_path / "events.jsonl"
    errors_path = tmp_path / "stderr.log"
    with events_path.open("wb") as events, errors_path.open("wb") as errors:
        with pytest.raises(RuntimeError, match="app-server exited") as caught:
            codex_appserver.run_turn(
                [
                    sys.executable,
                    "-c",
                    "import sys; sys.stderr.write('fixture startup failure\\n'); sys.exit(23)",
                ],
                environment={},
                output=tmp_path,
                prompt="fixture",
                model="fixture",
                effort="medium",
                deadline=time.monotonic() + 10,
                events=events,
                errors=errors,
            )
    assert isinstance(caught.value.__cause__, BrokenPipeError)
    assert "fixture startup failure" in errors_path.read_text()
    assert events_path.read_bytes() == b""

"""Cross-process proposal admission and real bridge queuing, without model calls."""

import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from alphahebe.integrations.providers.codex_slots import ProposalSlots


def test_four_slots_are_shared_across_processes_and_released_after_owner_exit(tmp_path):
    release = tmp_path / "release"
    code = """import sys,threading,time
from pathlib import Path
from alphahebe.integrations.providers.codex_slots import ProposalSlots
root=Path(sys.argv[1])
lease=ProposalSlots(root,4).acquire(timeout=5,stopped=threading.Event())
(root/('ready-'+sys.argv[2])).touch()
deadline=time.monotonic()+30
while not (root/'release').exists() and time.monotonic()<deadline:time.sleep(.05)
lease.close()
"""
    children = [
        subprocess.Popen([sys.executable, "-I", "-c", code, str(tmp_path), str(i)])
        for i in range(4)
    ]
    try:
        deadline = time.monotonic() + 10
        while len(list(tmp_path.glob("ready-*"))) < 4 and time.monotonic() < deadline:
            assert all(child.poll() is None for child in children)
            time.sleep(0.05)
        assert len(list(tmp_path.glob("ready-*"))) == 4
        slots = ProposalSlots(tmp_path, 4)
        with pytest.raises(RuntimeError, match="timed out"):
            slots.acquire(timeout=0.1, stopped=threading.Event())
        children[0].terminate()
        children[0].wait(5)
        lease = slots.acquire(timeout=2, stopped=threading.Event())
        lease.close()
        with pytest.raises(ValueError, match="different concurrency"):
            ProposalSlots(tmp_path, 5)
    finally:
        release.touch()
        for child in children:
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def test_bridge_waits_before_opening_allowance_and_preserves_receipt_replay(tmp_path, monkeypatch):
    from alphahebe.integrations.providers.codex_remote import CodexBridge, RemoteCodexProposer
    from tests.integration.test_codex_login_bridge import FixtureProposer, request

    monkeypatch.setenv("SLOT_TEST_TOKEN", "t" * 40)
    bridges, clients, threads = [], [], []
    try:
        for index in range(2):
            bridge = CodexBridge(
                FixtureProposer(),
                workspace=tmp_path / str(index),
                token="t" * 40,
                slots=ProposalSlots(tmp_path / "slots", 1),
            )
            bridges.append(bridge)
            thread = threading.Thread(target=bridge.server.serve_forever, daemon=True)
            thread.start()
            threads.append(thread)
            clients.append(
                RemoteCodexProposer(
                    workspace=tmp_path / f"client-{index}",
                    model="fixture",
                    bridge_url=bridge.url,
                    bridge_token_env="SLOT_TEST_TOKEN",
                    server_identity=bridge.identity_digest,
                    max_model_calls=2,
                    output_tokens=6,
                    timeout_seconds=3,
                )
            )
        with ThreadPoolExecutor() as executor:
            with clients[0].proposal_scope():
                pending = executor.submit(clients[1].propose, request())
                time.sleep(0.2)
                assert not pending.done() and bridges[1].proposer.active is None
                assert clients[0].propose(request()).files == {"candidate.txt": "public-only"}
            first = pending.result(timeout=5)
        assert clients[1].propose(request()) == first
        assert bridges[1].proposer.calls == 1
    finally:
        for bridge, thread in zip(bridges, threads, strict=False):
            bridge.server.shutdown()
            bridge.close()
            thread.join()

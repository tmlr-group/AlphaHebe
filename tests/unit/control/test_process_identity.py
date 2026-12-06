"""Process ownership checks must reject PID reuse and terminated owners."""

import os

from alphahebe._internal.process_identity import process_alive, process_identity


def test_current_process_identity():
    saved = process_identity()
    assert saved["pid"] == os.getpid()
    assert process_alive(saved)


def test_reused_pid_and_zombie_are_not_live_owners(tmp_path):
    owner = tmp_path / "123"
    owner.mkdir()
    stat = owner / "stat"
    stat.write_text("123 (a name) S " + "0 " * 18 + "42 0 0\n")
    saved = {"pid": 123, "start_ticks": 42}
    assert process_identity(123, proc=tmp_path) == saved
    assert process_alive(saved, proc=tmp_path)
    assert not process_alive(saved | {"start_ticks": 41}, proc=tmp_path)
    stat.write_text(stat.read_text().replace(") S ", ") Z "))
    assert not process_alive(saved, proc=tmp_path)


def test_missing_process_is_not_live_owner(tmp_path):
    assert not process_alive({"pid": 123, "start_ticks": 42}, proc=tmp_path)

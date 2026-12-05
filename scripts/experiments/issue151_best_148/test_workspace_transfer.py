"""Exercise artifact origin, namespace scoping and fail-closed transfers."""

import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location(
    "workspace_transfer", Path(__file__).with_name("workspace_transfer.py")
)
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


def archive(name, content=b"", *, kind=tarfile.REGTYPE, size=None):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        member = tarfile.TarInfo(name)
        member.type = kind
        member.size = len(content) if size is None else size
        if kind == tarfile.SYMTYPE:
            member.linkname = "/etc/passwd"
        tar.addfile(member, io.BytesIO(content) if kind == tarfile.REGTYPE else None)
    return buffer.getvalue()


class TransferTests(unittest.TestCase):
    def test_exact_source_bytes_are_preserved_beyond_model_observation_limit(self):
        source = ("// " + "x" * 1000 + "\n").encode() * 90
        self.assertEqual(transfer.selected_file(archive("solution.cpp", source)), source)

    def test_unsafe_members_cannot_become_a_submission(self):
        for name, kind in [
            ("../../solution.cpp", tarfile.REGTYPE),
            ("solution.cpp", tarfile.SYMTYPE),
            ("solution.cpp", tarfile.DIRTYPE),
        ]:
            with self.subTest(name=name, kind=kind), self.assertRaises(ValueError):
                transfer.selected_file(archive(name, b"", kind=kind))
        with self.assertRaises(ValueError):
            transfer.selected_file(archive("solution.cpp", b"x" * (transfer.MAX_SOURCE + 1)))
        self.assertFalse(transfer.workspace_directory(archive("workspace", kind=tarfile.SYMTYPE)))
        self.assertTrue(transfer.workspace_directory(archive("workspace/", kind=tarfile.DIRTYPE)))

    def test_podman_self_target_is_not_a_symlink_but_escaping_targets_are_rejected(self):
        observed = {"name": "workspace", "mode": 2147484141, "linkTarget": "/workspace"}
        self.assertTrue(transfer.workspace_directory(transfer.path_header(observed, "/workspace")))
        self.assertFalse(
            transfer.workspace_directory(
                transfer.path_header(observed | {"linkTarget": "/tmp"}, "/workspace")
            )
        )
        self.assertFalse(
            transfer.workspace_directory(
                transfer.path_header(observed | {"mode": (1 << 27) | 0o777}, "/workspace")
            )
        )

    def test_exec_options_do_not_confuse_arguments_with_container_identity(self):
        self.assertEqual(
            transfer.exec_container(
                [
                    "exec",
                    "--env",
                    "X=Y",
                    "--workdir",
                    "/workspace",
                    "--interactive",
                    "container",
                    "python",
                    "tool.py",
                ]
            ),
            "container",
        )
        self.assertIsNone(transfer.exec_container(["exec", "--unknown", "container"]))
        self.assertIsNone(transfer.exec_container(["run", "container"]))

    def test_stream_readers_never_wait_behind_their_own_running_command(self):
        self.assertFalse(
            transfer.workspace_exec(["exec", "box", "bash", "-c", "tail", "alphaapollo-read"])
        )
        self.assertFalse(
            transfer.workspace_exec(["exec", "box", "bash", "-c", "wc", "alphaapollo-output-sizes"])
        )
        self.assertFalse(transfer.workspace_exec(["exec", "box", "rm", "-f", "/tmp/spool"]))
        self.assertTrue(
            transfer.workspace_exec(
                ["exec", "box", "bash", "-c", "wrapper", "alphaapollo-bash", "actual tool"]
            )
        )

    def test_export_retains_original_command_status_without_extracting_answer_text(self):
        with tempfile.TemporaryDirectory(prefix="hebe148-ale-work-") as directory:
            workspace = Path(directory)
            original = Mock()
            original.wait.return_value = 7
            original.poll.return_value = 7
            info = {"Id": "a" * 64, "Created": "2020-01-01T00:00:00Z"}
            selected = b"int main(){return 0;}\n"
            with (
                patch.object(transfer, "container_info", return_value=info),
                patch.object(
                    transfer,
                    "archive",
                    side_effect=[
                        archive("workspace", kind=tarfile.DIRTYPE),
                        archive("solution.cpp", selected),
                    ],
                ),
                patch.object(transfer.subprocess, "Popen", return_value=original) as spawn,
            ):
                code = transfer.execute(
                    ["real-podman"],
                    ["exec", "container", "tool"],
                    workspace,
                    {"workspace": workspace, "cell_id": "owned"},
                    {"image_id": "pinned", "enabled_at": 1e10},
                )
            self.assertEqual(code, 7)
            self.assertEqual((workspace / "solution.cpp").read_bytes(), selected)
            self.assertEqual(
                json.loads((workspace / ".apollo-solution-export.json").read_text())["sha256"],
                transfer.digest(selected),
            )
            spawn.assert_called_once_with(
                ["real-podman", "exec", "container", "tool"], close_fds=False
            )

    def test_transfer_failure_never_leaves_a_stale_prior_program_to_be_scored(self):
        with tempfile.TemporaryDirectory(prefix="hebe148-ale-work-") as directory:
            workspace = Path(directory)
            (workspace / "solution.cpp").write_text("old prior")
            original = Mock()
            original.wait.return_value = 0
            original.poll.return_value = 0
            with (
                patch.object(
                    transfer,
                    "container_info",
                    return_value={"Id": "a" * 64, "Created": "2020-01-01T00:00:00Z"},
                ),
                patch.object(transfer, "archive", side_effect=TimeoutError()),
                patch.object(transfer.subprocess, "Popen", return_value=original),
            ):
                self.assertEqual(
                    transfer.execute(
                        ["podman"],
                        ["exec", "id", "tool"],
                        workspace,
                        {"workspace": workspace, "cell_id": "owned"},
                        {"image_id": "pinned", "enabled_at": 1e10},
                    ),
                    0,
                )
            self.assertFalse((workspace / "solution.cpp").exists())
            self.assertEqual((workspace / ".apollo-input.cpp").read_text(), "old prior")
            self.assertEqual(
                json.loads((workspace / ".apollo-solution-export.json").read_text())["status"],
                "error",
            )

    def test_only_the_owned_apollo_ale_mcp_process_tree_is_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / "proc"
            workspace = root / "hebe148-ale-work-fixture"
            workspace.mkdir(mode=0o700)
            (root / "cells").mkdir()
            identity = "apollo_pi-ale-ahc026-gepa-seed0"
            cell = root / "cells" / (identity + ".json")
            cell.write_text(
                json.dumps(
                    {
                        "id": identity,
                        "row": {"suite": "ale", "harness": "apollo_pi"},
                        "output": str(root / "runs" / identity),
                    }
                )
            )
            for pid, parent, argv in [
                (20, 10, ["python", "-I", "-m", transfer.MCP_MODULE]),
                (
                    10,
                    1,
                    [str(root / "env/bin/python"), str(root / "runner.py"), "--cell", str(cell)],
                ),
            ]:
                folder = proc / str(pid)
                folder.mkdir(parents=True)
                (folder / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")
                (folder / "status").write_text(f"PPid:\t{parent}\n")
                (folder / "cwd").symlink_to(workspace)
            self.assertEqual(
                transfer.context(root, {"enabled": True}, proc=proc, pid=20)["cell_id"], identity
            )
            self.assertIsNone(transfer.context(root, {"enabled": False}, proc=proc, pid=20))
            changed = json.loads(cell.read_text())
            changed["row"]["suite"] = "math"
            cell.write_text(json.dumps(changed))
            self.assertIsNone(transfer.context(root, {"enabled": True}, proc=proc, pid=20))


if __name__ == "__main__":
    unittest.main()

"""Serve a logged-in Mac/Linux Codex proposer; never launches solver experiments."""

import argparse
import json
import os
import secrets
import stat
from pathlib import Path

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.providers.codex_local import LocalCodexProposer
from alphahebe.integrations.providers.codex_remote import CodexBridge
from alphahebe.integrations.providers.codex_slots import ProposalSlots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--descriptor-file", required=True, type=Path)
    parser.add_argument("--auth-file", type=Path, default=Path.home() / ".codex/auth.json")
    parser.add_argument(
        "--codex-executable",
        type=Path,
        help="Native CLI binary; select ELF instead of a Linux proxy wrapper",
    )
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--model", default="gpt-6.1-terra")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--output-tokens", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--slots-directory", type=Path)
    parser.add_argument("--max-active-proposals", type=int, default=4)
    parser.add_argument("--queue-timeout", type=float, default=3600)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check login/configuration without model calls; then exit",
    )
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    args.workspace.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not args.token_file.exists():
        args.token_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(args.token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as file:
            file.write(secrets.token_urlsafe(32))
    info = args.token_file.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        parser.error("Bridge token must be an owner-only regular file")
    proposer = LocalCodexProposer(
        workspace=args.workspace / "sessions",
        model=args.model,
        auth_file=args.auth_file,
        reasoning_effort=args.reasoning_effort,
        max_model_calls=args.calls,
        output_tokens=args.output_tokens,
        timeout_seconds=args.timeout,
        codex_executable=args.codex_executable,
    )
    bridge = CodexBridge(
        proposer,
        workspace=args.workspace / "requests",
        token=args.token_file.read_text().strip(),
        port=args.port,
        slots=(
            ProposalSlots(args.slots_directory, args.max_active_proposals)
            if args.slots_directory
            else None
        ),
        queue_timeout_seconds=args.queue_timeout,
    )
    descriptor = {
        key: proposer.identity[key]
        for key in [
            "model",
            "reasoning_effort",
            "max_model_calls",
            "output_tokens",
            "output_budget_policy",
            "timeout_seconds",
        ]
    }
    descriptor.update(
        kind="codex_remote",
        bridge_url=bridge.url,
        bridge_token_env="CODEX_BRIDGE_TOKEN",
        server_identity=bridge.identity_digest,
        queue_timeout_seconds=args.queue_timeout,
    )
    write_json(args.descriptor_file, descriptor)
    print(
        json.dumps(
            {
                "descriptor": str(args.descriptor_file),
                "identity": bridge.identity_digest,
                "url": bridge.url,
                "check_only": args.check,
            }
        ),
        flush=True,
    )
    try:
        if not args.check:
            bridge.server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()


if __name__ == "__main__":
    main()

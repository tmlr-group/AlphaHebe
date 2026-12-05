"""Import exact approved images into a private file-lock Podman store.

The source image store is read-only. Global container metadata, configuration,
locks, running containers and services are never modified by this preparation.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


def wrapper_source():
    return """#!/usr/bin/python3
import os
import sys
from pathlib import Path
p = Path(__file__).resolve().parent.parent
role = "api" if os.environ.get("HEBE148_PODMAN_ROLE") == "api" else "cli"
os.environ["CONTAINERS_CONF"] = str(p / (role + ".conf"))
os.environ.pop("CONTAINERS_STORAGE_CONF", None)
command = [
    "/usr/bin/podman", "--root", str(p / "graph-owned"),
    "--runroot", "/run/user/1003/h148f", "--tmpdir", "/run/user/1003/h148ft",
    "--storage-driver", "overlay", "--storage-opt",
    "overlay.mount_program=/usr/bin/fuse-overlayfs",
]
selected = None
policy = {}
bookkeeping = (len(sys.argv) > 1 and sys.argv[1] == "exec"
               and "alphaapollo-bash" not in sys.argv[2:])
if role == "cli" and len(sys.argv) > 1 and sys.argv[1] in ("exec", "run") and not bookkeeping:
    import json
    import runpy
    configuration = p / "workspace-transfer.json"
    if configuration.is_file():
        transfer = runpy.run_path(str(p / "bin/workspace_transfer.py"))
        policy = json.loads(configuration.read_text())
        selected = transfer["context"](p.parent, policy)
        if (sys.argv[1] == "exec" and selected is not None
            and transfer["workspace_exec"](sys.argv[1:])):
            sys.exit(transfer["execute"](command, sys.argv[1:], p, selected, policy))
if (role == "cli" and len(sys.argv) > 1 and sys.argv[1] == "run"
    and os.environ.get("HEBE148_JUDGE_ADMITTED") != "1"):
    import runpy
    admission = runpy.run_path(str(p / "bin/container_admission.py"))
    diagnostic = selected is not None and selected["cell_id"] == "qualified-export-preflight"
    sys.exit(admission["launch"](command, sys.argv[1:], p, diagnostic=diagnostic))
os.execv("/usr/bin/podman", [*command, *sys.argv[1:]])
"""


def install_apollo_launcher(root):
    """Bind future MCP launches in this owned venv to the qualified private CLI."""
    executable = root / "apollo-env/bin/python"
    retained = executable.with_name("python.before-workspace-export")
    if not retained.exists():
        if executable.is_symlink():
            retained.symlink_to(executable.resolve(strict=True))
        else:
            os.link(executable, retained)
    original = shlex.quote(str(retained))
    path = shlex.quote(
        str(root / "runtime-epoch3/bin") + ":/home/xiaofeng/.local/bin:/usr/bin:/bin"
    )
    source = (
        "#!/bin/sh\n# HEBE148 owned MCP environment binding; provider packages are unchanged.\n"
        'if [ "$1" = "-I" ] && [ "$2" = "-m" ] && '
        '[ "$3" = "alphaapollo.reasoning.agents.external.bridge.mcp_server" ]; then\n'
        f'    PATH={path}\n    export PATH\nfi\nexec {original} "$@"\n'
    )
    stage = executable.with_name("python.export-launcher-stage")
    stage.write_text(source)
    stage.chmod(0o700)
    stage.replace(executable)
    return {"launcher": str(executable), "retained_interpreter": str(retained)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    profile = root / "runtime-epoch3"
    manifest = json.loads((profile / "image-copy-manifest.json").read_text())
    archive = profile / "approved-images.tar"
    apollo = json.loads((profile / "apollo-image-copy-manifest.json").read_text())
    apollo_archive = profile / "apollo-python-image.tar"
    if not apollo_archive.is_file() or not apollo_archive.stat().st_size:
        raise ValueError("The identical historical Apollo Python sandbox image is required")
    if not archive.is_file() or not archive.stat().st_size:
        raise ValueError("The completed, source-preserving image archive is required")
    if (profile / "runtime-ready.json").exists():
        raise ValueError("A qualified runtime is immutable; use another deployment epoch")
    for path in [
        profile / "graph-owned",
        Path("/run/user/1003/h148f"),
        Path("/run/user/1003/h148ft"),
    ]:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
    (profile / "bin/container_admission.py").write_bytes(
        Path(__file__).with_name("container_admission.py").read_bytes()
    )
    (profile / "bin/workspace_transfer.py").write_bytes(
        Path(__file__).with_name("workspace_transfer.py").read_bytes()
    )
    (profile / "workspace-transfer.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "enabled_at": time.time(),
                "image_id": apollo["Id"],
                "preflight_scripts": {},
            }
        )
    )
    previous = profile / "bin/podman"
    export_wrapper = profile / "bin/podman-readonly-export"
    export_wrapper.write_bytes(previous.read_bytes())
    export_wrapper.chmod(0o755)
    previous.write_text(wrapper_source())
    previous.chmod(0o755)
    common = '[engine]\nlock_type="file"\nnum_locks=32768\n'
    (profile / "cli.conf").write_text(common)
    (profile / "api.conf").write_text(
        '[containers]\nuserns="keep-id"\nlog_driver="journald"\n'
        + common
        + 'cgroup_manager="systemd"\nevents_logger="journald"\n'
    )
    with (profile / "image-import.log").open("w") as log:
        subprocess.run(
            [str(previous), "load", "--quiet", "--input", str(archive)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1800,
        )
    subprocess.run(
        [str(previous), "load", "--quiet", "--input", str(apollo_archive)],
        capture_output=True,
        check=True,
        timeout=600,
    )
    manifest["chosen"] = [*manifest["chosen"], apollo["Id"]]
    manifest["images"] = [*manifest["images"], apollo]
    manifest["required"] = [*manifest["required"], apollo["Id"]]
    result = subprocess.run(
        [str(previous), "image", "inspect", *manifest["chosen"]],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    imported = {x["Id"].removeprefix("sha256:"): x for x in json.loads(result.stdout)}
    for original in manifest["images"]:
        identity = original["Id"].removeprefix("sha256:")
        if imported[identity]["RootFS"] != original["RootFS"]:
            raise ValueError("Imported image filesystem changed")
    # Saving by content ID preserves bytes but not the original tag aliases.
    # Restore only aliases frozen in the read-only source manifest.
    for original in manifest["images"]:
        for tag in original.get("RepoTags", []):
            subprocess.run([str(previous), "tag", original["Id"], tag], check=True, timeout=60)
    for original in manifest["images"]:
        for tag in original.get("RepoTags", []):
            resolved = (
                subprocess.check_output(
                    [str(previous), "image", "inspect", "--format", "{{.Id}}", tag],
                    text=True,
                    timeout=60,
                )
                .strip()
                .removeprefix("sha256:")
            )
            if resolved != original["Id"].removeprefix("sha256:"):
                raise ValueError("Imported image alias changed its content identity")
    info = json.loads(
        subprocess.check_output([str(previous), "info", "--format", "json"], text=True, timeout=60)
    )
    if Path(info["store"]["graphRoot"]) != profile / "graph-owned":
        raise ValueError("Runtime did not use the private store")
    if any("imagestore" in key for key in info["store"].get("graphOptions", {})):
        raise ValueError("Qualified execution must own its images, not depend on the source store")
    result = {
        "graph_root": str(profile / "graph-owned"),
        "lock_type": "file",
        "num_locks": 32768,
        "required_images": manifest["required"],
        "copied_images": len(imported),
        "source_store_modified": False,
    }
    result["mcp_launcher"] = install_apollo_launcher(root)
    (profile / "runtime-ready.json").write_text(json.dumps(result, indent=2))
    (root / "recovery-runtime.json").write_text(
        json.dumps(
            {
                "bin_dir": str(profile / "bin"),
                "docker_host": "unix:///run/user/1003/h148-ale.sock",
                "qualified_profile": str(profile / "runtime-ready.json"),
            },
            indent=2,
        )
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

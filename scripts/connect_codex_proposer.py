"""Install a bridge descriptor/capability and hold an SSH reverse tunnel.

Only the random bridge capability is sent. The proposer host's ChatGPT login file is not read.
Run this and the local service under a host-owned supervisor for real campaigns.
"""

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Existing SSH alias, e.g. model-host")
    parser.add_argument("--descriptor-file", required=True, type=Path)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--remote-root", required=True, type=Path)
    parser.add_argument("--remote-port", required=True, type=int)
    args = parser.parse_args()
    if not args.remote_root.is_absolute() or ".." in args.remote_root.parts:
        parser.error("Use an explicit absolute remote staging directory")
    if args.host.startswith("-") or not 1 <= args.remote_port <= 65535:
        parser.error("Invalid SSH alias or tunnel port")
    descriptor = json.loads(args.descriptor_file.read_text())
    url = urlsplit(descriptor["bridge_url"])
    if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port:
        parser.error("Descriptor must refer to the loopback local bridge")
    descriptor["bridge_url"] = f"http://127.0.0.1:{args.remote_port}"
    # The remote program is fixed trusted setup; all user data travels as JSON
    # on stdin, never as executable shell interpolation or command arguments.
    remote = """import json,os,pathlib,stat,sys
value=json.load(sys.stdin)
root=pathlib.Path(value['root'])
root.mkdir(parents=True,exist_ok=True,mode=0o700)
if root.is_symlink() or root.stat().st_uid!=os.getuid() or root.stat().st_mode&0o077:
 raise ValueError('Private bridge staging directory required')
items=[('bridge-token',value['token']),('bridge.json',json.dumps(value['descriptor'],indent=2)+chr(10))]
for name,content in items:
 path=root/name
 if path.exists():
  info=path.lstat()
  if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_mode&0o077:
   raise ValueError('Private regular bridge file required')
  if path.read_text()!=content:
   raise ValueError('Existing bridge binding differs; use a fresh directory')
  continue
 fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
 with os.fdopen(fd,'w') as output: output.write(content)
print(json.dumps({'descriptor':str(root/'bridge.json'),'token_file':str(root/'bridge-token')}))
"""
    payload = {
        "root": str(args.remote_root),
        "descriptor": descriptor,
        "token": args.token_file.read_text().strip(),
    }
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", args.host, "python3 -c " + shlex.quote(remote)],
        input=json.dumps(payload),
        text=True,
        check=True,
    )
    subprocess.run(
        [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-R",
            f"127.0.0.1:{args.remote_port}:127.0.0.1:{url.port}",
            args.host,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

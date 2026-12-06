#!/usr/bin/python3
"""Task-scoped Podman safety wrapper for an explicitly bound RSI recovery.

The owning launcher selects this executable as ``podman`` in its private PATH.
Only Diana Pi container creation changes; all other commands pass through.
"""

from __future__ import annotations

import os
import sys

_REAL_PODMAN = "/usr/bin/podman"


def scoped_arguments(arguments):
    if not arguments or arguments[0] != "create":
        return list(arguments)
    name = None
    for index, argument in enumerate(arguments):
        if argument == "--name" and index + 1 < len(arguments):
            name = arguments[index + 1]
        elif argument.startswith("--name="):
            name = argument.partition("=")[2]
    if not isinstance(name, str) or not name.startswith("diana-pi-"):
        return list(arguments)
    cleaned = []
    index = 1
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--init" or argument.startswith("--init="):
            raise ValueError("Pi container already specifies init")
        if argument == "--pids-limit":
            if index + 1 >= len(arguments) or arguments[index + 1] != "2048":
                raise ValueError("Unexpected original Pi PID limit")
            index += 2
            continue
        if argument.startswith("--pids-limit="):
            if argument != "--pids-limit=2048":
                raise ValueError("Unexpected original Pi PID limit")
            index += 1
            continue
        cleaned.append(argument)
        index += 1
    return ["create", "--init", "--pids-limit=1024", *cleaned]


def main():
    os.execv(_REAL_PODMAN, [_REAL_PODMAN, *scoped_arguments(sys.argv[1:])])


if __name__ == "__main__":
    main()

"""Validate explicit CUDA device selections without importing a GPU runtime."""

import re


def cuda_devices(selection: str) -> tuple[str, ...]:
    """Accept unique physical indices or full GPU UUIDs; never implicit devices."""
    if not isinstance(selection, str):
        raise ValueError("explicitly select unique physical GPU indices or full GPU UUIDs")
    devices = tuple(selection.split(","))
    indices = all(re.fullmatch(r"[0-9]+", device) for device in devices)
    uuids = all(
        re.fullmatch(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", device)
        for device in devices
    )
    if not (indices or uuids) or len(set(devices)) != len(devices):
        raise ValueError("explicitly select unique physical GPU indices or full GPU UUIDs")
    return devices

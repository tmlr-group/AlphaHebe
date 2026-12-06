"""Track ALE pool ownership and confirm release across Docker/Podman stores.

This scoring-boundary guard changes resource lifetime only. The upstream
pool still creates and executes each case with its original resource limits.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

from alphahebe._internal.json_file import write_json
from alphahebe._internal.process_identity import process_alive, process_identity

LOCK = threading.RLock()
LOG = logging.getLogger(__name__)


def socket_url():
    # Only local Unix endpoints may be registered for this host's supervisor.
    value = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock")
    if not value.startswith("unix:///"):
        raise ValueError("ALE cleanup requires a local Unix container endpoint")
    return value


def release(container, record, path, *, attempts=3):
    """A DELETE return value alone is not evidence of actual release."""
    from docker.errors import NotFound

    for _ in range(attempts):
        failure = None
        try:
            container.remove(force=True)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        try:
            container.client.api.inspect_container(container.id)
        except NotFound:
            path.unlink(missing_ok=True)
            return True
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        record.update(status="pending", error=failure or "Container still present after DELETE")
        record["attempts"] = record.get("attempts", 0) + 1
        write_json(path, record)
    LOG.warning("ALE container cleanup pending: %s (%s)", container.id, record["error"])
    return False


@contextlib.contextmanager
def pool_cleanup(root):
    """Rollback failed enters; retain failed releases for host-owned retry."""
    from ale_bench.tool_wrappers.reusable_container_pool import (
        ReusableSubmissionContainerPool,
        ReusableToolContainerPool,
    )

    folder = Path(root) / "ale-pools"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    endpoint = socket_url()
    owner = process_identity()
    records = {}

    creating = threading.local()
    created = {}

    def register(pool, container):
        if container.id in records:
            return container
        if not re.fullmatch("[a-f0-9]{64}", container.id):
            raise ValueError("ALE returned an invalid container identity")
        path = folder / (container.id + ".json")
        record = {
            "container_id": container.id,
            "endpoint": endpoint,
            "owner": owner,
            "at": time.time(),
            "status": "owned",
        }
        records[container.id] = (path, record)
        created.setdefault(id(pool), []).append(container)
        try:
            write_json(path, record)
        except BaseException:
            release(container, record, path)
            raise
        return container

    def track_create(original):
        def create(pool):
            creating.pool = pool
            try:
                return register(pool, original(pool))
            finally:
                creating.pool = None

        return create

    from docker.models.containers import ContainerCollection

    def sdk_create(collection, *args, **kwargs):
        container = original_create(collection, *args, **kwargs)
        pool = getattr(creating, "pool", None)
        if pool is not None and collection.client is pool._client:
            # Record immediately after CREATE, before SDK run() calls START.
            # A failed START otherwise leaves an unregistered created container.
            register(pool, container)
        return container

    def remove(pool, container):
        path, record = records[container.id]
        release(container, record, path)

    def rollback(original):
        def enter(pool):
            try:
                return original(pool)
            except BaseException:
                try:
                    pool.__exit__(None, None, None)
                except Exception:
                    LOG.exception(
                        "ALE pool rollback failed; registered containers retained for retry"
                    )
                finally:
                    # Also cover CREATE-before-START resources not appended to
                    # upstream _containers, even if client shutdown failed.
                    for container in created.get(id(pool), []):
                        path, record = records[container.id]
                        if path.exists() and record["status"] == "owned":
                            try:
                                release(container, record, path)
                            except Exception:
                                LOG.exception("ALE rollback release failed: %s", container.id)
                raise

        return enter

    # These are process-wide upstream classes. Serialize guard scopes and restore
    # all methods even after scoring/initialization failure.
    with LOCK:
        original_create = ContainerCollection.create
        originals = [(ContainerCollection, "create", original_create)]
        ContainerCollection.create = sdk_create
        try:
            for cls in (ReusableSubmissionContainerPool, ReusableToolContainerPool):
                for name, replacement in (
                    ("_create_container", track_create(cls._create_container)),
                    ("_remove_container", remove),
                    ("__enter__", rollback(cls.__enter__)),
                ):
                    originals.append((cls, name, getattr(cls, name)))
                    setattr(cls, name, replacement)
            yield
        finally:
            for cls, name, original in reversed(originals):
                setattr(cls, name, original)


def pending_pool_count(root: Path) -> int:
    """Count registered containers whose release has not yet been confirmed."""
    return sum(1 for _ in (Path(root) / "ale-pools").glob("*.json"))


def reap_registered_pools(root):
    """Use each dead owner's recorded endpoint, including the default store."""
    from docker import DockerClient

    for path in (Path(root) / "ale-pools").glob("*.json"):
        try:
            record = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        if record["status"] != "pending" and process_alive(record["owner"]):
            continue
        cid = record["container_id"]
        if not re.fullmatch("[a-f0-9]{64}", cid) or path.stem != cid:
            raise ValueError("Invalid registered ALE container identity")
        endpoint = record["endpoint"]
        if not endpoint.startswith("unix:///"):
            raise ValueError("Refusing nonlocal ALE cleanup endpoint")
        from docker.errors import NotFound

        client = None
        try:
            client = DockerClient(base_url=endpoint, timeout=15)
            try:
                container = client.containers.get(cid)
            except NotFound:
                path.unlink(missing_ok=True)
                continue
            release(container, record, path)
        except Exception as exc:
            record.update(status="pending", error=f"{type(exc).__name__}: {exc}")
            write_json(path, record)
            LOG.warning("ALE cleanup endpoint failed for %s: %s", cid, record["error"])
        finally:
            if client is not None:
                client.close()


def reap_legacy_pools(podman: str, receipts: Path):
    """Reap legacy pools in an explicitly owned private container store only."""
    rows = json.loads(
        subprocess.check_output([podman, "ps", "--all", "--format", "json"], text=True, timeout=30)
    )
    if not rows:
        return
    items = json.loads(
        subprocess.check_output(
            [podman, "inspect", *[x["Id"] for x in rows]], text=True, timeout=60
        )
    )
    removed = []
    for item in items:
        temporary = [
            m["Source"] for m in item.get("Mounts", []) if m.get("Source", "").startswith("/tmp/")
        ]
        if (
            "sleep infinity" in " ".join(item.get("Args", []))
            and temporary
            and all(not Path(p).exists() for p in temporary)
        ):
            result = subprocess.run(
                [podman, "rm", "--force", item["Id"]],
                capture_output=True,
                timeout=30,
            )
            removed.append({"id": item["Id"], "returncode": result.returncode})
    if removed:
        receipts.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(
            receipts / (uuid4().hex + ".json"),
            {
                "at": time.time(),
                "reason": "Private ALE source and scratch paths are gone",
                "containers": removed,
            },
        )

"""Failure-path tests using upstream pool lifecycle and constructed Docker I/O."""

import json
import os
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("docker")
try:
    pytest.importorskip("cairocffi")
except OSError as exc:
    pytest.skip(f"ALE-Bench needs the Cairo native library: {exc}", allow_module_level=True)
pytest.importorskip("ale_bench")
from ale_bench.tool_wrappers import reusable_container_pool as pools
from docker.errors import APIError, NotFound

from alphahebe.integrations.diana.benchmarks import ale_pool_cleanup as cleanup


def box(cid="a" * 64):
    container = Mock(id=cid)
    container.client.api.inspect_container.side_effect = NotFound("gone")
    return container


def pool_fixture(tmp_path, kind, count=2):
    if kind == "submission":
        from ale_bench.code_language import CodeLanguage, JudgeVersion
        from ale_bench.data import ProblemType

        return pools.ReusableSubmissionContainerPool(
            CodeLanguage.CPP20,
            JudgeVersion.V202301,
            tmp_path,
            tmp_path,
            tmp_path,
            next(iter(ProblemType)),
            count,
        )
    return pools.ReusableToolContainerPool(tmp_path, tmp_path, count)


@pytest.mark.parametrize("kind", ["submission", "tool"])
def test_failed_enter_rolls_back_created_containers_and_preserves_error(tmp_path, kind):
    container = box()
    client = Mock()
    client.containers.run.side_effect = [container, ValueError("second create failed")]
    context = Mock()
    context.__enter__ = Mock(return_value=client)
    context.__exit__ = Mock()
    original = pools.ReusableSubmissionContainerPool.__enter__
    with patch.object(pools, "docker_client", return_value=context):
        pool = pool_fixture(tmp_path, kind)
    with cleanup.pool_cleanup(tmp_path), pytest.raises(ValueError, match="second create failed"):
        with pool:
            pytest.fail("failed initialization must not execute cases")
    container.remove.assert_called_once_with(force=True)
    context.__exit__.assert_called_once()
    assert not list((tmp_path / "ale-pools").glob("*.json"))
    assert pools.ReusableSubmissionContainerPool.__enter__ is original


@pytest.mark.parametrize("kind", ["submission", "tool"])
def test_failed_delete_does_not_skip_remaining_pool_or_client_close(tmp_path, kind, caplog):
    stuck, good = box(), box("b" * 64)
    stuck.remove.side_effect = APIError("delete failed")
    stuck.client.api.inspect_container.side_effect = None
    client = Mock()
    client.containers.run.side_effect = [stuck, good]
    context = Mock()
    context.__enter__ = Mock(return_value=client)
    context.__exit__ = Mock()
    with patch.object(pools, "docker_client", return_value=context):
        pool = pool_fixture(tmp_path, kind)
    with cleanup.pool_cleanup(tmp_path):
        with pool:
            pass
    assert stuck.remove.call_count == 3
    good.remove.assert_called_once()
    context.__exit__.assert_called_once()
    pending = list((tmp_path / "ale-pools").glob("*.json"))
    assert len(pending) == 1
    assert json.loads(pending[0].read_text())["status"] == "pending"
    assert "cleanup pending" in caplog.text


def test_delete_error_after_actual_removal_is_success(tmp_path):
    container = box()
    container.remove.side_effect = APIError("runtime error after removal")
    path = tmp_path / "pending.json"
    path.write_text("{}")
    assert cleanup.release(container, {}, path)
    assert not path.exists()
    assert container.remove.call_count == 1


def test_successful_delete_still_requires_absence_confirmation(tmp_path):
    container = box()
    container.client.api.inspect_container.side_effect = [{}, NotFound("gone")]
    path = tmp_path / "pending.json"
    assert cleanup.release(container, {}, path)
    assert container.remove.call_count == 2
    assert not path.exists()


@pytest.mark.parametrize(
    "endpoint", ["unix:///var/run/docker.sock", "unix:///run/user/1003/h148-ale.sock"]
)
def test_reaper_routes_to_recorded_store_and_retries_pending_live_owner(tmp_path, endpoint):
    folder = tmp_path / "ale-pools"
    folder.mkdir()
    path = folder / ("a" * 64 + ".json")
    path.write_text(
        json.dumps(
            {
                "container_id": "a" * 64,
                "endpoint": endpoint,
                "owner": cleanup.process_identity(),
                "status": "pending",
            }
        )
    )
    client = Mock()
    client.containers.get.return_value = box()
    with patch("docker.DockerClient", return_value=client) as factory:
        cleanup.reap_registered_pools(tmp_path)
    factory.assert_called_once_with(base_url=endpoint, timeout=15)
    client.containers.get.assert_called_once_with("a" * 64)
    client.close.assert_called_once()
    assert not path.exists()


def test_reaper_preserves_live_owned_pool_and_unregistered_containers(tmp_path):
    folder = tmp_path / "ale-pools"
    folder.mkdir()
    path = folder / ("a" * 64 + ".json")
    path.write_text(
        json.dumps(
            {
                "container_id": "a" * 64,
                "endpoint": "unix:///var/run/docker.sock",
                "owner": cleanup.process_identity(),
                "status": "owned",
            }
        )
    )
    with patch("docker.DockerClient") as factory:
        cleanup.reap_registered_pools(tmp_path)
    factory.assert_not_called()
    assert path.exists()


def test_dead_owner_is_reaped_even_without_normal_exit(tmp_path):
    folder = tmp_path / "ale-pools"
    folder.mkdir()
    path = folder / ("a" * 64 + ".json")
    path.write_text(
        json.dumps(
            {
                "container_id": "a" * 64,
                "endpoint": "unix:///var/run/docker.sock",
                "owner": {"pid": os.getpid(), "start_ticks": -1},
                "status": "owned",
            }
        )
    )
    client = Mock()
    client.containers.get.return_value = box()
    with patch("docker.DockerClient", return_value=client):
        cleanup.reap_registered_pools(tmp_path)
    assert not path.exists()


def test_failed_start_is_registered_before_sdk_run_returns(tmp_path):
    from docker.models.containers import ContainerCollection

    container = box()
    context = Mock()
    client = Mock()
    collection = ContainerCollection(client=client)
    client.containers = collection
    context.__enter__ = Mock(return_value=client)
    context.__exit__ = Mock()

    # Exercise the real pool's run call through SDK create/start behavior without
    # requiring a daemon. CREATE returns, then START fails before pool append.
    def run(collection, **kwargs):
        created = collection.create(image=kwargs["image"])
        assert (tmp_path / "ale-pools" / (created.id + ".json")).exists()
        raise RuntimeError("start failed")

    with patch.object(pools, "docker_client", return_value=context):
        pool = pool_fixture(tmp_path, "tool", 1)
    with (
        patch.object(ContainerCollection, "create", return_value=container),
        patch.object(ContainerCollection, "run", run),
        cleanup.pool_cleanup(tmp_path),
        pytest.raises(RuntimeError, match="start failed"),
    ):
        with pool:
            pytest.fail("START failed")
    container.remove.assert_called_once()
    assert not list((tmp_path / "ale-pools").glob("*.json"))


def test_unavailable_endpoint_does_not_block_other_registered_releases(tmp_path, caplog):
    folder = tmp_path / "ale-pools"
    folder.mkdir()
    for cid in ("a" * 64, "b" * 64):
        (folder / (cid + ".json")).write_text(
            json.dumps(
                {
                    "container_id": cid,
                    "endpoint": "unix:///var/run/docker.sock",
                    "owner": {"pid": os.getpid(), "start_ticks": -1},
                    "status": "owned",
                }
            )
        )
    client = Mock()
    client.containers.get.return_value = box("b" * 64)
    with patch("docker.DockerClient", side_effect=[OSError("socket unavailable"), client]):
        cleanup.reap_registered_pools(tmp_path)
    remaining = list(folder.glob("*.json"))
    assert len(remaining) == 1
    assert json.loads(remaining[0].read_text())["status"] == "pending"
    assert "socket unavailable" in caplog.text
    client.close.assert_called_once()

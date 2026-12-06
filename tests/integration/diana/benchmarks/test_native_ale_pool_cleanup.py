"""Opt-in, no-model Linux probe: only its own temporary ALE containers are touched."""

import os
from unittest.mock import patch

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ALPHAHEBE_ALE_CLEANUP_NATIVE") != "1",
    reason="explicit container probe opt-in required",
)


@pytest.mark.parametrize("failure", ["second_create", "start"])
def test_real_container_is_absent_after_initialization_failure(tmp_path, failure):
    from ale_bench.code_language import CodeLanguage, JudgeVersion
    from ale_bench.data import ProblemType
    from ale_bench.tool_wrappers.reusable_container_pool import ReusableSubmissionContainerPool
    from docker import DockerClient
    from docker.errors import NotFound
    from docker.models.containers import Container, ContainerCollection

    from alphahebe.integrations.diana.benchmarks import ale_pool_cleanup as cleanup

    pool = ReusableSubmissionContainerPool(
        CodeLanguage.CPP20,
        JudgeVersion.V202301,
        tmp_path,
        tmp_path,
        tmp_path,
        ProblemType.BATCH,
        2,
    )
    observed = []
    real_start = Container.start
    real_create = ContainerCollection.create

    def start(container, *args, **kwargs):
        observed.append(container.id)
        if failure == "start":
            raise RuntimeError("injected START failure")
        return real_start(container, *args, **kwargs)

    def create(collection, *args, **kwargs):
        if failure == "second_create" and observed:
            raise RuntimeError("injected second CREATE failure")
        return real_create(collection, *args, **kwargs)

    # Outer cleanup is an additional probe safety net, not the assertion under test.
    client = DockerClient(base_url=os.environ["DOCKER_HOST"], timeout=15)
    try:
        with (
            patch.object(Container, "start", start),
            patch.object(ContainerCollection, "create", create),
            cleanup.pool_cleanup(tmp_path),
            pytest.raises(RuntimeError, match="injected"),
        ):
            with pool:
                pytest.fail("initialization failed")
        assert len(observed) == 1
        for cid in observed:
            with pytest.raises(NotFound):
                client.containers.get(cid)
        assert not list((tmp_path / "ale-pools").glob("*.json"))
    finally:
        for cid in observed:
            try:
                client.containers.get(cid).remove(force=True)
            except NotFound:
                pass
        client.close()

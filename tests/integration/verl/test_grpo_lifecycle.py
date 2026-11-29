"""Rollout engine ownership survives success and failed worker initialization."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip(
    "vllm",
    reason="GRPO engine lifecycle coverage needs the optional vLLM training runtime",
)

from verl.workers.rollout.vllm_rollout import vllm_async_server

from alphahebe.backends.verl.on_policy.grpo_runner import (
    DianaGRPOTrainer,
    HebeVLLMHttpServer,
    HebeVLLMReplica,
)
from alphahebe.backends.verl.on_policy.trainer import StepwisePPOTrainer


def test_server_shutdown_closes_engine_once():
    server = object.__new__(HebeVLLMHttpServer)
    engine = Mock()
    server.engine = engine

    asyncio.run(server.shutdown_engine())
    asyncio.run(server.shutdown_engine())

    engine.shutdown.assert_called_once_with()
    assert server.engine is None


def test_trainer_shutdown_waits_for_all_servers(monkeypatch):
    trainer = object.__new__(DianaGRPOTrainer)
    servers = [
        SimpleNamespace(shutdown_engine=SimpleNamespace(remote=Mock(return_value=i)))
        for i in range(2)
    ]
    trainer._rollout_replicas = [SimpleNamespace(servers=servers)]
    trainer.llm_server_manager = SimpleNamespace(server_handles=servers)
    trainer.config = SimpleNamespace(alphahebe={})
    get = Mock()
    monkeypatch.setattr("alphahebe.backends.verl.on_policy.grpo_runner.ray.get", get)

    trainer.shutdown_rollout_engine()

    get.assert_called_once_with([0, 1])
    for server in servers:
        server.shutdown_engine.remote.assert_called_once_with()


def test_worker_initialization_restores_verl_replica_after_failure(monkeypatch):
    trainer = object.__new__(DianaGRPOTrainer)
    original = vllm_async_server.vLLMReplica

    def fail(self):
        assert issubclass(vllm_async_server.vLLMReplica, HebeVLLMReplica)
        raise RuntimeError("worker launch failed")

    monkeypatch.setattr(StepwisePPOTrainer, "init_workers", fail)

    with pytest.raises(RuntimeError, match="worker launch failed"):
        trainer.init_workers()
    assert vllm_async_server.vLLMReplica is original

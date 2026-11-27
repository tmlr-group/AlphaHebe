"""Real router gradients and immutable native-call alignment for rollout replay."""

import json
from types import SimpleNamespace

import pytest

from alphahebe.optimization.lifecycle.contracts.sampling import TokenTurn


@pytest.fixture(autouse=True)
def require_numpy():
    pytest.importorskip("numpy", reason="optional rollout route evidence requires numpy")


@pytest.mark.parametrize("reentrant", [True, False])
def test_replay_keeps_router_gradients_through_checkpoint_and_parameter_update(reentrant):
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint

    from alphahebe.backends.verl._internal.router_replay import replay_router_output

    weight = torch.nn.Parameter(torch.tensor([[0.2, 0.5], [1.0, -0.3], [-0.7, 0.2]]))
    x = torch.tensor([[0.3, -0.2], [0.8, 0.7]], requires_grad=True)
    routes = torch.tensor([[2, 0], [-1, -1]])
    selected = []

    def forward(value):
        logits = value @ weight.T
        scores, ids = logits.softmax(-1).topk(2, dim=-1)
        _, scores, ids = replay_router_output((logits, scores, ids), routes)
        selected.append(ids.detach().clone())
        return (scores * torch.tensor([1.0, 3.0])).sin().sum()

    optimizer = torch.optim.SGD([weight], lr=0.1)
    before = weight.detach().clone()
    loss = checkpoint(forward, x, use_reentrant=reentrant)
    loss.backward()
    assert len(selected) == 2
    assert all(ids[0].tolist() == [2, 0] for ids in selected)
    assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, weight)
    updated = forward(x)
    assert updated.item() != loss.item()


def _capture(tmp_path):
    import numpy as np

    from alphahebe.backends.verl._internal.route_evidence import save_routes

    turn = TokenTurn((11, 12), (13, 14, 15), (1, 1, 1), (-0.2, -0.3, -0.4))
    routes = np.broadcast_to(np.arange(8), (4, 40, 8)).copy()
    native = SimpleNamespace(routed_experts=routes)
    identity = {"task_id": "task", "sample_index": 0, "turn_index": 0}
    save_routes(tmp_path, "call", native, turn, "step-1-sync-a", identity)
    sample = SimpleNamespace(task_id="task", sample_index=0)
    return [(sample, 0, turn)]


def test_native_routes_align_with_left_prompt_padding_and_unfed_final_token(tmp_path):
    import numpy as np

    from alphahebe.backends.verl._internal.route_evidence import load_route_rows

    turns = _capture(tmp_path)
    rows, refs = load_route_rows(tmp_path, turns, "step-1-sync-a", 5, 5)
    assert rows.shape == (1, 10, 40, 8)
    assert np.all(rows[:, :3] == -1)
    assert np.all(rows[:, 3:7] >= 0)
    assert np.all(rows[:, 7:] == -1)
    assert refs[0]["call_id"] == "call"


def test_multiple_turns_keep_their_own_causal_routes_when_consumed_out_of_order(tmp_path):
    import numpy as np

    from alphahebe.backends.verl._internal.route_evidence import load_route_rows, save_routes

    first = _capture(tmp_path)
    sample = first[0][0]
    turn = TokenTurn((11, 12, 13, 14, 15, 21), (22, 23), (1, 1), (-0.5, -0.6))
    save_routes(
        tmp_path,
        "second",
        SimpleNamespace(routed_experts=np.tile(np.arange(8, 16), (7, 40, 1))),
        turn,
        "step-1-sync-a",
        {"task_id": "task", "sample_index": 0, "turn_index": 1},
    )
    rows, refs = load_route_rows(tmp_path, [(sample, 1, turn), *first], "step-1-sync-a", 6, 3)
    np.testing.assert_array_equal(rows[0, :7, 0], np.tile(np.arange(8, 16), (7, 1)))
    np.testing.assert_array_equal(rows[1, 4:8, 0], np.tile(np.arange(8), (4, 1)))
    assert np.all(rows[0, 7:] == -1) and np.all(rows[1, :4] == -1)
    assert [ref["call_id"] for ref in refs] == ["second", "call"]


@pytest.mark.parametrize("bad_id", [-1, 256, 1])
def test_invalid_or_duplicate_generation_experts_leave_no_artifacts(tmp_path, bad_id):
    import numpy as np

    from alphahebe.backends.verl._internal.route_evidence import save_routes

    routes = np.tile(np.arange(8), (2, 40, 1))
    routes[0, 0, 0] = bad_id
    with pytest.raises(ValueError, match="outside|duplicate"):
        save_routes(
            tmp_path,
            "invalid",
            SimpleNamespace(routed_experts=routes),
            TokenTurn((11,), (12, 13), (1, 1), (-0.2, -0.3)),
            "step-1-sync-a",
            {"task_id": "task", "sample_index": 0, "turn_index": 0},
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("corruption", ["stale", "tokens", "digest", "duplicate", "missing"])
def test_route_evidence_rejects_wrong_calls_and_artifacts(tmp_path, corruption):
    from alphahebe.backends.verl._internal.route_evidence import load_route_rows

    turns = _capture(tmp_path)
    path = tmp_path / "call.routes.json"
    value = json.loads(path.read_text())
    if corruption == "stale":
        value["publication"] = "step-0-sync-a"
    elif corruption == "tokens":
        value["turn"]["prompt_token_ids"][0] += 1
    elif corruption == "digest":
        value["sha256"] = "0" * 64
    elif corruption == "duplicate":
        (tmp_path / "duplicate.routes.json").write_text(path.read_text())
    elif corruption == "missing":
        path.unlink()
    if corruption != "missing":
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_route_rows(tmp_path, turns, "step-1-sync-a", 5, 5)


@pytest.mark.parametrize("enabled", [True, False])
def test_replay_weight_sync_releases_cache_before_each_publication(monkeypatch, enabled):
    pytest.importorskip("ray")
    pytest.importorskip("vllm", reason="native engine lifecycle requires vLLM")
    from alphahebe.backends.verl.on_policy.grpo_runner import DianaGRPOTrainer
    from alphahebe.backends.verl.on_policy.trainer import StepwisePPOTrainer

    events = []
    monkeypatch.setattr(
        StepwisePPOTrainer, "_sync_rollout_weights", lambda self: events.append("sync")
    )
    trainer = object.__new__(DianaGRPOTrainer)
    trainer.config = SimpleNamespace(alphahebe={"replay_rollout_routes": enabled})
    trainer.checkpoint_manager = SimpleNamespace(sleep_replicas=lambda: events.append("sleep"))
    trainer._sync_rollout_weights()
    trainer._sync_rollout_weights()
    assert events == (["sleep", "sync", "sleep", "sync"] if enabled else ["sync", "sync"])

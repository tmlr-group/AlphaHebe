"""Read-only hooks for the pinned Qwen3.5/3.6 diagnostic implementations.

These hooks retain the experts actually dispatched, not a second top-k estimate.
All arrays are CPU NumPy data; loading them never requires pickle.
"""

import json
from pathlib import Path


class LayerTrace:
    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "identity.json").write_text(json.dumps(identity, sort_keys=True))
        self.positions = None
        self.call = -1
        self.pending = {}
        self.handles = []
        self.pending_restores = []

    def begin(self, positions):
        if self.pending:
            raise RuntimeError("Incomplete layer trace from previous forward")
        self.positions = positions.detach().cpu().numpy().copy()
        if self.positions.ndim == 2:
            self.positions = self.positions[0]
        self.call += 1

    def put(self, layer, key, value):
        self.pending.setdefault(layer, {})[key] = value.detach().cpu().numpy().copy()

    def finish_layer(self, layer, hidden):
        import numpy as np

        self.put(layer, "hidden", hidden)
        data = self.pending.pop(layer)
        if set(data) != {"hidden", "router_logits", "expert_ids", "expert_weights"}:
            raise RuntimeError(f"Missing actual routing trace at layer {layer}: {set(data)}")
        if any(len(array) != len(self.positions) for array in data.values()):
            raise RuntimeError("Trace rows do not match model positions")
        path = self.directory / f"layer-{layer:02d}-call-{self.call:04d}.npz"
        with path.open("xb") as stream:
            np.savez(stream, positions=self.positions, **data)

    def close(self):
        for handle in self.handles:
            handle.remove()
        if self.pending:
            raise RuntimeError("Incomplete final layer trace")


def start_vllm_trace(model, *, directory, identity):
    from vllm.distributed import get_tensor_model_parallel_rank

    if get_tensor_model_parallel_rank() != 0:
        return 0
    if hasattr(model, "_hebe_trace"):
        raise RuntimeError("Trace already active")
    trace = LayerTrace(directory, identity)
    model._hebe_trace = trace

    def begin(module, args, kwargs):
        positions = kwargs.get("positions")
        if positions is None:
            positions = args[1]
        trace.begin(positions)

    trace.handles.append(model.register_forward_pre_hook(begin, with_kwargs=True))
    layers = [
        module for module in model.modules() if type(module).__name__ == "Qwen3_5DecoderLayer"
    ]
    if len(layers) != 40:
        raise ValueError(f"Expected the 40-layer Qwen3.6-35B-A3B model, got {len(layers)}")
    for index, layer in enumerate(layers):
        router = layer.mlp.experts.router
        original = router.select_experts

        def select(hidden_states, router_logits, *, index=index, original=original):
            weights, ids = original(hidden_states, router_logits)
            trace.put(index, "router_logits", router_logits)
            trace.put(index, "expert_ids", ids)
            trace.put(index, "expert_weights", weights)
            return weights, ids

        # No recomputation or replacement of the dispatch decision.
        router.select_experts = select
        trace.pending_restores.append((router, original))

        def end(module, args, output, *, index=index):
            hidden, residual = output
            trace.finish_layer(index, hidden + residual)

        trace.handles.append(layer.register_forward_hook(end))
    return len(layers)


def stop_vllm_trace(model):
    if not hasattr(model, "_hebe_trace"):
        return 0
    trace = model._hebe_trace
    for router, original in trace.pending_restores:
        router.select_experts = original
    trace.close()
    del model._hebe_trace
    return trace.call + 1


def start_hf_trace(model, directory, positions, identity):
    trace = LayerTrace(directory, identity)
    trace.begin(positions)
    layers = [
        module for module in model.modules() if type(module).__name__ == "Qwen3_5MoeDecoderLayer"
    ]
    if len(layers) != 40:
        raise ValueError(f"Expected the 40-layer Qwen3.6-35B-A3B model, got {len(layers)}")
    for index, layer in enumerate(layers):

        def route(module, args, output, *, index=index):
            logits, weights, ids = output
            trace.put(index, "router_logits", logits)
            trace.put(index, "expert_weights", weights)
            trace.put(index, "expert_ids", ids)

        def end(module, args, output, *, index=index):
            trace.finish_layer(index, output[0])

        trace.handles.append(layer.mlp.gate.register_forward_hook(route))
        trace.handles.append(layer.register_forward_hook(end))
    return trace


def read_layer(directory, layer):
    import numpy as np

    paths = sorted(Path(directory).glob(f"layer-{layer:02d}-call-*.npz"))
    if not paths:
        raise ValueError(f"Missing layer {layer} in {directory}")
    chunks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            chunks.append(dict(data))
    keys = {"positions", "hidden", "router_logits", "expert_ids", "expert_weights"}
    if any(set(chunk) != keys for chunk in chunks):
        raise ValueError("Incomplete layer trace")
    for chunk in chunks:
        count = len(chunk["positions"])
        if any(len(value) != count for value in chunk.values()):
            raise ValueError("Layer trace arrays have different token counts")
        ids = chunk["expert_ids"]
        if (
            ids.ndim != 2
            or ids.shape[1] != 8
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= 256)
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)
        ):
            raise ValueError("Invalid Qwen top-8 expert IDs")
        if any(not np.isfinite(value).all() for value in chunk.values()):
            raise ValueError("Nonfinite layer trace")
    combined = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in keys}
    order = np.argsort(combined["positions"])
    combined = {key: value[order] for key, value in combined.items()}
    if not np.array_equal(combined["positions"], np.arange(len(order))):
        raise ValueError("Trace must contain each unpadded token position exactly once")
    return combined


def replay_hf_routes(model, directory, identity):
    """Counterfactual only: keep HF scores, condition dispatch on captured vLLM IDs."""
    if json.loads((Path(directory) / "identity.json").read_text()) != identity:
        raise ValueError("Captured routes belong to a different token sequence or checkpoint")
    import torch

    handles = []
    layers = [
        module for module in model.modules() if type(module).__name__ == "Qwen3_5MoeDecoderLayer"
    ]
    if len(layers) != 40:
        raise ValueError("Route replay requires the pinned 40-layer model")
    for index, layer in enumerate(layers):
        ids = torch.from_numpy(read_layer(directory, index)["expert_ids"].astype("int64"))

        def route(module, args, output, *, ids=ids):
            logits, weights, original_ids = output
            selected = ids.to(logits.device)
            if selected.shape != original_ids.shape:
                raise ValueError("Captured routes do not match the HF token layout")
            probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
            scores = probabilities.gather(-1, selected)
            scores = scores / scores.sum(-1, keepdim=True)
            return logits, scores.to(weights.dtype), selected

        handles.append(layer.mlp.gate.register_forward_hook(route))
    return handles

"""Explicit verl engine plugin for Qwen3.5/3.6 FP32 FSDP2 rollout router replay.

Loaded only by replay-enabled jobs. The vendor registry is verl's extension
point; no installed framework code or default engine registration is replaced.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
from verl.utils import tensordict_utils as tu
from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

from alphahebe.integrations.apollo._internal.router_replay import replay_router_output


@EngineRegistry.register("language_model", "fsdp2", device="cuda", vendor="hebe_r3")
class QwenReplayEngine(FSDPEngineWithLMHead):
    def initialize(self):
        super().initialize()
        self._route_state = None
        self._route_phase = "idle"
        self._route_sequence = 0
        layers = []
        for name, module in self.module.named_modules():
            match = re.search(r"\.layers\.(\d+)\.mlp\.gate$", name)
            if match is None:
                continue
            if type(module).__name__ != "Qwen3_5MoeTopKRouter":
                raise ValueError("rollout replay requires the verified HF Qwen3.5 router")
            layer = int(match[1])
            layers.append(layer)
            module.register_forward_hook(self._router_hook(layer))
        if sorted(layers) != list(range(40)):
            raise ValueError("rollout replay must bind all 40 Qwen MoE layers exactly once")

    def _router_hook(self, layer):
        def hook(module, inputs, output):
            if self._route_state is None:
                raise RuntimeError("Qwen replay forward has no bound rollout routes")
            state = self._route_state
            result = (
                replay_router_output(output, state["routes"][:, layer])
                if state["mode"] == "replay"
                else output
            )
            state["calls"][self._route_phase][layer] += 1
            return result

        return hook

    def _finish_routes(self):
        state = self._route_state
        if state is None:
            return
        required = ["forward", "backward"] if state["backward_required"] else ["forward"]
        for phase in required:
            if not all(state["calls"][phase]):
                raise RuntimeError(f"router replay did not cover every layer during {phase}")
        directory = Path(os.environ["HEBE_ROUTE_AUDIT_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        rank = torch.distributed.get_rank()
        with (directory / f"rank-{rank}.jsonl").open("a") as target:
            json.dump({key: value for key, value in state.items() if key != "routes"}, target)
            target.write("\n")
        self._route_state = None

    def prepare_model_inputs(self, micro_batch):
        self._finish_routes()
        if (
            tu.get_non_tensor_data(micro_batch, "use_remove_padding", default=True)
            or self.use_ulysses_sp
        ):
            raise ValueError(
                "verified route replay requires padded forwards and sequence parallel size 1"
            )
        inputs, output_args = super().prepare_model_inputs(micro_batch)
        routes = micro_batch.get("routed_experts")
        if routes is None or not routes.is_nested:
            raise ValueError("actor received no token-aligned native rollout routes")
        ids = micro_batch["input_ids"]
        if not torch.equal(routes.offsets(), ids.offsets()):
            raise ValueError("route and token row boundaries differ")
        # The last generated token was never fed back into the live engine. It
        # predicts no scored response token; only that final position may be absent.
        for route_row in routes.unbind():
            if (route_row[:-1] < 0).any() or not (route_row[-1] == -1).all():
                raise ValueError(
                    "rollout routes must cover every causal input except the final token"
                )
        shape = (*inputs["input_ids"].shape, 40, 8)
        padded = torch.nested.to_padded_tensor(routes, padding=-1, output_size=shape)
        mode = tu.get_non_tensor_data(micro_batch, "hebe_route_mode", default="replay")
        if mode not in {"replay", "native"} or (mode == "native" and self._route_backward_required):
            raise ValueError(
                "native routing control is inference-only; actor updates require replay"
            )
        self._route_sequence += 1
        self._route_state = {
            "sequence": self._route_sequence,
            "mode": mode,
            "routes": padded.flatten(0, 1),
            "tokens": int((routes.values()[:, 0, 0] >= 0).sum().item()),
            "backward_required": self._route_backward_required,
            "calls": {"forward": [0] * 40, "backward": [0] * 40},
        }
        self._route_phase = "forward"
        return inputs, output_args

    def forward_step(self, micro_batch, loss_function, forward_only):
        self._route_backward_required = not forward_only
        result = super().forward_step(micro_batch, loss_function, forward_only)
        # verl performs loss.backward() after forward_step returns. Retain the
        # routes until that checkpoint recomputation has finished.
        self._route_phase = "backward"
        return result

    def forward_backward_batch(self, *args, **kwargs):
        try:
            result = super().forward_backward_batch(*args, **kwargs)
            self._finish_routes()
            return result
        finally:
            self._route_state = None
            self._route_phase = "idle"

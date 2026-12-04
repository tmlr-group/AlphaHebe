"""Diana-owned, stateless text sampling from an attested local model checkpoint.

This first training-capable harness is text-only and single-turn. Other Diana
harnesses are not made trainable merely by producing textual evaluation traces.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import register_agent

from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TokenTurn


@register_agent("hebe_local_model")
class LocalModelHarness(Agent):
    """Exact temperature-softmax sampling, without top-k/top-p or shared RNG state."""

    name = "hebe_local_model"
    version = "1"
    hebe_checkpoint_contract = "v1"

    def setup(self, config: dict) -> None:
        unknown = set(config) - {
            "checkpoint",
            "hebe_sampling",
            "device",
            "system_prompt",
            "hebe_checkpoint_contract",
        }
        if unknown:
            raise ValueError(f"unsupported local model settings: {sorted(unknown)}")
        self.checkpoint = ModelCheckpoint.from_dict(config["checkpoint"])
        plan = dict(config["hebe_sampling"])
        plan["policy"] = PolicyIdentity(**plan["policy"])
        self.plan = SamplingPlan(**plan)
        if self.checkpoint.policy != self.plan.policy:
            raise ValueError("requested sampling policy differs from checkpoint")
        self.system_prompt = config.get("system_prompt", "")
        if not isinstance(self.system_prompt, str):
            raise TypeError("system_prompt must be text")
        self.model, self.tokenizer = load_checkpoint(
            self.checkpoint, device=config.get("device", "cpu")
        )
        # Runner may dispatch concurrent tasks to one instance. Protect the model
        # resource without sharing per-sample token, KV-cache or generator state.
        self.lock = threading.Lock()

    def solve(self, task, sandbox=None) -> AgentResponse:
        if task.ground_truth is not None:
            raise PermissionError("model harness requires Diana's public task boundary")
        if task.attachments or sandbox is not None:
            raise ValueError("local model harness supports text-only tasks without tools/sandbox")
        index = task.metadata.get("sample_index")
        if type(index) is not int or not 0 <= index < self.plan.group_size:
            raise ValueError("Diana sample_index must be explicitly available to the harness")
        if task.task_id not in self.plan.task_ids:
            raise ValueError("task is outside the authorized sampling plan")
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": task.problem})
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        # transformers 4.x returns a plain id list for tokenize=True; 5.x
        # returns a BatchEncoding (and may yield tensors). The sampling loop
        # concatenates ids, so normalize once here.
        if hasattr(prompt, "keys") and "input_ids" in prompt:
            prompt = prompt["input_ids"]
        if hasattr(prompt, "tolist"):
            prompt = prompt.tolist()
        if prompt and isinstance(prompt[0], (list, tuple)):
            if len(prompt) != 1:
                raise ValueError("chat template must produce exactly one prompt")
            prompt = prompt[0]
        prompt = [int(token) for token in prompt]
        if not prompt:
            raise ValueError("chat template produced an empty context")
        seed_material = json.dumps(
            [self.plan.seed, self.plan.round_id, task.task_id, index]
        ).encode()
        seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big") % (2**63)
        with self.lock:
            turn = self._sample(prompt, seed)
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        answer = self.tokenizer.decode(turn.response_token_ids, skip_special_tokens=True)
        return AgentResponse(
            answer=answer,
            raw_output=answer,
            request_messages=messages,
            token_usage={
                "prompt_tokens": len(prompt),
                "completion_tokens": len(turn.response_token_ids),
            },
            metadata={
                "hebe_training": {
                    "tokens_native": True,
                    "trajectory_complete": True,
                    "termination_reason": "eos"
                    if turn.response_token_ids[-1] in eos_ids
                    else "token_budget",
                    "round_id": self.plan.round_id,
                    "policy": asdict(self.checkpoint.policy),
                    "sampling_plan": asdict(self.plan),
                    "turns": [asdict(turn)],
                }
            },
        )

    def _sample(self, prompt: list[int], seed: int) -> TokenTurn:
        import torch

        generator = torch.Generator(device=self.model.device).manual_seed(seed)
        response, probabilities = [], []
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        device = self.model.device
        with torch.inference_mode():
            # Incremental decoding with the KV cache: each step forwards only
            # the new token. The sampled logits sequence is identical to the
            # full-recompute loop, so seeds, temperatures and outputs match
            # within floating-point kernel differences - only the quadratic recompute is gone.
            input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1]
            for _ in range(self.plan.max_new_tokens):
                log_probs = torch.log_softmax(logits.float() / self.plan.temperature, dim=-1)
                token = int(torch.multinomial(log_probs.exp(), 1, generator=generator).item())
                response.append(token)
                probabilities.append(float(log_probs[token].item()))
                if token in eos_ids:
                    break
                input_ids = torch.tensor([[token]], dtype=torch.long, device=device)
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((1, 1), dtype=torch.long, device=device)],
                    dim=1,
                )
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                logits = out.logits[0, -1]
        return TokenTurn(tuple(prompt), tuple(response), (1,) * len(response), tuple(probabilities))

    def teardown(self) -> None:
        self.model = None
        self.tokenizer = None

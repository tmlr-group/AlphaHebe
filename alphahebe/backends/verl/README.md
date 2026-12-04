# verl training backend

Hebe submits bounded training requests to the pinned native verl runtime. Diana
supplies sampled trajectories and evaluation; the selected native trainer owns
parameter updates. Importing a directory below does not start a trainer.

| Responsibility | Start here |
| --- | --- |
| Launch, cancel and verify a training job | [runtime/jobs.py](runtime/jobs.py), [job worker](runtime/job_worker.py), [runtime verification](runtime/provenance.py) |
| Update an on-policy model from Diana rollouts | [on_policy/grpo.py](on_policy/grpo.py), [Diana task runner](on_policy/grpo_runner.py), [trainer](on_policy/trainer.py) |
| Select native CoDaPO, OPD or RewardFlow training behavior | [on_policy/codapo.py](on_policy/codapo.py), [OPD](on_policy/opd.py), [RewardFlow](on_policy/rewardflow.py) |
| Use HF generation for an architecture unsupported by vLLM | [on_policy/hf_training.py](on_policy/hf_training.py), [task runner](on_policy/hf_task_runner.py), [HF rollout worker](rollouts/hf_rollout_worker.py) |
| Train on frozen SFT or preference data | [offline/off_policy.py](offline/off_policy.py), [SFT request](offline/sft.py), [DPO](offline/dpo.py), [reference preparation](offline/prepare_dpo_reference.py) |
| Assemble sampled token rows or publish rollout weights | [rollouts/diana_collector.py](rollouts/diana_collector.py), [tensor adapter](rollouts/rollout_tensors.py), [metrics](rollouts/metrics.py), [publication](rollouts/publication.py) |
| Export full weights or LoRA checkpoints | [checkpoints/](checkpoints/) |
| Select explicit Qwen precision or router-replay engine plugins | [engines/](engines/) |
| Compose native training recipes | [configs/](configs/) |

`hf_training.py` runs native PPO/GRPO with an HF generation worker. Frozen-data
SFT and DPO enter through `offline/`. Checkpoint format bindings remain separate
from both training routes.

`pin.json` stays at this package root. The canonical Hydra configuration package
is `alphahebe.backends.verl.configs`. `_internal/` contains shared token-row and
router-evidence primitives; callers should use the public adapters above.

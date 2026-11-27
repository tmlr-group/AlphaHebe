# Self-HPO method

Self-HPO composes Hebe model artifacts, sampling/training contracts and durable
history. Callers explicitly supply a trusted proposer, sampler and trainer:

```python
from alphahebe.optimization.methods.model.self_hpo import SelfHPOOptimizer, SelfHPORunner
```

`optimizer.py` binds checkpoints and tasks, validates native sampling batches,
proposes H-step harness candidates and verifies P-step training results.
`rounds.py` reserves execution, persists H/P state, retains hard training tasks
and carries the next policy/harness forward. `runtime.py::read_training_batches`
reads the completed training observations from the original result and receipt.
The [Diana sampler adapter](../../../../integrations/diana/training/self_hpo.py)
uses `DianaTrainingSampler.sample` only within that provider's capabilities.

```text
prepare inputs and verify sampling
  -> sample parent harness -> propose candidate -> sample candidate -> select
  -> train selected harness -> verify ModelTrainingResult
  -> read recorded training batches -> observe hard tasks -> commit state
  -> carry checkpoint, selected harness and hard tasks to the next round
```

The trainer implements the existing `ModelTrainer.train/public_identity` ports;
it needs no additional `training_batches` method. The evidence reader checks
receipt/result/trainer identity, file digests, sampling plans and the policy
chain. It currently accepts completed GRPO/v2 receipts. Missing evidence is an
error: it does not resample or substitute H-step data for training observations.

Each H-step proposes one candidate. The P-step fixes the selected harness and
uses multiple trajectories of the same task for GRPO. Group-level RL across
candidate harnesses is not implemented. This is an interface/support statement,
not proof that a particular deployment completes training.

The existing OpenCode checkpoint sampler admits SFT only, and the live training
adapter rejects SWE sandbox training. OpenCode/SWE GRPO and multi-round native
training are not qualified by method unit tests or a CPU sampling probe.
Use the [model learning guide](../../../../../docs/guides/model_learning.md) and
[compatibility requirements](../../../../../docs/reference/compatibility.md)
before choosing a backend. Historical demonstration scripts are not part of the
distributed examples.

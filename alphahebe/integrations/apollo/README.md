# Apollo integration

[training.project_training_batch](training.py) receives already completed public
`alphaapollo.native_runtime.AgentResult` objects and returns Hebe's existing
`TrainingBatch`. Apollo owns agent/environment execution and native token capture;
the caller supplies training scores. The adapter creates no sampler, trainer,
campaign, reward rule or task configuration. Training execution stays in the
[backends](../../backends/README.md), using the existing shared verl tensor assembly.

Install the separately selected Apollo provider when explicitly using the adapter.
Importing this directory or `training` does not load Apollo, Diana, torch, Ray or
verl. Projection checks Apollo native-runtime API version 1. That version checks
the public contract, not an exact package/source identity; retain the selected
provider revision and package digest with the calling run.

```python
from alphahebe.integrations.apollo.training import project_training_batch

batch = project_training_batch(
    plan,
    {("task-1", 0): result_0, ("task-1", 1): result_1},
    scores={("task-1", 0): (0.0, False), ("task-1", 1): (1.0, True)},
    expected_provenance=loaded_policy_provenance,
    algorithm="grpo",
)
```

Here `plan` is a `SamplingPlan` for `task-1` with two samples. Each result's task
ID and every generation's sample ID must match its explicit dictionary key.
Request/response identities must agree and request IDs cannot be reused across
the population. Supply every requested task/sample exactly once, including
valid wrong answers. Scores are `(reward, success)`; raw environment rewards,
observations and arbitrary runtime metadata are not substituted for training scores.

The caller must select records authorized for training and attest the actually
loaded checkpoint. Core `Provenance.weights_version`, `tokenizer_fingerprint`
and `chat_template_fingerprint` must equal the plan's three policy content
digests. A mutable model name or training-step counter is insufficient. Every
response must retain that complete provenance, native token IDs and the requested
temperature/token limit. The adapter checks supplied records; it cannot prove
that a remote producer truthfully declared its weights, seed or independent
sample execution. Retain those producer-side receipts separately.

This input supports complete environment-terminal trajectories without truncated
generations. Runtime-interrupted episodes and text-only transcript exports are
rejected. Tool observations remain in native prompt tokens; only actual response
tokens receive a training mask. SFT may omit behavior log probabilities; GRPO and
other on-policy consumers require actual aligned native probabilities and complete
groups. No text is re-tokenized and no probabilities are reconstructed.

This is a receiving adapter in the current architecture. The removed
`alpha-native-grpo` entry point, old `on_policy` trainer/collector, task recipes
and historical capture schemas remain retired. It does not restart or migrate
historical training runs. Ordinary text optimization remains independent of Apollo.

## Optional tools for fixed Pi solution evolution

[tools.ApolloPiTools](tools.py) binds an explicitly selected Apollo MCP service in
a separate measured wheel interpreter. The fixed-solution runner grants its public
workspace tools to Pi, uses the shell's declared per-session call and timeout limits and checks its closure
receipt. Task rules and experiment parameters remain in the shell recipes. This
route is selected only by `run_naive.sh` with `HARNESS_BACKEND=apollo_pi`; ordinary
text optimization and trajectory projection do not initialize it.

# Native Apollo training consumer

Hebe owns the native episode collector, rollout admission and retry policy,
response-to-tensor projection, episode rewards, invalid-action penalty, GRPO
grouping, trainer fit loop, worker selection and training configuration.
Apollo owns the injected agent runtime and environment execution. The only
runtime dependency is its versioned `alphaapollo.native_runtime` public port.
Generic artifact schemas come from Core.

This is an optional integration alongside Diana-backed sampling and training.
It does not replace those paths or introduce a second agent loop. Importing
`alphahebe` or this package does not load Apollo, torch, Ray or verl. Explicit
native training requires the controlled Apollo provider and the clean verl
revision declared by `alphahebe.integrations.verl.pin.json`.

`training.run_native_training(config)` validates the training pin and Apollo
runtime API before allocation. Core owns its Hydra launcher, with config path
`pkg://alphahebe.integrations.apollo.on_policy.configs` and default config
`ppo_trainer_sokoban`. The base file is `native_on_policy.yaml`. Existing
`alphaapollo` configuration keys, `AA_*` environment inputs, data wire keys and
reward semantics remain unchanged so existing overrides retain their meaning.

The migrated collector still emits one row per trajectory step, preserves
policy/tokenizer provenance, filters complete GRPO groups, distinguishes task
failures from infrastructure failures and publishes new rollout versions only
after weight synchronization succeeds. Native verl computes advantages and
performs parameter updates. Callers own injected generation backends and worker
pools; Apollo owns each episode wrapper's cleanup.

CPU tests exercise real native runtime objects, real tensor projection and the
pinned verl data containers with the model generation seam controlled locally.
They do not establish CUDA, NCCL or distributed GPU optimization parity.

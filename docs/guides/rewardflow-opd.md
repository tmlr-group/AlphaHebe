> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# RewardFlow and online policy distillation

Both recipes enter through `ModelTrainingRequest` and `VerlTrainingBackend`.
Diana owns task dispatch, native token capture and scoring. The existing Hebe
trainer uses the pinned verl actor and exports a checkpoint after each update.
The accepted engine pin is `1876b06d0a3e4e71e06230be10af14492ca8a75b`.
The verified Diana package was built from `b4bb38f1a13f5d70e1b0c4cd1c89b84527de21a2`.
The port is based on Hebe `5fad194dc4a8cc72c83458dd9bb40ac564b5267c`.

## Configure a run

Copy one of the [RewardFlow](https://example.invalid/private-reference)
or [OPD](https://example.invalid/private-reference) examples.
Supply an installed trainer Python, owned output directory, visible GPUs, verified
checkpoint manifest paths, training benchmark and task IDs. Keep the protected
evaluation in a separate Diana envelope. Run the following commands from the
checkout with a Python environment containing Hebe. The training command starts an
owned CUDA/Ray job in the backend Python specified by the recipe.

```sh
python -m examples.model_opt_methods.run_on_policy /path/to/recipe.json --job-id trial --compose-only
python -m examples.model_opt_methods.run_on_policy /path/to/recipe.json --job-id trial
```

The first command verifies the local request, sampling policy binding and artifact
layout. The native job checks the trainer imports and composes the installed verl
config before starting Ray. RewardFlow uses NetworkX 3.x from the trainer
environment. Personalized PageRank also uses SciPy.

## RewardFlow

Source [Apollo PR #126](https://example.invalid/private-reference)
at `bd6916ce0bca48bb092fedfd821cf65436aa2561`. The port groups complete
trajectories by the dispatch UID, normalizes observations with the environment
context, and propagates from explicit terminal task success. It supports decay,
personalized PageRank and BFS+PPR. Dense differences telescope to the final
potential minus the initial potential. Inactive terminal observations can
complete the graph. The trainer only collates real token-bearing calls.

The default outcome advantage uses the reference Eq. 8 row weighting. Each
retained turn gets the episode's scalar for normalization. The raw Diana
score remains on the last trainable token of the episode. Set
`step_advantage_weight: 0` for terminal-only parity against row-level GRPO.
`advantage_mode` selects mean-only or sample-standard-deviation normalization.
The graph's success signal is the scorer's explicit `correct` boolean, so a
failed episode with reward 0.7 and a successful episode with reward 0.0 are
both representable.

The built-in text sampler provides identity states for single-turn tasks.
For an environment, provide a caller-owned Diana plugin through
`ModelHarnessConfig` with a registered `bind_live_rewardflow` callable. It
receives `client`, `tokenizer`, `plan`, `prompt_length`, `publication` and
`config`, and returns a Diana Agent class named `hebe_training_client`, version
`1`. The agent's existing `hebe_training` capture must attest the native calls,
their behavior logprobs, sample identity and policy publication. Its response
metadata also supplies `hebe_rewardflow`:

- `schema` is `alphahebe.diana-rewardflow.v1`.
- `environment` is `identity`, `alfworld` or `webshop`.
- `turns` is in native call order. Each entry has `token_sha256` from
  `turn_digest(TokenTurn)`, text `observation` and `action`, and a half-open
  `action_span` over sampled response tokens. ALFWorld and WebShop require the
  environment's `is_env_action_valid` boolean. An optional `reward` is the
  finite transition reward. Optional `state_context` may contain
  `inventory_state` or WebShop `available_actions`.
- `terminal_observation` and `terminal_state_context` can carry the final
  environment state.

The job retains the bound graph inputs and both advantage components. The
[Apollo baseline diagnostics](https://example.invalid/private-reference)
remain observable. Pruned, utility or no-op transitions can receive negative
credit via zero fallback. Rejected actions can affect ALFWorld inventory
identity. The matched experiment requires a real environment adapter and a
controlled comparison with the alternative handling and with sparse GRPO.

## OPD

Source [Apollo PR #141](https://example.invalid/private-reference)
at `225ff93e43dfdcb7b7c16bfdc195fc3b8fcfdf45`. The single frozen teacher shares
the actor's `global_pool`. Replicas times tensor parallel size must equal the
visible GPU count. The sample recipe retains the historical two-TP1 topology,
5632 teacher context, 0.25 teacher and 0.4 student memory settings, and FSDP2
CPU offload. Set `use_task_rewards` explicitly for the two matched arms. Teacher
and student must share their attested tokenizer, vocabulary and template.

The teacher sleeps during student rollout, wakes for bounded sampled-token
scoring, then sleeps before the actor update. Hebe validates the causal
targets, leaves the pad rows neutral, and passes the native teacher tensors
to verl's current-policy k1 policy-gradient loss. Task advantages stay in
the existing GRPO path. The training artifacts retain the student and
teacher identities, resolved config, original task scores, teacher tensors
and per-round phase timing.

The [Apollo changes-requested review](https://example.invalid/private-reference)
identified architecture, configuration and evidence gaps. This port uses
Hebe and Diana's existing boundaries, composes the historical resource
settings, checks the single teacher topology, and exercises partial wake,
scoring and cleanup failures, timeouts, cancellation, mixed masks and native
loss composition with CPU workers. [Historical A800 evidence](https://example.invalid/private-reference)
covers self-distillation and a real two-replica teacher. The Hebe CUDA run must
still establish real device placement, phase peak GPU memory, wake/score/sleep
cycles and the F6 task-plus-distillation update on A100.

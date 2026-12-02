# Method interfaces and support boundaries

## Text and source methods

Canonical implementations live under `alphahebe.optimization.methods.text`.
The unified compiler selects `gepa`, `textgrad`, `skillopt`, `meta_harness` or
`aflow`; engineering runs also expose `ahe`, `autosaddler` and `rrsi` through the
shared Train/Validation/Test adapter. ComBEE is an opt-in GEPA reflection
strategy, not another benchmark.
See [configuration and prerequisites](../guides/text-optimization.md).

| Implementation | Main concerns |
| --- | --- |
| `gepa.engine`, `gepa.workflow` | Text search, explicit compute budget, feedback/reflection and durable workflow binding |
| `gepa.reflection.combee`, `controller`, `sampling` | Feedback duplication/sharding, Map/Reduce and adaptive batch control |
| `textgrad.optimizer`, `steps` | Official differentiable-text feedback bridge and bounded method steps |
| `skillopt.optimizer`, `recipe`, `steps` | Official skill/text optimization binding and admitted settings |
| `meta_harness.optimizer`, `contracts`, `archive` | Source mutation, artifact admission and search archive |
| `aflow.optimizer`, `contracts`, `upstream` | Mutable workflow paths, upstream identity and supported recovery |
| `integrations.diana.optimization.engineering` | Bounded engineering proposal, matched reruns and frozen selection for GEPA, AHE, AutoSaddler and RRSI prompt adaptations |

Task wrappers do not establish official method parity or scientific gains. Keep
the upstream revision, seed, task population, exact options and budget with each
reported comparison. Resume and artifact support are method-specific.

### Direct method parameters

The table below describes Python method entrypoints. A unified recipe may supply
different explicit values: for example, `search.iterations` is compiled to method
steps/rounds. Do not copy a Python default over a resolved experiment setting.

| Entry | Required caller bindings | Principal optional parameters |
| --- | --- | --- |
| [GEPA `optimize_text`](../../alphahebe/optimization/methods/text/gepa/engine.py) | `seed_text`, `trainset`, `valset`, `task_llm`, `reflection_llm`, `score_fn` | `budget`, `steps=4`, `batch_size=3`, `optimizer_config`, `run_identity`; explicit proposal admission/reconciliation options |
| [TextGrad `optimize_text`](../../alphahebe/optimization/methods/text/textgrad/optimizer.py) | Same text/data/model/scorer bindings | `budget`, `steps=4`, `batch_size=3`, `role_description`, `optimizer_config`, `run_identity` |
| [SkillOpt `optimize_text`](../../alphahebe/optimization/methods/text/skillopt/optimizer.py) | Same text/data/model/scorer bindings | `budget`, `steps=4`, `batch_size=3`, `optimizer_config`, `run_identity`, optional proposal-scope lifecycle |
| [Meta-Harness `MetaHarnessOptimizer`](../../alphahebe/optimization/methods/text/meta_harness/optimizer.py) | `artifact_adapter`, `proposer`, `objective` | `iterations=1`, `journal`, `feedback`, `candidate_check`; unscored-baseline and rejected-proposal retries are explicit opt-ins |
| [AFlow `AFlowWorkflowOptimizer`](../../alphahebe/optimization/methods/text/aflow/optimizer.py) | `artifact_adapter`, `aflow_root`, `optimizer_llm`, `workspace` | `rounds=8`, `sample=4`, `validation_rounds=1`, `check_convergence=False`, `proposal_attempt_limit=10`, `journal`, `source_digest`, `execution_mode="reference"` |

For SkillOpt, set `optimizer_config={"execution_mode": "steps"}` to select
component steps; the default is `"reference"`. Component steps require a nonempty
`valset` and do not support resume. `execution_mode` is not a direct keyword.
Reference mode also accepts `num_epochs`, `use_slow_update`,
`slow_update_samples`, `slow_update_gate_with_selection` and `use_meta_skill`.
Engineering launchers set three epochs, six samples per slow review, selection
gating and cross-epoch optimizer memory.

Text optimization uses `ComputeBudget`; source/workflow search uses its bound
trial/evaluation contracts. The direct text APIs can admit data batches that the
current single-problem Diana CLI bridge does not. A direct method signature is
not permission to change that bridge's task population or resume behavior.

### GEPA and ComBEE engine options

In a unified recipe these live under `optimizer.engine`. The current validator
owns supported combinations; the workflow owns call journals and excludes a
second `run_dir`/`resume` authority and parallel evaluation.

| Option | Default / meaning |
| --- | --- |
| `candidate_selection_strategy` | `pareto`; selection within the admitted search |
| `reflection_minibatch_size` | `1` in the compiler's option reference |
| `reflection_strategy` | `standard`; choose `combee` explicitly for Map/Reduce |
| `cache_evaluation` | `False`; cached measurements must preserve their identity |
| `combee.duplication_factor` | `2`; feedback duplication/sharding |
| `combee.batch_reflection` | `True`; use the admitted batch reflection interface |
| `combee.require_concurrent_transport` | `False`; when true the transport must actually support concurrency |
| `combee.map_prompt_template`, `aggregation_prompt_template` | Optional explicit templates, part of the run identity |
| `combee.retry.cache_completed_calls`, `restore_rng_on_failure` | Both `True`; preserve completed calls and deterministic retry bookkeeping |
| `combee.batch_controller` | Optional adaptive control configuration; not enabled merely by choosing ComBEE |

The reflection transport separately owns `model`, `base_url`, `api_key_env`,
`temperature`, `max_tokens`, `request_timeout_s`, `max_concurrency`, reasoning
controls and retry policy. See its
[constructor and validation](../../alphahebe/integrations/providers/openai.py).
An output cap does not ensure a final answer; missing/truncated output must follow
the selected method's failure/retry contract rather than become a valid proposal.

## Model methods

Canonical algorithm/data contracts live under
`alphahebe.optimization.methods.model`:

| Owner | Interface concern |
| --- | --- |
| `sft.selection`, `sft.token_dataset` | Authorized sample selection and token-supervision data |
| `grpo.advantages`, `grpo.evidence` | Group-relative advantage and rollout-evidence requirements |
| `dpo.objective`, `dpo.data` | Pairwise objective and preference-data semantics |
| `codapo.weighting` | Token credit weighting for the selected on-policy update |
| `rewardflow.config`, `trajectory`, `propagation`, `advantage` | State/trajectory reward propagation and advantage construction |
| `opd.config` | Explicit on-policy distillation settings |
| `self_hpo.optimizer`, `runtime`, `rounds` | Harness/diagnosis/update phase composition and runtime adapters |

Training execution belongs to the selected backend. Not every model method has a
generic unified CLI route or interchangeable sample contract. See
[model learning](../guides/model_learning.md), backend configuration resources
and the [Self-HPO package contract](../../alphahebe/optimization/methods/model/self_hpo/README.md).

Runtime skills express admissible decision procedures, not new algorithm APIs.
Changing their bytes changes the instruction identity used in subsequent runs.

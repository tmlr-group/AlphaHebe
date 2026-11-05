# In-process improvement service

Use `alphahebe.improvement_service.api` and require
`IMPROVEMENT_SERVICE_API_VERSION == 1` before selecting an operation. This port
adds no job state, executor, trainer or automatic continuation. Each exported
operation is the exact callable or class of its existing owner, with the same
signature, return values and exceptions. Importing the port and querying a
configuration resource do not import optional training or business providers.
Selecting an optional operation requires that operation's validated profile.

```python
from alphahebe.improvement_service import api

if api.IMPROVEMENT_SERVICE_API_VERSION != 1:
    raise RuntimeError("Unsupported Hebe improvement service")

repository = api.RunRepository("./history")
history = api.RunHistory(repository)
```

Application callers can use these stable names:

| Operation | Contract |
| --- | --- |
| `run_off_policy(config)` | Existing normalized, provenance-checked offline SFT/DPO entry |
| `run_hf_training(config)` | Existing HF rollout training entry |
| `run_native_training(config)` | Explicit optional Apollo-native training entry, independent of Diana capture |
| `run_pretraining(*, extra_args_provider, program_start_time=None)` | Existing Megatron entry; caller supplies CLI selectors |
| `prepare_reference_cache(...)` | Existing frozen DPO reference-cache creation signature |
| `get_checkpoint_converter(name)` | Existing named/custom converter registry and export contracts |
| `decoder_weights_parity(...)`, `causal_mlp_logit_parity(...)` | Existing checkpoint parity operations and skip/refusal semantics |
| `load_pipeline_config(path)`, `run_pipeline(config, *, session=None)` | Existing recipe validation and fixed composition |
| `NumericJobs(repository, root)` | Existing durable standalone numeric submission/read/reconcile/cancel/result owner |
| `NumericImprovementJobs(jobs, optimizer, ...)` | Existing numeric capability projection over those same jobs |
| `run_numeric_campaign(...)` | Existing bounded adaptive composition over actual job receipts |
| `RunRepository`, `RunHistory`, `inspect_run`, `export_artifact` | Existing authoritative history and artifact operations |
| `materialize_version`, `restore_version`, `fork_version` | Existing verified artifact restoration; not optimizer continuation |
| `optimize_diana_file`, `replay_diana_execution` | Explicit optional Diana integration operations |
| `DianaEvaluationEnvelope`, `DianaModelEvaluator` | Existing Diana evaluation types for current application callers |

`training_config_resource("off_policy")` and `training_config_resource("hf")`
return `pkg://alphahebe.backends.verl.configs`.
`training_config_resource("native")` returns
`pkg://alphahebe.integrations.apollo.on_policy.configs`.
The application retains its default recipe, argument parsing and documented
legacy recipe aliases. The resource query does not authorize a job or verify
native dependencies. Unsupported profiles raise an error; they never select a
fallback trainer. API-1 backend operations remain under their canonical owners;
0.2 removes old Python modules and requires coordinated application artifacts.

`NumericJobs.status` only reads its existing record. `reconcile` can mark lost
ownership as uncertain and never dispatches another worker. `cancel` records
intent for the original worker; it is not cleanup confirmation. `result`
requires the original completed receipt and verifies its retained bytes. The
capability catalog belongs to `NumericImprovementJobs`, so the facade cannot
invent training capabilities. Reopening a repository preserves the same job
identity and current lifecycle sequence. No training-continuation operation is
exported; the existing training/pipeline refusal remains in force.

For the numeric capability, `seed` controls reproducibility and
`configuration.timeout_seconds` is the actual deadline for the whole owned job:
pipeline startup, optimizer model/tool rounds, search executions, independent
repeat and publication measurements. These are execution controls, not objective
variables. The individual target measurement has a separate 30-second timeout.
The capability reports the bound optimizer's session and request timeout ceilings;
they are not duration estimates, required minima or selected job deadlines. A
shorter job deadline can terminate that optimizer before either ceiling is reached.
The plan must declare `budget.wall_seconds >= configuration.timeout_seconds`, but
changing that budget field alone does not change the job deadline. The generic
campaign's wall-clock budget remains advisory; its existing count limits and the
numeric worker's explicit deadline retain their separate enforcement.

This API does not imply installed-combination or GPU acceptance. Numerical
quality, real fixed/adaptive behavior and native execution retain their own
explicit profile evidence and limits.

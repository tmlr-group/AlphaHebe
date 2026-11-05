# Examples and declared execution profiles

Examples are source-distributed applications. Install a matching wheel profile
first, then run a copied example outside the repository when qualifying installed
behavior. Do not infer package resources from the original source checkout.

| Entry | Scope |
| --- | --- |
| `offline_source.py` | Existing deterministic source mutation walkthrough |
| `pipelines/numeric.yaml`, `pipelines/numeric_demo.py` | Numeric fixed-recipe composition; the demo binding does not itself call a model |
| `improver_contract_walkthrough.py`, `improver_agent_fixture.py` | Constructed decisions/job outcomes for protocol examples, not real adaptive acceptance |
| `improver_agent_live.py` | Actual optional Pi/Podman model transport with a fixture job store; not the real numeric job adapter |
| `pipelines/pi-native-program.yaml`, `pipelines/pi-source-program.yaml` | Optional Diana/Pi native execution with separately authorized source/protected boundaries |
| `model_learning/` | Explicit model/backend experiments, not a new CPU/MPS training capability |
| `methods_demo.py`, `harness_optimization/` | Selected method/native application examples with their own dependencies |

The actual issue-69 standalone numeric profile uses
`improvement_service.api.NumericJobs` or `run_numeric_campaign`, with canonical
`workflows.numeric` factories and one durable `RunRepository`. The adaptive entry
uses the actual decision runtime and original worker receipts; fixture examples
remain labeled as fixtures. [The service contract](../docs/improvement-service.md)
lists the public operations; [the ledger](../docs/development/issue-69-baseline.md)
binds real executed profiles and pending final-combination gates.

Keep baseline presets unchanged under [configs/baselines](../configs/baselines).
Every real profile must name model/backend/SDK identities, explicit endpoints,
request/tool/measurement/time bounds and cleanup owner before execution. Failed
attempts are retained; a different model or corrected candidate requires a new
explicitly frozen profile. The selected acceptance profiles must not download models, grant source access
or substitute mocked results for a required real provider run. Inspect each
older example's explicit prerequisites before running it.

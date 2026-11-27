# Examples and execution requirements

Examples are thin source-distributed clients of the installed public APIs.
Install the selected wheel profile before running a module from this directory's
parent. Copy the exact examples alongside tests for installed qualification;
never use a sibling product checkout as an import provider.

| Directory | Entry points and scope |
| --- | --- |
| `method_templates/` | Unified method/mode templates for the baseline CLI |
| `comparison_recipes/` | Earlier arm presets and their pinned experiment fixtures |
| `basic/` | `offline_source.py` and `measurement_contract_walkthrough.py`: deterministic source/measurement contracts |
| `text_opt_methods/` | `methods_demo.py`, prompt-search configuration and `harness_optimization/` recipes; optional algorithm dependencies are explicit |
| `model_opt_methods/` | Existing SFT/GRPO sampling, selection and lifecycle clients; `diagnostics/` owns logprob tools and `megatron/` owns example architecture/converter plugins |
| `workflows/fixed/` | Numeric, classification, model and native/source recipes with their small local inputs |
| `workflows/` | Improvement contract and scripted agent walkthroughs; `fixtures.py` owns their clearly labeled stand-ins |
| `integrations/` | Optional Diana, Pi, source, benchmark and native-harness clients and small associated inputs |
| `validation/evox_native/` | Developer CLI tools for EvoX provider, SQL identity and diagnostic checks; these are executable tools rather than pytest cases |

For example, `python -m examples.workflows.improver_agent_fixture` exercises
constructed decisions and job outcomes. It does not qualify adaptive model
execution. `improver_agent_live` uses a live decision provider with a fixture job
store and also does not establish real numeric optimization.

The [improver](workflows/improver_agent_live.py) and
[source-service](integrations/service_source_smoke.py) examples keep their
dedicated runtime helpers beside their entry points. These helpers are included
with the source examples.

Actual numeric composition uses `improvement_service.api.NumericJobs` or
`run_numeric_campaign`, canonical `workflows.numeric.objective` factories, and one durable
`RunRepository`. The [service guide](../docs/guides/improvement-service.md) describes
these operations. [Method templates](method_templates/) and
[comparison recipes](comparison_recipes/) own the source configuration examples;
[test profiles](../tests/profiles/README.md) own acceptance prerequisites and opt-ins.

The [migration map](../docs/migrations/repository-layout.json) lists every moved
entry. Current commands and imports use the new locations. Historical receipts
continue to name the exact old paths and revisions they measured. A real profile
must admit model/backend/SDK identities, endpoints, request/tool/measurement/time
bounds and cleanup owners before execution; it must not silently download models
or substitute fixture results.

# Baseline route inventory

This is an engineering capability inventory, not a runtime certification. All new
routes remain experimental until the real-target checks in #81 pass; #80 owns
single-problem effect evidence. Linux and NVIDIA tests are excluded on this Mac.

| Method | Mode | Target/artifact | Execution owner | Remaining qualification |
| --- | --- | --- | --- | --- |
| none | baseline | Existing Diana harness/config | baseline runner | Target-specific runtime/assets |
| GEPA | optimization | Pi, DeepSeek, OpenCode / prompt | native GEPA + Diana controller | Real target closure |
| Meta-Harness | optimization | Pi, DeepSeek / one source entrypoint | native source search | Real target closure; OpenCode source unsupported |
| TextGrad | optimization | Diana target / one prompt, one search problem | native TextGrad graph + Diana controller | Real target closure; no resume |
| SkillOpt | optimization | Diana target / one prompt, one search problem | native ReflACT + Diana controller | Real target closure; no resume |
| AFlow | optimization | Diana configuration / bounded selectors | official AFlow + Diana controller | Trusted upstream source and real closure |
| agent_driven | agent | Existing pipeline recipe capabilities | existing fixed pipeline | Existing adapter constraints apply |
| SFT / GRPO / CoDaPO | training | Existing model/data/harness contracts | existing baseline training runner | GPU excluded; existing evidence remains revision-bound |
| DPO | training | Explicit paired parquet + reference cache | existing verl off-policy entry | #54 runtime/checkpoint acceptance; GPU excluded |

`validate` resolves the actual consumer contract. Unsupported supplied controls fail
rather than being reported as supported. See [migration and budget units](baseline-migration.md).

Unified native optimization preflights Pi and DeepSeek target configuration through
Diana's public validator before creating run records or reserving budgets.
OpenCode remains experimental: its provider has no equivalent public strict
configuration validator, so unknown-field rejection before side effects is still
unqualified. Its inclusion above does not claim that requirement is complete.

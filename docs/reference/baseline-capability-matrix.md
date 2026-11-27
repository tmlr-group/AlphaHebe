# Baseline route inventory

This is an engineering capability inventory, not general runtime certification.
Bounded native Pi loops on this Mac qualify the selected engineering paths; other
targets/assets need their own evidence. #80 owns single-problem effect evidence.
Linux and NVIDIA tests are excluded on this Mac.

| Method | Mode | Target/artifact | Execution owner | Remaining qualification |
| --- | --- | --- | --- | --- |
| none | baseline | Existing Diana harness/config | baseline runner | Target-specific runtime/assets |
| GEPA | optimization | Pi, DeepSeek, OpenCode / prompt | native GEPA + Diana controller | Verified Mac engineering loops on Pi, OpenCode and DeepSeek (#123); ALE effects and other assets require separate evidence |
| Meta-Harness | optimization | Pi, DeepSeek / one source entrypoint | native source search | Native Pi Mac loop; OpenCode source unsupported |
| TextGrad | optimization | Diana target / one prompt, one search problem | native TextGrad graph + Diana controller | Native Pi Mac loop; no resume |
| SkillOpt | optimization | Diana target / one prompt, one search problem | native ReflACT + Diana controller | Native Pi Mac loop; no resume |
| AFlow | optimization | Diana configuration / bounded selectors | official AFlow + Diana controller | Pinned official source and native Pi Mac loop |
| agent_driven | agent | Existing pipeline recipe capabilities | existing fixed pipeline | Existing adapter constraints apply |
| SFT / GRPO / CoDaPO | training | Existing model/data/harness contracts | existing baseline training runner | GPU excluded; existing evidence remains revision-bound |
| DPO | training | Explicit paired parquet + reference cache; no target harness | existing verl off-policy entry | CPU reference-logprob preparation and validate path verified (#123); pinned verl training requires an accelerator; #54's separate Metal/HF handoff remains accepted; GPU excluded |

`validate` resolves the actual consumer contract. Unsupported supplied controls fail
rather than being reported as supported. See [migration and budget units](../guides/baseline-migration.md).

Unified native optimization preflights Pi, DeepSeek and OpenCode through their
public provider contracts before creating run records or reserving budgets.
OpenCode's strict configuration acceptance is separate from host/container
installation qualification; its source-edit surface remains unsupported.
See [migration and budget units](../guides/baseline-migration.md) and the bounded smoke
configurations in `tests/fixtures/legacy_examples/method_templates/`.

# Explicit shared runtime presets

AHC008 verification exposed a compatibility gap after adopting the canonical
package layout: the previous resolver and JSON reflection policy had not landed
in main. This adapter restores that opt-in policy without replacing the Core CLI,
weakening provenance or changing protected evaluation. Refs Hebe #125, Diana #233.

An optimizer JSON recipe may declare `runtime_preset` as a recipe-relative JSON
file. `load_optimizer_config` resolves that file and `run_file` uses the same
resolver. Resolved policy and digest become part of the frozen configuration.
Absent this declaration, existing recipes keep their settings.

```json
{
  "schema": "alphahebe.runtime-preset.v1",
  "model": "qwen3.8-27b-fp8",
  "pi_version": "0.85.1",
  "context_window": 262144,
  "output_budget": "remaining_context",
  "reasoning": "xhigh",
  "sampling": {"temperature": 0, "top_p": 1, "seed": 7},
  "compaction": {"enabled": true, "reserve_tokens": 32144, "keep_recent_tokens": 20000},
  "transient_retries": 3,
  "solver_final_response_retries": 1
}
```

This is a policy fragment, not a complete benchmark recipe. The solver must be
native Pi with matching Diana image/resources and explicit `max_turns`. GEPA uses
stateless JSON reflection (`reflection_strategy: json_prompt` together with
`response_format: json_object`). Meta-Harness uses its existing Pi proposer and
native context/history management. The policy resolves into role-owned contracts,
not a second runtime engine. Overlapping role settings are rejected rather than
silently overridden. The compaction reserve is not a thinking-token cap.

Blank model endpoints must be explicitly bound. A programmatic entry may use:

```python
from pathlib import Path
from alphahebe.integrations.diana.optimize import run_file

run_file(
    Path("experiment.json"), Path("new-output"),
    solver_api_base="http://container-reachable-service/v1",
    reflection_base_url="http://host-reachable-service/v1",
)
```

Use `proposer_base_url` instead for Meta-Harness. Binding refuses an already
populated field. The Core CLI is not duplicated; a caller may alternatively put
concrete endpoints in the raw recipe, retaining the recipe-relative preset file
reference, and use the existing CLI normally. A fully resolved in-memory config
goes to `run`, not back through the recipe-file loader.

## Bounds and failures

`request_timeout_s: null` and `budget.wall_time_s: null` mean no such time cap.
Finite outer deadlines still propagate and stop trickling peers through the
existing owned-process HTTP boundary; the transport does not revert to direct
unowned SDK requests. Call/trial budgets remain enforced.

`max_attempts_per_round` bounds truncation retries. Fixed-output mode declares a
retry cap; remaining-context mode recomputes capacity on each request. Transient
retries have a separate bounded count, with physical attempts recorded.
Malformed/refused/empty proposals are `no_proposal`, never valid partial prompts.
Infrastructure failures still propagate, not as measured zeros or success.

JSON parsing rejects duplicate/extra keys and requires one nonempty `prompt`.
Native reflection rendering, feedback and semantic proposal opportunities remain
GEPA-owned. Standard and ComBEE paths retain their behavior; JSON mode rejects an
unused ComBEE policy. No prompts are silently truncated to fit.

Promotion remains independent and protected. Changed preset/provider/executable
or source identities require a new run or supported explicit continuation, not
relabeling old evidence. An invalid proposal can consume one authorized round
without completing a new-candidate end-to-end acceptance.

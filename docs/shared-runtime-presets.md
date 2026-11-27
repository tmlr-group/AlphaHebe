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
  "pi_version": "1.5.0",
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
from alphahebe.integrations.diana.optimization.optimize import run_file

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

## Pi source-candidate activation

The Meta-Harness source proposer receives the hook contract for its target.
For Pi this means returning `systemPrompt` from `before_agent_start`, not
assigning it on the `session_start` event.

Native Podman and process Pi candidates for the official ALE public evaluation have a
preflight before scoring. Hebe loads parent and candidate in the same pinned
image or process runtime, using a fresh synthetic task and a loopback mock provider instead of the
serving endpoint. The fixture exercises initial instructions, tool definitions
and successful/failing shell results. Identical model-visible requests yield an
unscored rejection with a reason for the next round. A probe failure is not a
score. No private evaluator data or model credentials go to the probe. Passing
only means the fixture saw an effect; it does not prove improvement.

## Text-only prompt mutation for Pi and OpenCode

For either harness, set `artifact.kind: source` and bind
`artifact.source.workspace` to a clean standalone Git workspace containing
one tracked UTF-8 `.txt` file (for example `solver.txt`); set
`artifact.source.entrypoint` to that file. The existing Meta-Harness file
proposal carries only the replacement text. Do not also set `artifact.prompt`.
The text is limited to 64 KiB; an empty file contributes no extra guidance.
Structured-chat and Pi proposers validate this slot as UTF-8 text rather than
JavaScript/TypeScript. Invalid text is rejected without candidate scoring, and
the next proposal receives that failure. JS/TS candidates retain their syntax checks.

Hebe retains both artifact versions and packages the text as a fixed
`before_agent_start` extension for Pi or as native primary-agent Markdown for
OpenCode. Pi appends guidance; OpenCode selects the bundled primary agent
prompt rather than appending through a plugin. An empty slot keeps the
runtime's default prompt. Text is data, not executable code. Candidates
cannot change dependencies, tool grants, serving, or scoring.

Hebe registers the packaged harness through Diana's existing external
`AgentRegistry` port. The registered adapter loads only the digest-bound
package and delegates native execution; the pinned Diana runtime retains its
public-task projection, trajectory collection and independent scoring.
OpenCode still rejects executable source proposals. No Diana changes or
pin update are needed.

The text route checks the solver's actual system messages against a mock
provider before scoring; formatting-only edits that normalize to the same
prompt are unscored rejections fed to the next round. A failed probe is an
execution error, not evidence of a no-op. The supported paths use Pi Podman/process
or a fresh OpenCode host CLI session.
Instruction messages may use either the `system` or `developer` role. Process
probes ignore only the generated work-directory suffix, retaining guidance changes.

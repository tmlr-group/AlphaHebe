# Pi 1.5.0 full harness edit scope

The complete candidate directory is mutable. Keep `harness.json` with schema
`diana.pi-harness-bundle.v1`, `extension`, `system_prompt`, `system_prompt_mode`
(`append` or `replace`), and optional `pi_overrides`. Return the complete bundle
as the proposal's files, including unchanged inherited helpers. Files may be
added or removed. Imports of candidate-local modules are allowed.

The extension exports `default function (pi) { ... }`. Supported Pi capabilities
include:

- `pi.on("before_agent_start", (event, ctx) => ({systemPrompt: ...}))` replaces
  the complete system prompt for the episode.
- `pi.on("context", (event, ctx) => ({messages: ...}))` transforms model context;
  preserve real tool-call/result pairs and provider-required reasoning fields.
- `pi.on("tool_call", (event, ctx) => ({block: true, reason: ...}))` can prevent
  a tool call. `pi.on("tool_result", ...)` can transform its visible result.
- `pi.registerTool({name, label, description, parameters, execute})` adds a tool;
  use the installed SDK's JSON-schema TypeBox types and actual execute signature.
  `pi.setActiveTools(names)` selects tools. All admitted invocations retain the
  external tool-call budget, including custom tools.
- `pi.on("turn_end", ...)` and
  `pi.sendUserMessage(text, {deliverAs: "followUp"})` implement bounded stages.
- `ctx.compact({customInstructions: ...})` requests native compaction;
  `session_before_compact` may provide the SDK's documented custom compaction
  result. It shares the selected model and request budget.

To change Pi implementation modules, add candidate-local JavaScript and map
installed module names in `pi_overrides`, for example
`{"@earendil-works/pi-agent-core/dist/agent-loop.js": "pi/agent-loop.mjs"}`.
The runtime loads candidate bytes at the original module URL, retaining SDK-relative
imports. Only existing `dist` JavaScript modules in `pi-coding-agent`,
`pi-agent-core`, or `pi-ai` are valid targets. Do not edit shared installations.
Extra modules may be imported from the candidate directory using absolute paths.

The model, Pi version, datasets, evaluator, public/private separation, resource
ledger, hard limits and host transport remain fixed. Code must allocate work
within those limits, not bypass accounting. Do not embed task answers, identifiers
or private evidence. One candidate still tests one falsifiable mechanism, which
may require coordinated edits across files.

# Pi runtime and role boundaries

`session.py` owns an isolated subprocess lifecycle and bridges only explicitly
granted controller tools. `bridge.mjs` runs the **real Pi coding-agent SDK** loop;
it does not call a monolithic GEPA optimizer or imitate Pi with an LLM request.
The supplied method and diagnosis Skills are fully inlined into the controlled
system prompt. Their exact content hashes, active tools, resolved model, finalized
messages and usage are recorded. No ambient skills, extensions, project files,
settings or saved conversation are discovered.

Install Node.js >=22.19 and the exact SDK dependency in this directory:

```sh
pnpm install --frozen-lockfile --ignore-scripts
```

For a wheel installation, copy the packaged `package.json` and `pnpm-lock.yaml`
to a dedicated writable runtime directory and run the same command there. Pass
`PiOptimizerConfig(sdk_path=...)` the resulting
`node_modules/@earendil-works/pi-coding-agent` directory. Python import and unit
tests do not require Node or the SDK. No global npm installation is needed.

Configure an explicit provider/model and exactly one credential source:

- `api_key_env`: the name of an existing environment variable. Only its value is
  injected into the SDK subprocess; the invoking process's other credentials are
  not inherited. `base_url` plus `api` can select a compatible custom endpoint.
- `codex_auth_file`: an explicitly authorized Codex auth file, only for the builtin
  `openai-codex` provider. The adapter reads its access token and requires its JWT
  expiry to cover the whole session deadline plus Pi's five-minute refresh margin.
  An access-only, read-only OAuth credential store refuses refresh and mutation.
  It never copies/uses a refresh token,
  refreshes the login, or writes the user's credential store. Expired credentials
  fail before starting the model. Builtin Pi model IDs must exist in the pinned
  catalog; there is no silent model substitution.

`max_tokens` and `context_window` overrides are supported only for custom
compatible endpoints, defaulting there to 16,384 and 128,000. Explicit overrides
for builtin providers are rejected: the pinned Codex transport does not transmit
an output-token cap. Builtin provider limits remain those of the SDK/service;
the adapter's wall-clock timeout still applies.

The tool allowlist is checked against Pi's **actual** active tools before the
first model request. Builtin shell/filesystem tools cannot be granted through this
adapter. This is an agent capability boundary, not an OS sandbox for compromised
SDK code. Model transport still requires network access. Candidate execution needs
the evaluator's independent isolation, not this subprocess working directory.

Controller callbacks execute synchronously and must enforce their own execution
deadlines. A session timeout kills the Pi process group but does not pretend a
Python callback was safely cancelled. Tool-call events are delivered to the
journal callback before controller side effects. Any exception aborts the session;
the caller must use its durable journal to decide whether a retry is safe.

Automatic Pi retries and compaction are disabled so failed calls and discarded
context cannot silently change the experiment. A custom endpoint without pricing
reports `reported_cost: null`, not zero dollars. Builtin prices are SDK catalog
estimates, not billing receipts. Session events can contain authorized training
data and must remain in the configured protected run store, never in GitHub.

## Optimizer and target are different sessions

The optimizer session receives its selected method Skill, the shared diagnosis
Skill, and the controller's bounded optimization tools. A target session receives
only its bound public task and declarative harness instructions. It does not
inherit optimizer Skills, diagnoses, population history, protected evaluation
results, or the optimizer's tool set. Reusing the trusted SDK bridge does not mean
sharing a live session, messages, workspace, or credential-bearing extension.

For Circle Packing, the bound official EvoX task includes its public
`initial_program.py` seed. It stays visible under the same conditions for all
harnesses and is not a gold answer. The target must generate and submit the actual
program; the optimizer cannot substitute its own solver at the scoring boundary.

The target harness document contains only
`schema: "alphahebe.pi-target-harness.v1"`, `system_prompt`, `stages` (one to three
instruction strings), and `submit_description`. Model/provider,
credential source, runtime bindings, budgets, and tool implementation are fixed by
the caller outside this candidate. `submit_description` changes guidance for the
fixed tool; it cannot create a tool or change its schema or handler. Each stage is
a fresh Pi session, with previous stage outputs explicitly included in its input.
Intermediate stages expose no tools. Only the final stage can call trusted
`submit_answer({"text": ...})`, exactly once. Ordinary final prose is not the answer.
Missing, duplicate, or malformed submission must be visible as a failed target
execution rather than replaced with a guessed answer. The harness limit is 64 KiB;
rendered input, stage output and submitted answer each have a 256 KiB limit.
Oversized values fail rather than being silently truncated.

The document is data interpreted by trusted runtime code, not a JS/TS extension.
Candidate prompts cannot grant filesystem or shell access. A target-generated
program is retained as data and passed to the evaluator's independently isolated
container; never import or execute it inside this SDK process. This keeps model
authentication out of generated-code execution without claiming that the SDK
subprocess itself is an OS sandbox.

Record the target's actual rendered instructions, ordered stages, active tools,
submission, model identity and usage alongside its harness digest. Preserve the
distinction between target-model and optimizer-model cost. For final harness
comparison, run fresh target sessions for both compared harnesses; if search
retains the baseline, re-execute that baseline for its final check. Replaying only
the previously generated programs is a different, weaker check.

See [agent-driven optimization](../../../docs/alphahebe/agent-driven-optimization.md)
for `examples/pi_circle_packing.py --target program|pi-harness`, the target-harness
acceptance matrix and scope limits. The harness mode exposes `agent.json` as a
proposal view, but stores a real configuration artifact with a fixed schema and
only three mutable harness fields. The program mode has a different mutation
surface. Neither mode claims full issue #17 completion, arbitrary extension-source
optimization, or Pi-callable SFT/GRPO. Optimizer and target model bindings are
explicit; using the same authorized account does not share their SDK contexts.

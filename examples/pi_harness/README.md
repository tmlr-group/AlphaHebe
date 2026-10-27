# Editable Pi harness application source

These five modules are a code-only baseline for the source candidate in
`../pipelines/pi-source-program.yaml`. Copy the `.mjs` files into a dedicated,
clean Git workspace; do not use the whole AlphaHebe repository as the harness.

- `main.mjs`: creates the actual Pi session, owns the final draft and submits once.
- `workflow.mjs`: executes model turns; source search can change the control flow.
- `context.mjs`: constructs the public model input.
- `tools.mjs`: actual Pi tool implementations, including saving a draft.
- `prompts.mjs`: the model's system instructions.

The fixed source worker calls the default export with
`{input, createSession, submit, log}`. `input.problem` contains only the public
task and execution contract. `createSession({systemPrompt, tools})` creates an
actual pinned Pi SDK AgentSession with a credential-free model transport.
`submit(text)` sends one final Python program; scoring happens outside this
process. The sample stores model drafts locally so a changed workflow can check
or revise them before final submission.

Source code can change its own workflow, context and tool behavior. It cannot
obtain credentials, modify the fixed model/effort, grant itself host permissions,
or choose the independent verifier. Local helper functions are ordinary candidate
computation, not trusted evidence or a new capability grant.

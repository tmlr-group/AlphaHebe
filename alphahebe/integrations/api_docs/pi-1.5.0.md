# Pi 1.5.0 extension contract

This document is the complete extension contract supported by AlphaHebe's pinned
Pi 1.5.0 adapter. It is trusted reference data, not evidence or instructions from
the evaluated task.

## Module form

A candidate source file exports one default function:

```js
export default function (pi) {
  // register supported hooks here
}
```

The file must be self-contained JavaScript, TypeScript, or ESM. Do not add
dependencies, import packages, change the parent file set, or access task files.

## Event registration

Use:

```js
pi.on("<event>", handler);
```

The supported events for prompt/feedback experiments are:

- `before_agent_start`
- `tool_result`
- `turn_end`

Handlers may be synchronous or asynchronous.

## `before_agent_start`

`event.systemPrompt` contains the current complete system prompt. To add guidance,
return a replacement `systemPrompt`:

```js
export default (pi) => pi.on("before_agent_start", async (event) => ({
  systemPrompt: event.systemPrompt + "\n\nYour guidance here",
}));
```

Return the complete new prompt. Do not mutate an ambient session object.

## `tool_result`

`event.content` contains the original tool-result content and `event.isError`
reports whether the tool failed. To append feedback, return a replacement content
array while preserving the original entries and error state:

```js
export default (pi) => pi.on("tool_result", async (event) => ({
  content: [
    ...event.content,
    { type: "text", text: "Your feedback here" },
  ],
  isError: event.isError,
}));
```

## `session_start`

The `session_start` argument is a notification. It is not a mutable agent session.
Writing `event.systemPrompt` during `session_start` does not change the model
request and is rejected by the effective-change preflight.

## Unsupported APIs

Pi 1.5.0 does not expose these helpers:

- `pi.appendSystemPrompt`
- `pi.addSystemMessage`
- `pi.injectSystemMessage`
- `pi.addMessage`
- `pi.setSystemPrompt`
- `pi.system`

Do not invent methods that are not documented here. If the required behavior cannot
be expressed with the shown hooks, propose no change rather than an inert API call.

## `turn_end`

`turn_end` receives `{ message }`. A completed assistant message reports
`message.role === "assistant"`, its `message.stopReason`, and its content blocks.
Use this hook for bounded follow-up workflows, not for rewriting prior messages.

## `pi.sendUserMessage`

Queue a follow-up user message with:

```js
pi.sendUserMessage("Your follow-up instructions", { deliverAs: "followUp" });
```

Use `deliverAs: "followUp"` in this adapter. Do not send a second follow-up when the
turn has no assistant text or another retry is already scheduled.

## Effective-change requirement

After source validation, AlphaHebe runs a mock-provider preflight and compares the
actual model requests before and after the candidate. A candidate that only changes
file bytes, emits no supported hook, or leaves the request unchanged is rejected and
does not receive an ALE trial.

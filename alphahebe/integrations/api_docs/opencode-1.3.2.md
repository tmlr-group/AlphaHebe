# OpenCode 1.3.2 plugin contract

This document is the complete plugin contract supported by AlphaHebe's pinned
OpenCode 1.3.2 adapter. It is trusted reference data.

## Module form

Export one async plugin factory:

```js
export default async function () {
  return {
    // hook map
  };
}
```

The candidate must remain a self-contained allowlisted plugin source file.

## System prompt guidance

Register `experimental.chat.system.transform`. Mutate the supplied system array in
place:

```js
export default async function () {
  return {
    "experimental.chat.system.transform": async (_input, output) => {
      output.system[0] = (output.system[0] ?? "") + "\n\nYour guidance here";
    },
  };
}
```

Returning a replacement object does not modify the request.

## Tool feedback

Use `tool.execute.after` and update `output.output` in place. Preserve the original
result and error state.

## `session.created`

`session.created` is a notification. `event.systemPrompt` is not consumed from
that event.

## Effective-change requirement

AlphaHebe compares actual mock-provider requests. A candidate that does not change
the effective request is rejected before benchmark execution.

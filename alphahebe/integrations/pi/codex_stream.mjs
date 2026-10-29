// Pi 0.85.1 reparses the entire tool-argument prefix on every SSE delta, both
// in its provider and frame reducer. Large source edits with tiny deltas make
// that work quadratic. Hebe consumes finalized tool calls, not partial JSON.
export function coalesceCodexToolArguments(response) {
  if (!response.ok || !response.body) return response;
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const known = new Set();
  const pending = new Set();
  let buffer = "";
  let failed = false;

  function requireFinalArguments() {
    if (!failed && pending.size) {
      throw new Error("Codex tool arguments ended before finalization");
    }
  }

  function frame(raw) {
    const data = raw.split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim()).join("\n").trim();
    if (data === "[DONE]") requireFinalArguments();
    if (!data || data === "[DONE]") return raw;
    let event;
    try { event = JSON.parse(data); }
    catch { return raw; } // The SDK retains responsibility for protocol errors.
    if (!event || typeof event !== "object") return raw;
    const index = event.output_index;
    if (event.type === "error" || event.type === "response.failed" ||
        (["response.done", "response.completed"].includes(event.type) &&
         ["failed", "cancelled"].includes(event.response?.status))) failed = true;
    if (event.type === "response.output_item.added") {
      if (event.item?.type === "function_call") known.add(index);
    } else if (event.type === "response.function_call_arguments.delta" && known.has(index)) {
      if (typeof event.delta !== "string") return raw;
      pending.add(index);
      // Preserve event cadence (and upstream idle-timeout behavior) without
      // feeding a growing incomplete JSON document to either SDK parser.
      return raw.split(/\r?\n/).filter((line) => !line.startsWith("data:"))
        .concat(`data: ${JSON.stringify({ ...event, delta: "" })}`).join("\n");
    } else if (event.type === "response.function_call_arguments.done" &&
               typeof event.arguments === "string") {
      pending.delete(index);
    } else if (event.type === "response.output_item.done" &&
               event.item?.type === "function_call") {
      if (typeof event.item.arguments === "string") pending.delete(index);
      known.delete(index);
    }
    if (["response.done", "response.completed", "response.incomplete"].includes(event.type)) {
      // Codex stops reading at the terminal event, so EOF-only validation is
      // insufficient. Never turn an unfinished tool call into empty arguments.
      requireFinalArguments();
    }
    return raw;
  }

  function emitFrames(controller, eof = false) {
    let delimiter;
    while ((delimiter = /\r?\n\r?\n/.exec(buffer)) !== null) {
      const raw = buffer.slice(0, delimiter.index);
      buffer = buffer.slice(delimiter.index + delimiter[0].length);
      controller.enqueue(encoder.encode(`${frame(raw).replace(/\r\n/g, "\n")}\n\n`));
    }
    if (eof && buffer.trim()) {
      controller.enqueue(encoder.encode(`${frame(buffer).replace(/\r\n/g, "\n")}\n\n`));
      buffer = "";
    }
  }

  const body = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      buffer += decoder.decode(chunk, { stream: true });
      emitFrames(controller);
    },
    flush(controller) {
      buffer += decoder.decode();
      emitFrames(controller, true);
      requireFinalArguments();
    },
  }));
  const headers = new Headers(response.headers);
  headers.delete("content-length");
  headers.delete("content-encoding");
  return new Response(body, { status: response.status, statusText: response.statusText, headers });
}

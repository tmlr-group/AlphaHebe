// Trusted model-only process. Candidate code is never imported here.
import { createInterface } from "node:readline";
import { applyCodexThinking, createFixedModelRuntime } from "./model_runtime.mjs";

const emit = (value) => process.stdout.write(JSON.stringify(value) + "\n");
const lines = createInterface({ input: process.stdin });
const iterator = lines[Symbol.asyncIterator]();
try {
  const first = await iterator.next();
  if (first.done) throw new Error("Missing fixed model configuration");
  const config = JSON.parse(first.value);
  const { runtime, model, manifest } =
    await createFixedModelRuntime(config, process.env.HEBE_SOURCE_TOKEN);
  emit({ type: "ready", provider: model.provider, model: model.id,
    thinking_level: config.thinking_level, sdk: manifest.version,
    context_window: model.contextWindow, max_tokens: model.maxTokens });
  for await (const line of iterator) {
    const request = JSON.parse(line);
    if (request.type !== "model" || Object.keys(request).sort().join() !== "context,id,type") {
      throw new Error("Unexpected model broker request");
    }
    const sampling = {};
    if (config.top_p != null) sampling.top_p = config.top_p;
    if (config.generation_seed != null) sampling.seed = config.generation_seed;
    const response = await runtime.streamSimple(model, request.context, {
      maxRetries: 0, transport: "sse",
      reasoning: config.thinking_level === "off" ? undefined : config.thinking_level,
      ...(config.temperature != null ? { temperature: config.temperature } : {}),
      ...(Object.keys(sampling).length ? { samplingParams: sampling } : {}),
      signal: AbortSignal.timeout(Math.ceil(config.request_timeout_seconds * 1000)),
      onPayload: (payload) => {
        if (payload.model !== config.model) throw new Error("Model binding changed");
        if (config.codex_access_token) {
          applyCodexThinking(config, model, payload);
          if (payload.reasoning?.effort !== config.thinking_level &&
              !(config.thinking_level === "off" && payload.reasoning?.effort === "none")) {
            throw new Error("Codex thinking level binding changed");
          }
        }
        for (const [key, value] of Object.entries({ ...sampling,
          ...(config.temperature != null ? { temperature: config.temperature } : {}) })) {
          if (payload[key] !== value) throw new Error("Sampling serialization changed");
        }
        if (config.max_request_bytes &&
            Buffer.byteLength(JSON.stringify(payload)) > config.max_request_bytes) {
          throw new Error("Serialized model request exceeded byte budget");
        }
        return payload;
      },
    }).result();
    if (["error", "aborted", "length"].includes(response.stopReason)) {
      const message = String(response.errorMessage || "").slice(0, 4000);
      const status = /(?:^|\b(?:HTTP|status|error)[\s:=]+)([45][0-9]{2})\b/i.exec(message);
      emit({ type: "model_error", id: request.id, finish_reason: response.stopReason,
        error_type: "ProviderError", http_status: status ? Number(status[1]) : null, message });
      continue;
    }
    if (response.model !== config.model || response.provider !== config.provider) {
      throw new Error("Provider returned a foreign model identity");
    }
    emit({ type: "model_result", id: request.id, response });
  }
} catch (error) {
  // This pipe is parent-only. The parent redacts its credential before private logging;
  // no failure message/headers are sent to the untrusted source process.
  emit({ type: "error", error_type: String(error?.name || "Error").slice(0, 80),
    http_status: Number.isInteger(error?.status) ? error.status : null,
    message: String(error?.message || "").slice(0, 4000) });
  process.exitCode = 1;
} finally {
  lines.close();
}

// Shared trusted provider binding. Never imports candidate source.
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { readOnlyCodexCredentials } from "./auth.mjs";
import { coalesceCodexToolArguments } from "./codex_stream.mjs";

export function applyCodexThinking(config, model, payload) {
  if (model.provider === "openai-codex" && model.id === "gpt-6-luna" &&
      config.thinking_level === "off") {
    // The pinned streamSimple omits off instead of transmitting the explicit none policy.
    payload.reasoning = { effort: "none" };
  }
  return payload;
}

export async function createFixedModelRuntime(config, credential) {
  const manifest = JSON.parse(await readFile(join(config.sdk_path, "package.json"), "utf8"));
  if (manifest.name !== "@earendil-works/pi-coding-agent" || manifest.version !== (config.sdk_version ?? "0.85.1")) {
    throw new Error("Unexpected Pi SDK version");
  }
  const { ModelRuntime } = await import(pathToFileURL(join(config.sdk_path, "dist/index.js")));
  if (config.http_proxy || config.request_timeout_ms === 0) {
    const { applyHttpProxySettings, configureHttpDispatcher } = await import(
      pathToFileURL(join(config.sdk_path, "dist/core/http-dispatcher.js"))
    );
    applyHttpProxySettings(config.http_proxy);
    configureHttpDispatcher(config.request_timeout_ms ?? config.request_timeout_seconds * 1000);
  }
  const runtime = await ModelRuntime.create({
    credentials: config.codex_access_token ? readOnlyCodexCredentials(credential) : undefined,
    authPath: join(config.workspace, "auth.json"),
    modelsPath: join(config.workspace, "models.json"),
    allowModelNetwork: false, refreshOnCreate: false,
  });
  if (config.base_url) {
    runtime.registerProvider(config.provider, {
      baseUrl: config.base_url, api: config.api,
      models: [{ id: config.model, name: config.model,
        reasoning: config.thinking_level !== "off", input: ["text"],
        contextWindow: config.context_window, maxTokens: config.max_tokens,
        ...(config.thinking_level_map != null ? { thinkingLevelMap: config.thinking_level_map } : {}),
        ...(config.thinking_token_budget != null || config.thinking_format === "chat-template" ? { compat: {
          supportsDeveloperRole: false, supportsReasoningEffort: false,
        } } : {}),
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
    });
  }
  if (!config.codex_access_token) await runtime.setRuntimeApiKey(config.provider, credential);
  let supplementedCodexModel = false;
  if (config.codex_access_token && config.model === "gpt-6-luna" &&
      !runtime.getModel(config.provider, config.model)) {
    runtime.registerProvider("openai-codex", { models: [{
      id: "gpt-6-luna", name: "GPT-6 Luna", api: "openai-codex-responses",
      baseUrl: runtime.getProvider("openai-codex").baseUrl,
      reasoning: true, input: ["text"], contextWindow: 272000, maxTokens: 128000,
      thinkingLevelMap: { off: "none", minimal: null, xhigh: "xhigh" },
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    }] });
    supplementedCodexModel = true;
  }
  const model = runtime.getModel(config.provider, config.model);
  if (!model) throw new Error(`Unknown explicit Pi model: ${config.provider}/${config.model}`);
  if (model.api === "openai-codex-responses") {
    const provider = runtime.getProvider(config.provider);
    runtime.registerProvider(config.provider, {
      api: model.api,
      streamSimple(requestModel, context, options = {}) {
        const fetchResponse = options.fetch ?? globalThis.fetch;
        return provider.streamSimple(requestModel, context, {
          ...options,
          fetch: async (...args) => coalesceCodexToolArguments(await fetchResponse(...args)),
        });
      },
    });
  }
  return { runtime, model, manifest, supplementedCodexModel };
}

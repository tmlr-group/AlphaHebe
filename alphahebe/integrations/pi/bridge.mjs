// Trusted IPC adapter. All optimization actions are Python controller tools.
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { readOnlyCodexCredentials } from "./auth.mjs";

const emit = (value) => process.stdout.write(`${JSON.stringify(value)}\n`);
const input = createInterface({ input: process.stdin });
let initialize;
const initialized = new Promise((resolve) => { initialize = resolve; });
const pending = new Map();
let first = true;
input.on("line", (line) => {
  try {
    const message = JSON.parse(line);
    if (first) {
      first = false;
      initialize(message);
      return;
    }
    const waiting = pending.get(message.id);
    if (message.type !== "tool_result" || !waiting) throw new Error("Unexpected IPC response");
    pending.delete(message.id);
    waiting.resolve(message.result);
  } catch {
    emit({ type: "error", message: "Malformed controller IPC response" });
    process.exit(1);
  }
});
input.on("close", () => {
  for (const waiting of pending.values()) waiting.reject(new Error("Controller disconnected"));
});

let session;
try {
  const config = await initialized;
  const manifest = JSON.parse(await readFile(join(config.sdk_path, "package.json"), "utf8"));
  if (manifest.name !== "@earendil-works/pi-coding-agent" || manifest.version !== "0.85.1") {
    throw new Error("Unexpected Pi SDK version");
  }
  const {
    createAgentSession, createExtensionRuntime, ModelRuntime, SessionManager, SettingsManager,
  } = await import(pathToFileURL(join(config.sdk_path, "dist/index.js")).href);
  const modelRuntime = await ModelRuntime.create({
    credentials: config.codex_access_token
      ? readOnlyCodexCredentials(process.env.HEBE_PI_API_KEY) : undefined,
    authPath: join(config.workspace, "auth.json"),
    modelsPath: join(config.workspace, "models.json"),
    allowModelNetwork: false,
    refreshOnCreate: false,
  });
  if (config.base_url) {
    modelRuntime.registerProvider(config.provider, {
      baseUrl: config.base_url,
      api: config.api,
      models: [{
        id: config.model,
        name: config.model,
        reasoning: config.thinking_level !== "off",
        input: ["text"],
        contextWindow: config.context_window,
        maxTokens: config.max_tokens,
        // No pricing was configured. The result reports cost=null, not free.
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      }],
    });
  }
  if (!config.codex_access_token) {
    await modelRuntime.setRuntimeApiKey(config.provider, process.env.HEBE_PI_API_KEY);
  }
  const model = modelRuntime.getModel(config.provider, config.model);
  if (!model) throw new Error(`Unknown explicit Pi model: ${config.provider}/${config.model}`);
  const skillIdentities = config.skills.map((skill) => {
    const digest = createHash("sha256").update(skill.instructions).digest("hex");
    if (digest !== skill.sha256) throw new Error("Skill content digest mismatch");
    return { name: skill.name, sha256: digest };
  });
  // Fully load the requested skills, instead of exposing the builtin read tool
  // or letting Pi discover resources from the invoking user's home/project.
  const systemPrompt = [config.system_prompt, ...config.skills.map((skill) =>
    `\n<alphahebe-skill name=${JSON.stringify(skill.name)} sha256="${skill.sha256}">\n${skill.instructions}\n</alphahebe-skill>`
  )].join("\n");
  const resourceLoader = {
    getExtensions: () => ({ extensions: [], errors: [], runtime: createExtensionRuntime() }),
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => systemPrompt,
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources: () => { throw new Error("Runtime resource discovery is disabled"); },
    reload: async () => {},
  };
  const customTools = config.tools.map((tool) => ({
    ...tool,
    label: tool.name,
    execute: async (id, args) => {
      const result = await new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        emit({ type: "tool_call", id, name: tool.name, arguments: args });
      });
      return { content: [{ type: "text", text: JSON.stringify(result) }], details: {} };
    },
  }));
  ({ session } = await createAgentSession({
    cwd: config.workspace,
    agentDir: config.workspace,
    modelRuntime,
    model,
    thinkingLevel: config.thinking_level,
    resourceLoader,
    tools: customTools.map((tool) => tool.name),
    customTools,
    sessionManager: SessionManager.inMemory(config.workspace),
    settingsManager: SettingsManager.inMemory({
      compaction: { enabled: false },
      retry: { enabled: false },
      providerRetry: { maxRetries: 0 },
      transport: "sse",
    }),
  }));
  const active = session.getActiveToolNames().sort();
  const allowed = customTools.map((tool) => tool.name).sort();
  if (JSON.stringify(active) !== JSON.stringify(allowed)) throw new Error("Tool allowlist mismatch");
  if (session.model.provider !== config.provider || session.model.id !== config.model) {
    throw new Error("Pi selected a different model than requested");
  }
  if (session.thinkingLevel !== config.thinking_level) {
    throw new Error("Pi would silently clamp the requested thinking level");
  }
  emit({
    type: "session_started", tools: active, skills: skillIdentities,
    provider: session.model.provider, model: session.model.id,
    sdk: manifest.version, node_version: process.version, skill_loading: "explicit-inline",
    system_prompt_sha256: createHash("sha256").update(session.systemPrompt).digest("hex"),
  });
  session.subscribe((event) => {
    // Finalized messages capture reasoning, usage, tool arguments and failures.
    // Skip token deltas: they duplicate content and can grow without bound.
    if (["message_end", "agent_start", "agent_end", "auto_retry_start", "auto_retry_end"].includes(event.type)) {
      emit({ type: "pi_event", event });
    }
  });
  await session.prompt(config.prompt);
  const assistants = session.messages.filter((message) => message.role === "assistant");
  if (!assistants.length) throw new Error("Pi produced no assistant message");
  const last = assistants.at(-1);
  if (["error", "aborted", "length"].includes(last.stopReason)) {
    throw new Error(last.errorMessage || `Pi stopped with ${last.stopReason}`);
  }
  const stats = session.getSessionStats();
  emit({
    type: "result",
    text: session.getLastAssistantText() || "",
    usage: {
      ...stats.tokens, model_calls: stats.assistantMessages, tool_calls: stats.toolCalls,
      reported_cost: config.base_url ? null : stats.cost,
      cost_basis: config.base_url ? "unconfigured" : "sdk_catalog_estimate",
    },
  });
} catch (error) {
  emit({ type: "error", message: error instanceof Error ? error.message : String(error) });
  process.exitCode = 1;
} finally {
  session?.dispose();
  input.close();
}

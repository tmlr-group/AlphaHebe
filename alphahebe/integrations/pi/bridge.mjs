// Trusted IPC adapter. All optimization actions are Python controller tools.
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { findPackageJSON } from "node:module";
import { dirname, join } from "node:path";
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
let interrupted = false;
try {
  const config = await initialized;
  const manifest = JSON.parse(await readFile(join(config.sdk_path, "package.json"), "utf8"));
  if (manifest.name !== "@earendil-works/pi-coding-agent" || manifest.version !== "0.85.1") {
    throw new Error("Unexpected Pi SDK version");
  }
  const {
    createAgentSession, createExtensionRuntime, ModelRuntime, SessionManager, SettingsManager,
  } = await import(pathToFileURL(join(config.sdk_path, "dist/index.js")).href);
  if (config.http_proxy) {
    // The SDK entry point does not perform the CLI's network bootstrap.
    // Use the pinned SDK's own dispatcher; retain normal TLS verification.
    const { applyHttpProxySettings, configureHttpDispatcher } = await import(
      pathToFileURL(join(config.sdk_path, "dist/core/http-dispatcher.js")).href
    );
    applyHttpProxySettings(config.http_proxy);
    configureHttpDispatcher(config.request_timeout_ms);
  }
  const aiManifest = findPackageJSON("@earendil-works/pi-ai", pathToFileURL(join(config.sdk_path, "dist/index.js")));
  if (!aiManifest) throw new Error("Pinned Pi model runtime dependency is unavailable");
  const { validateToolArguments } = await import(pathToFileURL(join(dirname(aiManifest), "dist/index.js")).href);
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
  let supplementedCodexModel = false;
  if (config.codex_access_token && config.model === "gpt-6-luna" &&
      !modelRuntime.getModel(config.provider, config.model)) {
    // Pi 0.85.1 predates this exact model. Extend only its model catalog, keeping
    // the builtin Codex OAuth, endpoint and transport. Never alias another model.
    const provider = modelRuntime.getProvider("openai-codex");
    modelRuntime.registerProvider("openai-codex", { models: [{
      id: "gpt-6-luna", name: "GPT-6 Luna", api: "openai-codex-responses",
      baseUrl: provider.baseUrl, reasoning: true, input: ["text"],
      // Conservative local context hint, not a claim about account/service limits.
      // Output metadata follows the model spec; Codex does not send an output cap.
      // https://developers.openai.com/api/docs/models/gpt-6-luna
      contextWindow: 272000, maxTokens: 128000,
      thinkingLevelMap: { off: "none", minimal: null, xhigh: "xhigh" },
      // Subscription usage has no configured per-token price in this supplement.
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    }] });
    supplementedCodexModel = true;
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
  let completedToolCalls = 0;
  let failedToolCall = false;
  const customTools = config.tools.map((tool) => ({
    ...tool,
    label: tool.name,
    execute: async (id, args) => {
      const result = await new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        emit({ type: "tool_call", id, name: tool.name, arguments: args });
      });
      // Only an acknowledged controller operation counts, never assistant text
      // or an attempted tool call whose handler failed.
      completedToolCalls += 1;
      return { content: [{ type: "text", text: JSON.stringify(result) }], details: {} };
    },
  }));
  // SDK adds cwd to the model's system prompt. It is a logical context label;
  // all actual process and credential paths remain in the isolated workspace.
  const contextCwd = config.durable ? "/alphahebe-controlled-context" : config.workspace;
  const sessionManager = SessionManager.inMemory(contextCwd,
    config.durable ? { id: config.session_id } : undefined, config.pi_entries || undefined);
  // Failed requests did not run tools. Preserve them in the caller's snapshot,
  // but retry from the preceding finalized input instead of an error response.
  const restored = (config.messages || []).filter((message) =>
    !(message.role === "assistant" && ["error", "aborted"].includes(message.stopReason))
  );
  const tailMessages = config.pi_entries
    ? (config.messages || []).slice(config.pi_entries_message_count).filter((message) =>
      !(message.role === "assistant" && ["error", "aborted"].includes(message.stopReason)))
    : restored;
  for (const message of tailMessages) sessionManager.appendMessage(message);
  ({ session } = await createAgentSession({
    cwd: contextCwd,
    agentDir: config.workspace,
    modelRuntime,
    model,
    thinkingLevel: config.thinking_level,
    resourceLoader,
    tools: customTools.map((tool) => tool.name),
    customTools,
    sessionManager,
    settingsManager: SettingsManager.inMemory({
      compaction: { enabled: config.auto_compaction === true,
        keepRecentTokens: config.compaction_keep_recent_tokens },
      httpIdleTimeoutMs: config.request_timeout_ms,
      retry: { enabled: false, provider: { maxRetries: 0, timeoutMs: config.request_timeout_ms } },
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
  const systemPromptDigest = createHash("sha256").update(session.systemPrompt).digest("hex");
  if (config.rendered_system_prompt_sha256 && config.rendered_system_prompt_sha256 !== systemPromptDigest) {
    throw new Error("Restored Pi system prompt differs from saved model context");
  }
  emit({
    type: "session_started", tools: active, skills: skillIdentities,
    session_id: session.sessionId,
    provider: session.model.provider, model: session.model.id,
    sdk: manifest.version, node_version: process.version, skill_loading: "explicit-inline",
    system_prompt_sha256: systemPromptDigest,
  });
  const snapshot = () => {
    if (config.durable) emit({ type: "context_snapshot",
      entries: [sessionManager.getHeader(), ...sessionManager.getEntries()] });
  };
  // Check the provider's serialized payload, not the IPC envelope or a token estimate.
  const stream = session.agent.streamFunction;
  // Only these typed request fields are caller-configurable. Do not expose a
  // generic request-body dictionary that could replace model/input/tool authority.
  const sampling = {};
  if (config.top_p != null) sampling.top_p = config.top_p;
  if (config.generation_seed != null) sampling.seed = config.generation_seed;
  session.agent.streamFunction = (requestModel, context, options) => stream(requestModel, context, {
    ...options,
    ...(config.temperature != null ? { temperature: config.temperature } : {}),
    ...(Object.keys(sampling).length ? {
      samplingParams: { ...options?.samplingParams, ...sampling },
    } : {}),
    onPayload: async (payload, selectedModel) => {
      const replacement = await options?.onPayload?.(payload, selectedModel);
      const effective = replacement ?? payload;
      // Verify actual serialization rather than claiming that an accepted local
      // option was honored by this provider adapter. Remote support is separate.
      const expectedSampling = {
        ...sampling,
        ...(config.temperature != null ? { temperature: config.temperature } : {}),
      };
      for (const [key, value] of Object.entries(expectedSampling)) {
        if (effective[key] !== value) throw new Error(`Pi did not serialize configured ${key}`);
      }
      // The pinned Codex streamSimple drops "off" instead of sending "none".
      // Set the actual payload so the declared experiment policy is honoured.
      if (selectedModel.provider === "openai-codex" && selectedModel.id === "gpt-6-luna" &&
          config.thinking_level === "off") {
        effective.reasoning = { effort: "none" };
      }
      const bytes = Buffer.byteLength(JSON.stringify(effective), "utf8");
      emit({ type: "request_size", bytes, limit: config.max_request_bytes ?? null });
      snapshot();
      if (config.max_request_bytes && bytes > config.max_request_bytes) {
        // The pinned SDK recognizes context overflow and performs one compact/retry.
        // This guard runs before transport; unrelated provider errors are not retried.
        throw new Error("maximum context length exceeded: AlphaHebe request byte budget");
      }
      return effective;
    },
  });
  let completedAssistantTurns = 0;
  session.subscribe((event) => {
    if (event.type === "message_end" && event.message?.role === "toolResult" &&
        event.message.isError === true) failedToolCall = true;
    if (event.type === "message_end" && event.message?.role === "assistant" &&
        !["error", "aborted", "length"].includes(event.message.stopReason)) {
      completedAssistantTurns += 1;
    }
    // Finalized messages capture reasoning, usage, tool arguments and failures.
    // Skip token deltas: they duplicate content and can grow without bound.
    if (["message_end", "agent_start", "agent_end", "auto_retry_start", "auto_retry_end"].includes(event.type)) {
      emit({ type: "pi_event", event });
    }
    if (["compaction_end", "auto_compaction_end"].includes(event.type)) {
      emit({ type: "pi_event", event });
      snapshot();
    }
  });
  // Native entries remain the audit trail, including failed transport attempts.
  // As with legacy snapshots, retry from the last finalized usable input.
  session.agent.state.messages = session.messages.filter((message) =>
    !(message.role === "assistant" && ["error", "aborted"].includes(message.stopReason)));
  const activeMessages = session.messages;
  if (activeMessages.length) {
    // Agent.continue() cannot start from an assistant tool-use message. Complete
    // the interrupted round in transcript order before asking the model again.
    const answered = new Set(activeMessages.filter((m) => m.role === "toolResult").map((m) => m.toolCallId));
    for (const message of activeMessages) {
      if (message.role !== "assistant" || ["error", "aborted", "length"].includes(message.stopReason)) continue;
      for (const call of message.content.filter((item) => item.type === "toolCall")) {
        if (answered.has(call.id)) continue;
        const tool = session.agent.state.tools.find((item) => item.name === call.name);
        if (!tool) throw new Error("Saved tool call is not authorized");
        const args = validateToolArguments(tool, call);
        const result = await tool.execute(call.id, args);
        const toolResult = {
          role: "toolResult", toolCallId: call.id, toolName: call.name,
          content: result.content, details: result.details, isError: false, timestamp: Date.now(),
        };
        sessionManager.appendMessage(toolResult);
        session.agent.state.messages.push(toolResult);
        emit({ type: "pi_event", event: { type: "message_end", message: toolResult } });
        answered.add(call.id);
      }
    }
    const tail = session.messages.at(-1);
    if (tail.role !== "assistant") {
      // The pinned SDK's public prompt() owns overflow recovery, but it has no
      // public resume API for an existing tool-result tail. Use its public
      // native compactor only after the continued agent has settled. Long runs
      // can overflow again after more work; permit another recovery only after
      // a successful assistant turn. An irreducible input fails after one retry,
      // rather than compacting forever. Never abort an active tool round or add
      // a fake user prompt to invoke the prompt-only recovery loop.
      let recoveredAtTurns = -1;
      let recoveries = 0;
      while (true) {
        await session.agent.continue();
        const stopped = session.messages.at(-1);
        if (!config.auto_compaction || stopped?.stopReason !== "error" ||
            stopped.errorMessage !== "maximum context length exceeded: AlphaHebe request byte budget" ||
            recoveredAtTurns === completedAssistantTurns) break;
        recoveredAtTurns = completedAssistantTurns;
        await session.compact();
        session.agent.state.messages = session.messages.filter((message) =>
          !(message.role === "assistant" && ["error", "aborted"].includes(message.stopReason)));
        emit({ type: "context_recovery", source: "restored-turn-byte-guard",
          retries: ++recoveries, completed_assistant_turns: completedAssistantTurns });
      }
    }
  } else {
    await session.prompt(config.prompt);
  }
  const stopped = session.messages.at(-1);
  if (config.require_tool_call && customTools.length && completedToolCalls === 0 && !failedToolCall &&
      stopped?.role === "assistant" && stopped.stopReason === "stop") {
    // One fixed protocol reminder in the same real session, under the original
    // Python deadline. The controller must still validate an actual tool call.
    emit({ type: "required_tool_reminder", attempt: 1 });
    await session.prompt(
      "Your previous assistant text did not call an authorized tool. " +
      "Complete the task by calling the appropriate authorized tool with the complete answer. " +
      "Ordinary assistant text does not complete this task.",
      { expandPromptTemplates: false },
    );
  }
  const assistants = session.messages.filter((message) => message.role === "assistant");
  if (!assistants.length) throw new Error("Pi produced no assistant message");
  const last = assistants.at(-1);
  if (["error", "aborted", "length"].includes(last.stopReason)) {
    // The pinned SDK retains provider failures as text, not structured status.
    // Only recognizable transient request failures are eligible for recovery;
    // authentication, configuration and runtime validation failures stay fatal.
    const message = last.errorMessage || "";
    const status = message.match(/^\s*(?:HTTP\s+)?([45]\d{2})(?::|\s|$)/i)?.[1];
    interrupted = last.stopReason === "error" && (status
      ? Number(status) >= 500 || ["408", "429"].includes(status)
      : /timed?\s*out|timeout|connection error|fetch failed|socket hang up/i.test(message));
    throw new Error(last.errorMessage || `Pi stopped with ${last.stopReason}`);
  }
  if (config.require_tool_call && customTools.length && completedToolCalls === 0) {
    throw new Error("Pi finished without an acknowledged required tool call");
  }
  const stats = session.getSessionStats();
  snapshot();
  emit({
    type: "result",
    text: session.getLastAssistantText() || "",
    usage: {
      ...stats.tokens, model_calls: stats.assistantMessages, tool_calls: stats.toolCalls,
      reported_cost: config.base_url || supplementedCodexModel ? null : stats.cost,
      cost_basis: config.base_url || supplementedCodexModel ? "unconfigured" : "sdk_catalog_estimate",
    },
  });
} catch (error) {
  emit({ type: "error", message: error instanceof Error ? error.message : String(error), interrupted });
  process.exitCode = 1;
} finally {
  session?.dispose();
  input.close();
}

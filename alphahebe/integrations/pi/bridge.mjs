// Trusted IPC adapter. All optimization actions are Python controller tools.
import { createHash } from "node:crypto";
import { createRequire, findPackageJSON } from "node:module";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { setTimeout as delay } from "node:timers/promises";
import { pathToFileURL } from "node:url";
import { applyCodexThinking, createFixedModelRuntime } from "./model_runtime.mjs";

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
    if (!waiting || message.type !== waiting.responseType) throw new Error("Unexpected IPC response");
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
let rejectionKind = null;
const transientProviderError = (message) => {
  const status = message.match(/^\s*(?:HTTP\s+)?([45]\d{2})(?::|\s|$)/i)?.[1];
  return status ? Number(status) >= 500 || ["408", "429"].includes(status)
    : /timed?\s*out|timeout|connection error|fetch failed|socket hang up/i.test(message);
};
try {
  const config = await initialized;
  const {
    createAgentSession, createExtensionRuntime, SessionManager, SettingsManager,
  } = await import(pathToFileURL(join(config.sdk_path, "dist/index.js")).href);
  const { runtime: modelRuntime, model, manifest, supplementedCodexModel } =
    await createFixedModelRuntime(config, process.env.HEBE_PI_API_KEY);
  const aiManifest = findPackageJSON("@earendil-works/pi-ai", pathToFileURL(join(config.sdk_path, "dist/index.js")));
  if (!aiManifest) throw new Error("Pinned Pi model runtime dependency is unavailable");
  const { validateToolArguments, isContextOverflow } = await import(pathToFileURL(join(dirname(aiManifest), "dist/index.js")).href);
  let Compile;
  if (config.tools.some((tool) => tool.strict_arguments === true)) {
    // Resolve the validator through the pinned SDK, never an ambient package.
    const require = createRequire(pathToFileURL(aiManifest));
    ({ Compile } = await import(pathToFileURL(require.resolve("typebox/compile")).href));
  }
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
  const customTools = config.tools.map((tool) => {
    const validator = tool.strict_arguments === true ? Compile(tool.parameters) : null;
    return {
      ...tool,
      label: tool.name,
      ...(validator ? { prepareArguments: (args) => {
        // The SDK converts booleans/strings/nulls before ordinary validation.
        // Opted-in contracts must refuse the raw input before that conversion.
        if (!validator.Check(args)) throw new Error(`Raw arguments for ${tool.name} do not match its schema`);
        return args;
      } } : {}),
      execute: async (id, args) => {
        const result = await new Promise((resolve, reject) => {
          pending.set(id, { resolve, reject, responseType: "tool_result" });
          emit({ type: "tool_call", id, name: tool.name, arguments: args });
        });
        // Only an acknowledged controller operation counts, never assistant text
        // or an attempted tool call whose handler failed.
        completedToolCalls += 1;
        return { content: [{ type: "text", text: JSON.stringify(result) }], details: {} };
      },
    };
  });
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
  const headerTimeout = config.request_timeout_ms === 0
    ? 2147483647 : config.request_timeout_ms;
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
        keepRecentTokens: config.compaction_keep_recent_tokens,
        ...(config.compaction_reserve_tokens != null ? { reserveTokens: config.compaction_reserve_tokens } : {}) },
      httpIdleTimeoutMs: config.request_timeout_ms,
      retry: { enabled: (config.max_transient_retries ?? 0) > 0,
        maxRetries: config.max_transient_retries ?? 0, baseDelayMs: 1000,
        provider: { maxRetries: 0, timeoutMs: headerTimeout } },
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
  let compacting = false;
  let modelCalls = config.model_calls_used ?? 0;
  const checkCallBudget = () => {
    if ([config.max_model_calls, config.model_call_limit].some(
      (limit) => limit != null && modelCalls >= limit)) {
      rejectionKind = "call_limit";
      throw new Error("AlphaHebe model-call budget exhausted");
    }
  };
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
      rejectionKind = null;
      checkCallBudget();
      const replacement = await options?.onPayload?.(payload, selectedModel);
      const effective = replacement ?? payload;
      if (config.top_k != null) effective.top_k = config.top_k;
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
      applyCodexThinking(config, selectedModel, effective);
      if (config.thinking_token_budget != null || config.thinking_format === "chat-template") {
        if (config.thinking_token_budget != null) effective.thinking_token_budget = config.thinking_token_budget;
        effective.chat_template_kwargs = {
          enable_thinking: config.thinking_level !== "off", preserve_thinking: true,
          reasoning_effort: config.thinking_level,
        };
        delete effective.reasoning_effort;
      }
      if (config.verify_context_tokens) {
        const body = { model: selectedModel.id, messages: effective.messages,
          add_generation_prompt: true };
        for (const key of ["tools", "tool_choice", "chat_template_kwargs", "thinking_token_budget", "reasoning_effort"]) {
          if (effective[key] != null) body[key] = effective[key];
        }
        let counted;
        let tokenCount;
        for (let attempt = 0; ; attempt += 1) {
          const signals = [options?.signal,
            config.request_timeout_ms ? AbortSignal.timeout(config.request_timeout_ms) : null].filter(Boolean);
          counted = undefined;
          try {
            counted = await fetch(new URL("/tokenize", config.base_url), {
              method: "POST", headers: { "Content-Type": "application/json",
                Authorization: `Bearer ${process.env.HEBE_PI_API_KEY}` },
              body: JSON.stringify(body), ...(signals.length ? { signal: AbortSignal.any(signals) } : {}),
            });
            if (counted.ok) {
              tokenCount = await counted.json();
              break;
            }
            await counted.body?.cancel();
            if (![408, 429].includes(counted.status) &&
                !(counted.status >= 500 && counted.status <= 599)) break;
          } catch (error) {
            const timedOut = signals.some((signal) => signal.reason?.name === "TimeoutError");
            if (options?.signal?.aborted ||
                !(error instanceof TypeError || error.name === "TimeoutError" || timedOut)) throw error;
            if (attempt >= (config.max_transient_retries ?? 0)) {
              emit({ type: "tokenize_failure", error: error.name });
              throw new Error("Context tokenization retries exhausted");
            }
          }
          if (attempt >= (config.max_transient_retries ?? 0)) break;
          emit({ type: "tokenize_retry", retry: attempt + 1, status: counted?.status ?? null });
          await delay(1000 * Math.min(2 ** attempt, 8), undefined, { signal: options?.signal });
        }
        if (!counted.ok) {
          emit({ type: "tokenize_failure", status: counted.status });
          // Keep the SDK's generation retry policy from multiplying this budget.
          throw new Error("Context tokenization request failed");
        }
        const { count, max_model_len: capacity } = tokenCount;
        if (!Number.isSafeInteger(count) || count < 0) throw new Error("Invalid provider token count");
        const field = effective.max_tokens != null ? "max_tokens" : "max_completion_tokens";
        if (config.output_budget === "remaining_context") {
          if (!Number.isSafeInteger(capacity) || capacity < config.context_window) {
            throw new Error("Insufficient serving context capacity");
          }
          if (count >= config.context_window) {
            rejectionKind = "context_limit";
            throw new Error("maximum context length exceeded: AlphaHebe token budget");
          }
          const remaining = config.context_window - count;
          effective[field] = compacting
            ? Math.min(effective[field], remaining) : remaining;
        }
        const output = effective[field];
        if (!Number.isSafeInteger(output) || output <= 0 || output > config.max_tokens) {
          throw new Error("Pi did not serialize a bounded output cap");
        }
        emit({ type: "context_tokens", input: count, output_cap: output, window: config.context_window });
        if (count + output > config.context_window) {
          rejectionKind = "context_limit";
          throw new Error("maximum context length exceeded: AlphaHebe token budget");
        }
        rejectionKind = null;
      }
      const bytes = Buffer.byteLength(JSON.stringify(effective), "utf8");
      emit({ type: "request_size", bytes, limit: config.max_request_bytes ?? null });
      snapshot();
      if (config.max_request_bytes && bytes > config.max_request_bytes) {
        // The pinned SDK recognizes context overflow and performs one compact/retry.
        // This guard runs before transport; unrelated provider errors are not retried.
        throw new Error("maximum context length exceeded: AlphaHebe request byte budget");
      }
      // Async request preparation can yield to another SDK request. Reserve
      // synchronously only after checking the now-current total again.
      checkCallBudget();
      modelCalls += 1;
      // The parent durably reserves this call before transport can begin. A
      // crash may consume a reservation, but cannot create an uncounted retry.
      const id = `__hebe_dispatch_${modelCalls}`;
      const recorded = new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject, responseType: "model_dispatch_ack" });
      });
      emit({ type: "model_dispatch", id, call: modelCalls,
        output_cap: effective.max_tokens ?? effective.max_completion_tokens,
        compaction: !effective.tools?.length });
      if ((await recorded)?.recorded !== true) throw new Error("Provider dispatch was not reserved");
      return effective;
    },
  });
  let completedAssistantTurns = 0;
  let lastProviderFailure = null;
  session.subscribe((event) => {
    if (event.type === "auto_compaction_start") compacting = true;
    if (["auto_compaction_end", "compaction_end"].includes(event.type)) compacting = false;
    if (event.type === "message_end" && event.message?.role === "toolResult" &&
        event.message.isError === true) failedToolCall = true;
    if (event.type === "message_end" && event.message?.role === "assistant" &&
        !["error", "aborted", "length"].includes(event.message.stopReason)) {
      completedAssistantTurns += 1;
      lastProviderFailure = null;
    }
    if (event.type === "message_end" && event.message?.role === "assistant" &&
        event.message.stopReason === "error" && rejectionKind == null) {
      lastProviderFailure = { call: modelCalls, message: event.message.errorMessage || "" };
    }
    // Finalized messages capture reasoning, usage, tool arguments and failures.
    // Skip token deltas: they duplicate content and can grow without bound.
    if (["message_end", "agent_start", "agent_end", "auto_retry_start", "auto_retry_end"].includes(event.type)) {
      emit({ type: "pi_event", event });
    }
    if (["compaction_end", "auto_compaction_start", "auto_compaction_end"].includes(event.type)) {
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
        const preparedCall = tool.prepareArguments
          ? { ...call, arguments: tool.prepareArguments(call.arguments) } : call;
        const args = validateToolArguments(tool, preparedCall);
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
    if (config.follow_up) {
      // Reconcile pending controller receipts before appending a user turn.
      await session.prompt(config.follow_up, { expandPromptTemplates: false });
    } else if (tail.role !== "assistant") {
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
            !isContextOverflow(stopped, config.context_window) ||
            recoveredAtTurns === completedAssistantTurns) break;
        recoveredAtTurns = completedAssistantTurns;
        compacting = true;
        try { await session.compact(); } finally { compacting = false; }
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
    if (last.stopReason === "length") rejectionKind = "truncated";
    // The pinned SDK retains provider failures as text, not structured status.
    // Only recognizable transient request failures are eligible for recovery;
    // authentication, configuration and runtime validation failures stay fatal.
    const message = last.errorMessage || "";
    interrupted = last.stopReason === "error" && (transientProviderError(message) ||
      rejectionKind === "call_limit" && lastProviderFailure?.call === modelCalls &&
      transientProviderError(lastProviderFailure.message));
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
  emit({ type: "error", message: error instanceof Error ? error.message : String(error), interrupted,
    // A denied native retry must not disguise its preceding real service
    // failure as an ordinary missing candidate. The call still stays consumed.
    rejection_kind: interrupted && rejectionKind === "call_limit" ? null : rejectionKind,
    call_budget_exhausted: rejectionKind === "call_limit" });
  process.exitCode = 1;
} finally {
  session?.dispose();
  input.close();
}

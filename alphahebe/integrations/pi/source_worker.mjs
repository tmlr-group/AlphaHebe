// Fixed credential-free bootstrap. Everything imported from source_root is untrusted.
import { findPackageJSON } from "node:module";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const write = process.stdout.write.bind(process.stdout);
const emit = (value) => write(JSON.stringify(value) + "\n");
const pending = new Map();
let start;
const configured = new Promise((resolve) => { start = resolve; });
const input = createInterface({ input: process.stdin });
let first = true;
input.on("line", (line) => {
  try {
    const message = JSON.parse(line);
    if (first) { first = false; start(message); return; }
    const waiter = pending.get(message.id);
    if (!waiter || message.type !== "reply") throw new Error("Unexpected reply");
    pending.delete(message.id);
    if (message.error) waiter.reject(new Error(message.error));
    else waiter.resolve(message.result);
  } catch { emit({ type: "error", error_type: "ProtocolError" }); process.exit(1); }
});
input.on("close", () => {
  for (const waiter of pending.values()) waiter.reject(new Error("Controller disconnected"));
});
let serial = 0;
const rpc = (type, fields) => new Promise((resolve, reject) => {
  const id = `source-${++serial}`;
  pending.set(id, { resolve, reject });
  emit({ type, id, ...fields });
});
const sessions = [];
try {
  const config = await configured;
  const sdkURL = pathToFileURL(join(config.sdk_path, "dist/index.js"));
  const { createAgentSession, createExtensionRuntime, ModelRuntime,
    SessionManager, SettingsManager } = await import(sdkURL);
  const aiManifest = findPackageJSON("@earendil-works/pi-ai", sdkURL);
  if (!aiManifest) throw new Error("Pi model runtime unavailable");
  const { createAssistantMessageEventStream } = await import(
    pathToFileURL(join(dirname(aiManifest), "dist/index.js"))
  );
  const runtime = await ModelRuntime.create({ authPath: join(config.scratch, "auth.json"),
    modelsPath: null, allowModelNetwork: false, refreshOnCreate: false });
  runtime.registerProvider("hebe-source-broker", {
    baseUrl: "http://127.0.0.1:1/never-contacted", api: "openai-completions",
    models: [{ id: config.model, name: config.model, reasoning: true, input: ["text"],
      contextWindow: config.context_window ?? 272000, maxTokens: config.max_tokens ?? 16384,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 } }],
  });
  await runtime.setRuntimeApiKey("hebe-source-broker", "credential-free-broker-placeholder");
  const model = runtime.getModel("hebe-source-broker", config.model);
  const createSession = async (options) => {
    if (!options || Object.keys(options).some((key) => !["systemPrompt", "tools"].includes(key)) ||
        typeof options.systemPrompt !== "string" || !options.systemPrompt.trim() ||
        (options.tools != null && !Array.isArray(options.tools))) {
      throw new Error("createSession accepts only systemPrompt and custom tools");
    }
    const customTools = options.tools || [];
    const loader = {
      getExtensions: () => ({ extensions: [], errors: [], runtime: createExtensionRuntime() }),
      getSkills: () => ({ skills: [], diagnostics: [] }),
      getPrompts: () => ({ prompts: [], diagnostics: [] }),
      getThemes: () => ({ themes: [], diagnostics: [] }), getAgentsFiles: () => ({ agentsFiles: [] }),
      getSystemPrompt: () => options.systemPrompt, getSystemPromptSource: () => undefined,
      getAppendSystemPrompt: () => [], getAppendSystemPromptSources: () => [],
      extendResources: () => { throw new Error("Ambient discovery unavailable"); }, reload: async () => {},
    };
    const { session } = await createAgentSession({ cwd: config.scratch, agentDir: config.scratch,
      modelRuntime: runtime, model, thinkingLevel: config.thinking_level,
      resourceLoader: loader, tools: customTools.map((tool) => tool.name), customTools,
      sessionManager: SessionManager.inMemory(config.scratch),
      settingsManager: SettingsManager.inMemory({
        compaction: { enabled: config.auto_compaction, keepRecentTokens: config.compaction_keep_recent_tokens },
        retry: { enabled: false }, transport: "sse",
      }),
    });
    session.agent.streamFunction = (_model, context) => {
      const stream = createAssistantMessageEventStream();
      rpc("model", { context }).then((message) => {
        stream.push({ type: "done", reason: message.stopReason, message });
        stream.end(message);
      }).catch(() => {
        const message = { role: "assistant", content: [], api: "openai-completions",
          provider: "hebe-source-broker", model: config.model, stopReason: "error",
          errorMessage: "Trusted model broker refused the request", timestamp: Date.now(),
          usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
            cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } } };
        stream.push({ type: "error", reason: "error", error: message }); stream.end(message);
      });
      return stream;
    };
    sessions.push(session);
    return session;
  };
  if (config.linux_boundary) {
    // A static/secure-exec interpreter can ignore LD_PRELOAD. Witness the
    // actual kernel policy before any candidate import or paid model call.
    const { execFileSync } = await import("node:child_process");
    const { writeFileSync } = await import("node:fs");
    const { createConnection } = await import("node:net");
    const denied = (operation) => {
      try { operation(); return false; }
      catch (error) { return ["EPERM", "EACCES", "EROFS"].includes(error.code); }
    };
    const noProcess = denied(() => execFileSync(process.execPath, ["--version"],
      { stdio: "pipe", timeout: 1000 }));
    const noRootWrite = denied(() => writeFileSync("/hebe-preflight-write", "canary"));
    const noNetwork = await new Promise((resolve) => {
      const socket = createConnection({ host: "127.0.0.1", port: 9 });
      socket.on("error", (error) => resolve(["EPERM", "EACCES"].includes(error.code)));
      socket.on("connect", () => { socket.destroy(); resolve(false); });
    });
    if (!noProcess || !noRootWrite || !noNetwork || process.env.HEBE_SOURCE_TOKEN) {
      throw new Error("Linux source kernel isolation preflight failed");
    }
  }
  if (config.preflight) {
    const session = await createSession({ systemPrompt: "No model call during preflight.", tools: [] });
    await session.dispose();
    emit({ type: "preflight_complete" });
  } else {
    // Console output is debug-only, never part of the trusted model/score transcript.
    console.log = (...args) => emit({ type: "log", text: args.map(String).join(" ").slice(0, 4096) });
    const candidate = await import(pathToFileURL(join(config.source_root, config.entrypoint)));
    if (typeof candidate.default !== "function") throw new Error("Entrypoint needs a default function");
    emit({ type: "loaded" });
    await candidate.default(Object.freeze({ input: config.public_input, createSession,
      submit: (answer) => rpc("submit", { answer }),
      log: (text) => emit({ type: "log", text: String(text).slice(0, 4096) }),
    }));
    emit({ type: "complete" });
  }
} catch (error) {
  emit({ type: "error", error_type: String(error?.name || "Error").slice(0, 80),
    message: String(error?.message || "").slice(0, 4000) });
  process.exitCode = 1;
} finally {
  for (const session of sessions) { try { await session.dispose(); } catch {} }
  input.close();
}

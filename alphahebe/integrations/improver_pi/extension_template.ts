import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

// Substituted by the runner before the session starts. The tool server and
// session token bind this Pi session to exactly one improver campaign.
const TOOL_BASE_URL = "__TOOL_BASE_URL__";
const SESSION_TOKEN = "__SESSION_TOKEN__";
const ALLOWED_TOOLS = new Set([
  "observe",
  "capabilities",
  "submit",
  "status",
  "cancel",
  "diagnose",
]);

async function callTool(name: string, args: unknown): Promise<string> {
  const response = await fetch(`${TOOL_BASE_URL}/tool/${name}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Improver-Session": SESSION_TOKEN,
    },
    body: JSON.stringify(args ?? {}),
  });
  return response.text();
}

export default function (pi: ExtensionAPI) {
  // Restricted tool permissions: the improver may only act through the
  // registered improver tools; every other tool call is blocked.
  pi.on("tool_call", async (event) => {
    if (!ALLOWED_TOOLS.has(event.toolName)) {
      return {
        block: true,
        reason:
          "The improver agent may only use the registered improver tools " +
          "(observe, capabilities, diagnose, submit, status, cancel).",
      };
    }
  });

  pi.registerTool({
    name: "observe",
    label: "Observe",
    description:
      "Fetch the current optimization-visible observation of the target run: " +
      "validity, errors, permitted measurements and their current values.",
    parameters: Type.Object({}),
    async execute() {
      return { content: [{ type: "text", text: await callTool("observe", {}) }] };
    },
  });

  pi.registerTool({
    name: "capabilities",
    label: "Capabilities",
    description:
      "List the improvement methods available for this run, their " +
      "prerequisites, configuration requirements and availability reasons.",
    parameters: Type.Object({}),
    async execute() {
      return { content: [{ type: "text", text: await callTool("capabilities", {}) }] };
    },
  });

  pi.registerTool({
    name: "diagnose",
    label: "Diagnose",
    description:
      "Run one bounded diagnostic operation (e.g. rerun_measurement) with " +
      "explicit parameters and its own budget; returns the refreshed observation.",
    parameters: Type.Object({
      operation: Type.String({ description: "The diagnostic operation name." }),
      parameters_json: Type.Optional(
        Type.String({ description: "Operation parameters as a JSON object string." }),
      ),
      budget_json: Type.String({
        description:
          "Diagnostic budget as a JSON string: improver_calls, wall_seconds, diagnostics.",
      }),
    }),
    async execute(_toolCallId, params) {
      let parsedParameters: unknown = params.parameters_json ?? {};
      let parsedBudget: unknown = params.budget_json;
      try {
        if (typeof parsedParameters === "string") parsedParameters = JSON.parse(parsedParameters);
        if (typeof parsedBudget === "string") parsedBudget = JSON.parse(parsedBudget);
      } catch {
        // The server will reject the malformed payload explicitly.
      }
      return {
        content: [
          {
            type: "text",
            text: await callTool("diagnose", {
              operation: params.operation,
              parameters: parsedParameters,
              budget: parsedBudget,
            }),
          },
        ],
      };
    },
  });

  pi.registerTool({
    name: "submit",
    label: "Submit plan",
    description:
      "Submit one improvement plan (improve_model or improve_harness only). " +
      "plan_json is the complete plan object serialized as a JSON string.",
    parameters: Type.Object({
      plan_json: Type.String({
        description:
          "The improvement plan as a JSON string: action, parent_version_id, " +
          "method, rationale, evidence_refs, configuration, budget, validation.",
      }),
    }),
    async execute(_toolCallId, params) {
      let parsed: unknown = params.plan_json;
      if (typeof parsed === "string") {
        try {
          parsed = JSON.parse(parsed);
        } catch {
          // The server will reject the malformed payload explicitly.
        }
      }
      return { content: [{ type: "text", text: await callTool("submit", parsed) }] };
    },
  });

  pi.registerTool({
    name: "status",
    label: "Job status",
    description: "Fetch the durable status of a submitted improvement job.",
    parameters: Type.Object({
      job_id: Type.String({ description: "The job identifier returned by submit." }),
    }),
    async execute(_toolCallId, params) {
      return {
        content: [{ type: "text", text: await callTool("status", { job_id: params.job_id }) }],
      };
    },
  });

  pi.registerTool({
    name: "cancel",
    label: "Cancel job",
    description: "Request cancellation of a live improvement job.",
    parameters: Type.Object({
      job_id: Type.String({ description: "The job identifier returned by submit." }),
    }),
    async execute(_toolCallId, params) {
      return {
        content: [{ type: "text", text: await callTool("cancel", { job_id: params.job_id }) }],
      };
    },
  });
}

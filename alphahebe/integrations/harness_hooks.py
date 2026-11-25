"""Public, target-specific API guidance for source proposals."""

import json

_GUIDANCE = {
    "pi": """Target: Pi (0.85.1 / 1.5.0 extension API). To append solver guidance:
export default function (pi) {
  pi.on("before_agent_start", async (event) => ({
    systemPrompt: event.systemPrompt + "\\n\\nYour guidance here",
  }));
}
The argument to session_start is a notification, not a mutable agent session.
For tool feedback, use tool_result and return a patch such as
{ content: [...event.content, { type: "text", text: "Your guidance here" }] }
when the intended tool result occurs. Preserve the original result and error state.
The preflight compares actual mock-provider requests before and after the change.
Explain the expected changed request and the event that should trigger it.""",
    "opencode": """Target: OpenCode (1.3.2 plugin API). To append solver guidance:
export default async function () {
  return {
    "experimental.chat.system.transform": async (_input, output) => {
      output.system[0] = (output.system[0] ?? "") + "\\n\\nYour guidance here";
    },
  };
}
Mutate the existing system array in place; do not return a replacement object.
The session.created event is a notification; event.systemPrompt is not consumed.
For tool feedback use tool.execute.after and update output.output in place.
Explain the expected changed request and the event that should trigger it.""",
}


def harness_proposal_objective(objective: str, harness: str) -> str:
    if not isinstance(objective, str) or not objective.strip():
        raise ValueError("objective must be nonempty")
    guidance = _GUIDANCE.get(harness)
    return f"{objective}\n\n{guidance}" if guidance else objective


def pi_prompt_extension(text: str) -> str:
    """Render a fixed Pi hook with candidate text encoded as data."""
    return (
        'export default (pi) => pi.on("before_agent_start", async (event) => {\n'
        f"  const guidance = {json.dumps(text)};\n"
        '  if (guidance) return { systemPrompt: event.systemPrompt + "\\n\\n" + guidance };\n'
        "});\n"
    )

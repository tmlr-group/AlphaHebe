import { buildTask } from "./context.mjs";
import { systemPrompt } from "./prompts.mjs";
import { submissionTools } from "./tools.mjs";
import { runWorkflow } from "./workflow.mjs";

// This is candidate-owned harness application code, not the trusted launcher.
export default async function run({ input, createSession, submit }) {
  const draft = { source: null };
  const session = await createSession({
    systemPrompt,
    tools: submissionTools((source) => { draft.source = source; }),
  });
  try {
    await runWorkflow(session, buildTask(input));
    if (typeof draft.source !== "string" || !draft.source.trim()) {
      throw new Error("The target model did not submit a Python program");
    }
    // The host accepts one final program. A workflow can review multiple drafts
    // locally before making this final submission; scores come only from Diana.
    await submit(draft.source);
  } finally {
    await session.dispose();
  }
}

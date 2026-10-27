import { buildTask } from "./context.mjs";
import { systemPrompt } from "./prompts.mjs";
import { collectProgram, submissionTools } from "./tools.mjs";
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
    const source = collectProgram(session.messages, draft.source);
    // The host accepts one final program. A workflow can review multiple drafts
    // locally before making this final submission; scores come only from Diana.
    await submit(source);
  } finally {
    await session.dispose();
  }
}

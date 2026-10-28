export function collectProgram(messages, savedDraft) {
  const history = Array.isArray(messages) ? messages : [];
  const userIndex = history.findLastIndex((message) => message.role === "user");
  const assistantIndex = history.findLastIndex((message) => message.role === "assistant");
  const assistant = history[assistantIndex];
  // A stored tool draft is not evidence that a later failed turn completed.
  if (userIndex < 0 || assistantIndex <= userIndex || assistant.stopReason !== "stop") {
    throw new Error("The target model did not finish with a successful terminal answer");
  }
  // Explicit review prompts start a new turn. Never prefer an earlier turn's
  // draft over the current answer, even when the old tool call succeeded.
  if (savedDraft && typeof savedDraft.source === "string" && savedDraft.source.trim()) {
    for (let index = userIndex + 1; index < assistantIndex; index++) {
      const message = history[index];
      const call = message.role === "assistant" && Array.isArray(message.content)
        ? message.content.find((block) => block.type === "toolCall" &&
          block.name === "submit_answer" && block.id === savedDraft.toolCallId &&
          block.arguments?.text === savedDraft.source)
        : null;
      if (call && history.slice(index + 1, assistantIndex).some((result) =>
        result.role === "toolResult" && result.toolCallId === call.id &&
        result.toolName === "submit_answer" && result.isError === false)) {
        return savedDraft.source;
      }
    }
  }
  const text = Array.isArray(assistant.content)
    ? assistant.content.filter((block) => block.type === "text").map((block) => block.text).join("\n")
    : "";
  if (!text.trim()) throw new Error("The target model did not return a Python program");
  return text;
}

export function submissionTools(saveDraft) {
  return [{
    name: "submit_answer",
    label: "Submit Python source",
    description: "Save a complete Python program for independent execution and scoring.",
    parameters: {
      type: "object",
      properties: { text: { type: "string" } },
      required: ["text"],
      additionalProperties: false,
    },
    execute: async (toolCallId, args) => {
      if (typeof toolCallId !== "string" || !toolCallId ||
          typeof args.text !== "string" || !args.text.trim()) {
        throw new Error("Submit complete nonempty Python source");
      }
      saveDraft({ source: args.text, toolCallId });
      return {
        content: [{ type: "text", text: "Draft stored. Independent scoring has not run." }],
        details: { draft_saved: true },
      };
    },
  }];
}

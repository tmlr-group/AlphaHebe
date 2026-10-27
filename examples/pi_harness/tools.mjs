export function collectProgram(messages, savedDraft) {
  const assistant = Array.isArray(messages)
    ? [...messages].reverse().find((message) => message.role === "assistant")
    : null;
  // A stored tool draft is not evidence that a later failed turn completed.
  if (!assistant || assistant.stopReason !== "stop") {
    throw new Error("The target model did not finish with a successful terminal answer");
  }
  if (typeof savedDraft === "string" && savedDraft.trim()) return savedDraft;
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
    execute: async (_id, args) => {
      if (typeof args.text !== "string" || !args.text.trim()) {
        throw new Error("Submit complete nonempty Python source");
      }
      saveDraft(args.text);
      return {
        content: [{ type: "text", text: "Draft stored. Independent scoring has not run." }],
        details: { draft_saved: true },
      };
    },
  }];
}

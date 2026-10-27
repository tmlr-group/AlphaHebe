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

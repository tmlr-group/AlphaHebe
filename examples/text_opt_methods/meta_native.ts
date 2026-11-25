export default function (pi) {
  pi.on("before_agent_start", async (event) => ({
    systemPrompt: event.systemPrompt + "\nKeep the final response concise.",
  }));
}

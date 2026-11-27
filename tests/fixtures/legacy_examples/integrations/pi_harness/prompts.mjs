export const systemPrompt = `Solve the public task by producing complete Python source.
Preserve the exact requested interface and use only installed dependencies.
The generated program runs offline in a separate candidate sandbox. Do not read
private files or credentials, use networking, spawn processes, or alter scoring.
Use submit_answer to provide source without Markdown fences. Your answer is
scored only by the independent original verifier; never invent a score.`;

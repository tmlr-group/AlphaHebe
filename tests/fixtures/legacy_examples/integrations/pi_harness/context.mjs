export function buildTask(input) {
  if (!input || typeof input.problem !== "string" || !input.problem.trim()) {
    throw new Error("The harness requires a nonempty public problem");
  }
  return input.problem;
}

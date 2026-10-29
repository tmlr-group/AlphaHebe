export async function runWorkflow(session, publicTask) {
  // A source optimizer can change this actual control flow, for example by
  // adding a bounded checking turn, rather than only changing prompt strings.
  await session.prompt(publicTask);
}

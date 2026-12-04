// Pi's Codex provider requires OAuth-shaped credentials, not an API-key entry.
// Expose only an already-valid access token; refresh and mutation are forbidden.
export function readOnlyCodexCredentials(accessToken) {
  const claims = JSON.parse(Buffer.from(accessToken.split(".")[1], "base64url").toString());
  if (!Number.isFinite(claims.exp) || claims.exp * 1000 <= Date.now() + 300000) {
    throw new Error("Codex access token lacks the required five-minute validity margin");
  }
  const credential = { type: "oauth", access: accessToken, expires: claims.exp * 1000 };
  return {
    read: async (provider) => provider === "openai-codex" ? { ...credential } : undefined,
    list: async () => [{ providerId: "openai-codex", type: "oauth" }],
    modify: async () => { throw new Error("Codex token refresh is disabled in this read-only session"); },
    delete: async () => { throw new Error("Codex credential mutation is disabled"); },
  };
}

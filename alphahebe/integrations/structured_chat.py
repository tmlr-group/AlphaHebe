"""Structured source proposals for OpenAI-compatible chat models.

This is an alternative to the tool-using Codex proposer for models that can
return JSON reliably but cannot drive the Codex tool protocol. The existing
source materializer and controller remain the authority for candidate validity.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict
from urllib.parse import urlsplit

from alphahebe.methods.meta_harness.contracts import CodeProposal, ProposalRequest

_INSTRUCTIONS = """Propose exactly one source mutation for the stated objective.
Use only the supplied population, public training observations, and frontier.
Choose an existing population key as parent. Return one JSON object with exactly
these keys: parent, files, rationale. The files object must include the exact
same relative paths as that parent and complete replacement text for each file.
Make the smallest coherent, task-general change supported by the observations.
Do not invent scores, claim unperformed local checks, include benchmark answers,
or use held-out/evaluator-private information. The controller will validate and
evaluate the proposal independently. Return JSON only, without Markdown.
"""


class StructuredChatCodeProposer:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_seconds: float = 300,
        max_tokens: int = 8192,
        client=None,
    ):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Proposer endpoint must be HTTP(S) without credentials or query")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Proposer model is required")
        if not isinstance(api_key_env, str) or not api_key_env.isidentifier():
            raise ValueError("Credential environment name is invalid")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int | float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Proposer timeout must be positive and finite")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("Proposer max_tokens must be a positive integer")
        self.model = model
        self.timeout = float(timeout_seconds)
        self.max_tokens = max_tokens
        self.identity = {
            "proposer": "structured_chat",
            "endpoint_digest": hashlib.sha256(base_url.encode()).hexdigest(),
            "model": model,
            "api_key_env": api_key_env,
            "max_tokens": max_tokens,
            "timeout_seconds": self.timeout,
            "instructions_digest": hashlib.sha256(_INSTRUCTIONS.encode()).hexdigest(),
        }
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=base_url,
                api_key=os.environ.get(api_key_env) or "EMPTY",
                max_retries=0,
                timeout=self.timeout,
            )
        self._client = client

    def propose(self, request: ProposalRequest) -> CodeProposal:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _INSTRUCTIONS},
                {"role": "user", "content": json.dumps(asdict(request), ensure_ascii=False)},
            ],
            temperature=0,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
            timeout=self.timeout,
        )
        if len(response.choices) != 1 or response.choices[0].finish_reason != "stop":
            raise ValueError("Structured-chat proposer did not complete one response")
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise ValueError("Structured-chat proposal has no JSON text")
        try:
            proposal = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("Structured-chat proposal is not valid JSON") from exc
        if not isinstance(proposal, dict) or set(proposal) != {"parent", "files", "rationale"}:
            raise ValueError("Structured-chat proposal must contain parent, files, rationale")
        parent = proposal["parent"]
        if not isinstance(parent, str) or parent not in request.population:
            raise ValueError("Structured-chat proposal selected an unknown parent")
        files = proposal["files"]
        if not isinstance(files, dict) or set(files) != set(request.population[parent]):
            raise ValueError("Structured-chat proposal must preserve the parent file set")
        if not all(isinstance(content, str) for content in files.values()):
            raise ValueError("Structured-chat proposal file contents must be text")
        rationale = proposal["rationale"]
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("Structured-chat proposal requires a rationale")
        return CodeProposal(
            parent=parent,
            files=files,
            rationale=rationale,
            interaction={"transport": "structured_chat", "response_id": response.id},
        )

    def close(self) -> None:
        self._client.close()

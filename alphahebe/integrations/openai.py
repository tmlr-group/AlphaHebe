"""OpenAI-compatible optimizer-model transport, not a target agent runtime.

Target harnesses still execute through AlphaDiana. This narrow transport supplies
reflection/proposal calls to methods, with ordered bounded batches and observations.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from alphahebe.integrations._chat_request import request_json
from alphahebe.search.sampling import MessageLLMError, MessageLLMResult

_MAX_RESPONSE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class TransportCapabilities:
    batch_execution: str
    max_concurrency: int


class OpenAIMessageLLM:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 0,
        max_tokens: int = 1024,
        request_timeout_s: float = 60,
        max_concurrency: int = 1,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
        client=None,
    ):
        for name, value in (("max_tokens", max_tokens), ("max_concurrency", max_concurrency)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not model or not base_url or not api_key_env.isidentifier():
            raise ValueError("Model, endpoint and credential environment name are required")
        if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be non-negative and finite")
        if reasoning_effort is not None and (
            not isinstance(reasoning_effort, str) or not reasoning_effort.strip()
        ):
            raise ValueError("reasoning_effort must be a nonempty string")
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean or null")
        if enable_thinking is not None and reasoning_effort is not None:
            raise ValueError("Use enable_thinking or reasoning_effort, not both")
        self._reasoning_effort = reasoning_effort
        self._enable_thinking = enable_thinking
        self._timeout = self._positive_timeout(request_timeout_s)
        self._model, self._temperature, self._max_tokens = model, temperature, max_tokens
        self.capabilities = TransportCapabilities(
            "client_concurrent" if max_concurrency > 1 else "sequential",
            max_concurrency,
        )
        self.run_identity = {
            "transport": "openai-compatible",
            "endpoint_digest": hashlib.sha256(base_url.encode()).hexdigest(),
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "request_timeout_s": self._timeout,
            "max_concurrency": max_concurrency,
            "api_key_env": api_key_env,
            "automatic_retries": 0,
        }
        if reasoning_effort is not None:
            self.run_identity["reasoning_effort"] = reasoning_effort
        if enable_thinking is not None:
            self.run_identity["enable_thinking"] = enable_thinking
        self._physical_attempts = 1 if client is None else "UNKNOWN"
        self._base_url, self._api_key_env = base_url, api_key_env
        if client is None:
            from openai.types.chat import ChatCompletion

            self._response_type = ChatCompletion
            self.run_identity.update(
                execution="owned-http-process-v1", max_response_bytes=_MAX_RESPONSE_BYTES
            )
        self._client = client

    @staticmethod
    def _positive_timeout(value):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("timeout_s must be positive and finite")
        return float(value)

    def propose(self, messages):
        return self.propose_with_timeout(messages, timeout_s=self._timeout)

    def propose_with_timeout(self, messages, *, timeout_s):
        return self.propose_observed_with_timeout(messages, timeout_s=timeout_s).text

    def propose_batch(self, messages):
        return self.propose_batch_with_timeout(messages, timeout_s=self._timeout)

    def propose_batch_with_timeout(self, messages, *, timeout_s):
        return [
            item.text
            for item in self.propose_batch_observed_with_timeout(messages, timeout_s=timeout_s)
        ]

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        return self.propose_batch_observed_with_timeout([messages], timeout_s=timeout_s)[0]

    def propose_batch_observed_with_timeout(self, messages, *, timeout_s):
        batch = list(messages)
        timeout = min(self._timeout, self._positive_timeout(timeout_s))
        if not batch:
            return []
        queued = time.monotonic()
        deadline = queued + timeout

        def request(message):
            started = time.monotonic()
            remaining = deadline - started
            if remaining <= 0:
                raise TimeoutError("Optimizer request expired while queued")
            payload = {
                "model": self._model,
                "messages": message,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
            }
            if self._reasoning_effort is not None:
                payload["reasoning_effort"] = self._reasoning_effort
            if self._enable_thinking is not None:
                template = {"chat_template_kwargs": {"enable_thinking": self._enable_thinking}}
                if self._client is not None:
                    payload["extra_body"] = template
                else:
                    payload.update(template)
            if self._client is not None:
                response = self._client.chat.completions.create(**payload, timeout=remaining)
            else:
                record = request_json(
                    url=self._base_url.rstrip("/") + "/chat/completions",
                    request=payload,
                    credential=os.environ.get(self._api_key_env) or "EMPTY",
                    timeout=remaining,
                    max_bytes=_MAX_RESPONSE_BYTES,
                    ambient_proxy=True,
                )
                if record["status"] == "interrupted":
                    raise TimeoutError(record["message"])
                if record["status"] != "complete":
                    raise MessageLLMError(record["message"])
                response = self._response_type.model_validate(record["result"])
            completed = time.monotonic()
            if completed > deadline:
                raise TimeoutError("Optimizer request completed after its deadline")
            if len(response.choices) != 1:
                raise MessageLLMError("Optimizer response must have exactly one choice")
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise MessageLLMError("Optimizer completion was truncated")
            if choice.finish_reason != "stop":
                raise MessageLLMError("Optimizer completion stopped without a final answer")
            text = choice.message.content
            if not isinstance(text, str) or not text.strip():
                raise MessageLLMError("Optimizer completion has no visible text")
            return MessageLLMResult(
                text.strip(),
                uuid.uuid4().hex,
                {
                    "physical_attempts": self._physical_attempts,
                    "batch_execution": self.capabilities.batch_execution,
                    "provider_usage": (
                        response.usage.model_dump(mode="json")
                        if getattr(response, "usage", None) is not None
                        else None
                    ),
                    "request_timing": {
                        "dispatch_started_monotonic_s": started,
                        "completed_monotonic_s": completed,
                        "queue_s": started - queued,
                        "service_s": completed - started,
                    },
                },
            )

        with ThreadPoolExecutor(max_workers=self.capabilities.max_concurrency) as pool:
            results = list(pool.map(request, batch))
        elapsed = time.monotonic() - queued
        return [
            replace(
                item,
                backend_metadata={
                    **item.backend_metadata,
                    "batch_timing": {"elapsed_s": elapsed},
                },
            )
            for item in results
        ]

    def close(self):
        if self._client is not None:
            self._client.close()

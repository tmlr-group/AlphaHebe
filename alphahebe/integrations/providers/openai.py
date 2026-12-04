"""OpenAI-compatible optimizer-model transport, not a target agent runtime.

Target harnesses still execute through AlphaDiana. This narrow transport supplies
reflection/proposal calls to methods, with ordered bounded batches and observations.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from types import SimpleNamespace

from alphahebe.integrations._internal._chat_request import request_json
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMError, MessageLLMResult

_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_TOKENIZE_RETRIES = 2
_TRANSIENT_TOKENIZE_STATUS = {408, 429, 500, 502, 503, 504}


class _OwnedChatClient:
    """Keep default optimizer HTTP inside the existing owned-process boundary."""

    def __init__(self, base_url, api_key_env):
        from httpx import URL

        self.base_url = URL(base_url)
        self.api_key_env = api_key_env
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def post(self, url, *, cast_to=dict, body, options):
        record = request_json(
            url=str(url),
            request=body,
            credential=os.environ.get(self.api_key_env) or "EMPTY",
            timeout=options["timeout"],
            max_bytes=_MAX_RESPONSE_BYTES,
            ambient_proxy=True,
        )
        if record["status"] == "interrupted":
            raise TimeoutError(record["message"])
        if record["status"] != "complete":
            error = MessageLLMError(record["message"])
            status = re.search(r"Chat HTTP (\d{3})", record["message"])
            if status:
                error.status_code = int(status.group(1))
            raise error
        return record["result"]

    def create(self, **payload):
        from openai.types.chat import ChatCompletion

        timeout = payload.pop("timeout")
        payload.update(payload.pop("extra_body", {}))
        result = self.post(
            str(self.base_url).rstrip("/") + "/chat/completions",
            body=payload,
            options={"timeout": timeout},
        )
        return ChatCompletion.model_validate(result)

    def close(self):
        pass


@dataclass(frozen=True)
class TransportCapabilities:
    batch_execution: str
    max_concurrency: int


def validate_context_window(context_window, max_tokens):
    if context_window is not None and (
        type(context_window) is not int or context_window <= max_tokens
    ):
        raise ValueError("context_window must be an integer greater than every output cap")


def check_request_context(
    client,
    *,
    model,
    messages,
    context_window,
    max_tokens,
    timeout,
    extra_body,
    reasoning_effort,
    output_budget="fixed",
):
    """Count the actual server chat template; never silently truncate observations.

    Configuring a context window requires the serving provider's /tokenize API.
    Generation remains on the configured chat endpoint; this is a preflight only.
    """
    if context_window is None:
        return max_tokens
    body = {
        "model": model,
        "messages": messages,
        "add_generation_prompt": True,
        **extra_body,
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    counted = _count_request_tokens(client, body, timeout)
    count = counted.get("count")
    if type(count) is not int or count < 0:
        raise ValueError("Provider /tokenize must return a non-negative integer count")
    if output_budget == "remaining_context":
        capacity = counted.get("max_model_len")
        if type(capacity) is not int or capacity < context_window or count >= context_window:
            raise ValueError("Insufficient serving context or no output space remains")
        return context_window - count
    if count + max_tokens > context_window:
        raise ValueError(
            f"Optimizer context exceeded: input={count}, output_cap={max_tokens}, "
            f"context_window={context_window}; input was not truncated"
        )
    return max_tokens


def _count_request_tokens(client, body, timeout):
    url = str(client.base_url.copy_with(path="/tokenize"))
    deadline = time.monotonic() + timeout if timeout is not None else None
    for retry in range(_TOKENIZE_RETRIES + 1):
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            raise TimeoutError("Optimizer deadline expired before tokenization")
        try:
            return client.post(url, cast_to=dict, body=body, options={"timeout": remaining})
        except Exception as exc:
            # /tokenize is read-only; no chat generation is repeated by this loop.
            if (
                getattr(exc, "status_code", None) not in _TRANSIENT_TOKENIZE_STATUS
                or retry == _TOKENIZE_RETRIES
            ):
                raise
            delay = 2**retry
            headers = getattr(getattr(exc, "response", None), "headers", {})
            retry_after = headers.get("retry-after")
            if isinstance(retry_after, str) and retry_after.isdigit():
                delay = max(delay, int(retry_after))
            if delay > 60:
                raise
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise TimeoutError(
                    "Optimizer deadline would expire during tokenization retry"
                ) from exc
            time.sleep(delay)


class OpenAIMessageLLM:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        temperature: float = 0,
        max_tokens: int | None = None,
        request_timeout_s: float | None = 60,
        max_concurrency: int = 1,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
        thinking_token_budget: int | None = None,
        response_format: str | None = None,
        max_attempts_per_round: int = 1,
        retry_max_tokens: int | None = None,
        context_window: int | None = None,
        output_budget: str = "fixed",
        top_p: float | None = None,
        generation_seed: int | None = None,
        thinking_format: str | None = None,
        max_transient_retries: int = 0,
        allow_missing_output: bool = False,
        client=None,
    ):
        if output_budget not in {"fixed", "remaining_context"}:
            raise ValueError("Unsupported output_budget")
        if output_budget == "remaining_context":
            if max_tokens is not None or retry_max_tokens is not None or context_window is None:
                raise ValueError(
                    "remaining_context requires context_window and forbids fixed output caps"
                )
            max_tokens = context_window
        elif max_tokens is None:
            max_tokens = 1024
        if top_p is not None and (type(top_p) not in (int, float) or not 0 < top_p <= 1):
            raise ValueError("top_p must be in(0,1]")
        if generation_seed is not None and (
            type(generation_seed) is not int or not 0 <= generation_seed <= 2**53 - 1
        ):
            raise ValueError("generation_seed must be a nonnegative safe integer")
        if thinking_format not in {None, "chat-template"}:
            raise ValueError("Unsupported thinking_format")
        if (
            enable_thinking is not None
            and reasoning_effort is not None
            and thinking_format != "chat-template"
        ):
            raise ValueError(
                "Thinking configuration conflicts: use enable_thinking or reasoning_effort, "
                "not both; "
                "explicit chat-template owns both"
            )
        if thinking_format == "chat-template" and (
            enable_thinking is None or reasoning_effort is None
        ):
            raise ValueError("chat-template requires explicit thinking and reasoning effort")
        if type(max_transient_retries) is not int or not 0 <= max_transient_retries <= 10:
            raise ValueError("Invalid max_transient_retries")
        self._output_budget, self._top_p, self._generation_seed = (
            output_budget,
            top_p,
            generation_seed,
        )
        self._thinking_format, self._max_transient_retries = (
            thinking_format,
            max_transient_retries,
        )
        for name, value in (
            ("max_tokens", max_tokens),
            ("max_concurrency", max_concurrency),
        ):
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
        self._reasoning_effort = reasoning_effort
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("enable_thinking must be a boolean or None")
        if thinking_token_budget is not None:
            if type(thinking_token_budget) is not int or not 0 < thinking_token_budget < max_tokens:
                raise ValueError("thinking_token_budget must be positive and less than max_tokens")
            if enable_thinking is not True:
                raise ValueError("thinking_token_budget requires enable_thinking=true")
        if enable_thinking is True and reasoning_effort == "none":
            raise ValueError("enable_thinking=true conflicts with reasoning_effort=none")
        if response_format is not None and response_format != "json_object":
            raise ValueError("response_format must be json_object or None")
        if type(max_attempts_per_round) is not int or not 1 <= max_attempts_per_round <= 10:
            raise ValueError("max_attempts_per_round must be an integer from 1 to 10")
        if max_attempts_per_round > 1:
            if response_format != "json_object":
                raise ValueError("truncation retries require response_format=json_object")
            if output_budget == "fixed" and (
                type(retry_max_tokens) is not int or retry_max_tokens < max_tokens
            ):
                raise ValueError("retry_max_tokens must be an integer at least max_tokens")
        elif retry_max_tokens is not None:
            raise ValueError("retry_max_tokens requires max_attempts_per_round > 1")
        self._enable_thinking = enable_thinking
        self._thinking_token_budget = thinking_token_budget
        self._response_format = response_format
        if type(allow_missing_output) is not bool:
            raise TypeError("allow_missing_output must be a boolean")
        self._allow_missing_output = allow_missing_output
        self._max_attempts = max_attempts_per_round
        self._retry_max_tokens = retry_max_tokens
        validate_context_window(
            context_window,
            0
            if output_budget == "remaining_context"
            else max(max_tokens, retry_max_tokens or max_tokens),
        )
        self._context_window = context_window
        self._timeout = self._optional_timeout(request_timeout_s)
        self._model, self._temperature, self._max_tokens = (
            model,
            temperature,
            max_tokens,
        )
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
            "output_budget": output_budget,
            "top_p": top_p,
            "generation_seed": generation_seed,
            "thinking_format": thinking_format,
            "max_transient_retries": max_transient_retries,
            "request_timeout_s": self._timeout,
            "max_concurrency": max_concurrency,
            "api_key_env": api_key_env,
            "automatic_retries": 0,
            "enable_thinking": enable_thinking,
            "thinking_token_budget": thinking_token_budget,
            "response_format": response_format,
            "max_attempts_per_round": max_attempts_per_round,
            "retry_max_tokens": retry_max_tokens,
            "context_window": context_window,
            "proposal_failure_policy": "json_output_rejections_v1",
            "truncation_retry_policy": "shorter_complete_json_feedback_v1",
        }
        if allow_missing_output:
            self.run_identity["allow_missing_output"] = True
        if reasoning_effort is not None:
            self.run_identity["reasoning_effort"] = reasoning_effort
        if enable_thinking is None:
            self.run_identity.pop("enable_thinking")
        self._physical_attempts = 1 if client is None else "UNKNOWN"
        if client is None:
            client = _OwnedChatClient(base_url, api_key_env)
            self.run_identity.update(
                execution="owned-http-process-v1", max_response_bytes=_MAX_RESPONSE_BYTES
            )
        self._client = client

    @staticmethod
    def _optional_timeout(value):
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("timeout_s must be positive and finite or None")
        return float(value)

    def _create_with_retries(self, *, attempts, deadline, **kwargs):
        for retry in range(self._max_transient_retries + 1):
            if deadline is not None:
                kwargs["timeout"] = deadline - time.monotonic()
                if kwargs["timeout"] <= 0:
                    raise TimeoutError("Optimizer deadline expired before retry")
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                transient = status in {408, 429} or isinstance(status, int) and 500 <= status <= 599
                transient = (
                    transient
                    or isinstance(exc, (ConnectionError, TimeoutError))
                    or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}
                )
                if not transient or retry == self._max_transient_retries:
                    raise
                attempts.append(
                    {
                        "transport_error": type(exc).__name__,
                        "status": status,
                        "max_tokens": kwargs["max_tokens"],
                        "retry": retry + 1,
                    }
                )
                delay = min(2**retry, 8)
                if deadline is not None and time.monotonic() + delay >= deadline:
                    raise TimeoutError("No retry fits the optimizer deadline") from exc
                time.sleep(delay)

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
        outer_timeout = self._optional_timeout(timeout_s)
        caps = [value for value in (self._timeout, outer_timeout) if value is not None]
        timeout = min(caps) if caps else None
        if not batch:
            return []
        queued = time.monotonic()
        deadline = queued + timeout if timeout is not None else None

        def request(message):
            started = time.monotonic()
            working_messages = list(message)
            attempts = []
            text = ""
            outcome = "completed"
            for attempt in range(1, self._max_attempts + 1):
                remaining = deadline - time.monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("Optimizer request expired while queued")
                limit = (
                    self._max_tokens
                    if attempt == 1 or self._output_budget == "remaining_context"
                    else self._retry_max_tokens
                )
                extra_body = {}
                if self._enable_thinking is not None:
                    extra_body["chat_template_kwargs"] = {"enable_thinking": self._enable_thinking}
                if self._thinking_token_budget is not None:
                    extra_body["thinking_token_budget"] = self._thinking_token_budget
                if self._thinking_format == "chat-template":
                    extra_body["chat_template_kwargs"].update(
                        preserve_thinking=True, reasoning_effort=self._reasoning_effort
                    )
                limit = check_request_context(
                    self._client,
                    model=self._model,
                    messages=working_messages,
                    context_window=self._context_window,
                    max_tokens=limit,
                    timeout=remaining,
                    extra_body=extra_body,
                    reasoning_effort=self._reasoning_effort
                    if self._thinking_format != "chat-template"
                    else None,
                    output_budget=self._output_budget,
                )
                remaining = deadline - time.monotonic() if deadline is not None else None
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("Optimizer request expired during context validation")
                response = self._create_with_retries(
                    attempts=attempts,
                    deadline=deadline,
                    model=self._model,
                    messages=working_messages,
                    temperature=self._temperature,
                    max_tokens=limit,
                    **({"top_p": self._top_p} if self._top_p is not None else {}),
                    **(
                        {"seed": self._generation_seed} if self._generation_seed is not None else {}
                    ),
                    timeout=remaining,
                    **(
                        {"reasoning_effort": self._reasoning_effort}
                        if self._reasoning_effort is not None
                        and self._thinking_format != "chat-template"
                        else {}
                    ),
                    **(
                        {"response_format": {"type": self._response_format}}
                        if self._response_format is not None
                        else {}
                    ),
                    **({"extra_body": extra_body} if extra_body else {}),
                )
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError("Optimizer request completed after its deadline")
                if len(response.choices) != 1:
                    raise MessageLLMError("Optimizer response must have exactly one choice")
                choice = response.choices[0]
                usage = getattr(response, "usage", None)
                attempts.append(
                    {
                        "attempt": attempt,
                        "max_tokens": limit,
                        "finish_reason": choice.finish_reason,
                        "usage": {
                            key: getattr(usage, key, None)
                            for key in (
                                "prompt_tokens",
                                "completion_tokens",
                                "total_tokens",
                            )
                        },
                    }
                )
                if choice.finish_reason == "length":
                    if self._max_attempts == 1 and not self._allow_missing_output:
                        raise MessageLLMError("Optimizer completion was truncated")
                    if attempt < self._max_attempts:
                        working_messages = [
                            *working_messages,
                            {
                                "role": "user",
                                "content": "The previous attempt exhausted its output budget "
                                "without a complete proposal. "
                                "Return a shorter, complete JSON object. "
                                "Do not repeat the partial response, "
                                "copy feedback, or add explanatory prose outside JSON.",
                            },
                        ]
                        continue
                    outcome = "no_proposal"
                    break
                if choice.finish_reason != "stop":
                    if (
                        self._response_format == "json_object"
                        and choice.finish_reason == "content_filter"
                    ):
                        outcome = "no_proposal"
                        attempts[-1]["rejection_reason"] = "content_filter"
                        break
                    if self._allow_missing_output and choice.finish_reason in {
                        "tool_calls",
                        "function_call",
                    }:
                        outcome = "no_proposal"
                        attempts[-1]["rejection_reason"] = "unexpected_tool_request"
                        break
                    raise MessageLLMError("Optimizer completion stopped without a final answer")
                if getattr(choice.message, "refusal", None):
                    if self._response_format == "json_object":
                        outcome = "no_proposal"
                        attempts[-1]["rejection_reason"] = "refusal"
                        break
                    raise MessageLLMError("Optimizer refused the requested proposal")
                text = choice.message.content
                if not isinstance(text, str) or not text.strip():
                    if self._response_format == "json_object" or self._allow_missing_output:
                        text = ""
                        outcome = "no_proposal"
                        attempts[-1]["rejection_reason"] = "missing_final_text"
                        break
                    raise MessageLLMError("Optimizer completion has no visible text")
                text = text.strip()
                break
            completed = time.monotonic()
            if deadline is not None and completed > deadline:
                raise TimeoutError("Optimizer request completed after its deadline")
            return MessageLLMResult(
                text,
                uuid.uuid4().hex,
                {
                    "physical_attempts": (
                        len(attempts) if self._physical_attempts == 1 else "UNKNOWN"
                    ),
                    "outcome": outcome,
                    "attempts": attempts,
                    "provider_usage": (
                        usage.model_dump(mode="json")
                        if usage is not None and hasattr(usage, "model_dump")
                        else None
                    ),
                    "batch_execution": self.capabilities.batch_execution,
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
        self._client.close()

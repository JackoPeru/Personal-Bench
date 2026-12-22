"""OpenAI-compatible local API adapter with genuine SSE timing and tool-call assembly."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from backend.core.catalog import estimate_tokens, reference_answer


def _valid_token_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _redact_secret(value: Any, secret: str) -> Any:
    """Prevent an untrusted provider from echoing our credential into stored data."""
    if not secret:
        return value
    if isinstance(value, str):
        return value.replace(secret, "[REDACTED]")
    if isinstance(value, list):
        return [_redact_secret(item, secret) for item in value]
    if isinstance(value, dict):
        return {key: _redact_secret(item, secret) for key, item in value.items()}
    return value


def _bounded_utf8(value: Any, max_bytes: int = 4096) -> str:
    """Bound persisted diagnostics in bytes, not Unicode code points."""
    return str(value).encode("utf-8", errors="replace")[:max_bytes].decode(
        "utf-8", errors="ignore"
    )


def _redacted_preview(value: Any, secret: str, max_bytes: int = 4096) -> str:
    """Redact the complete provider value before cutting a diagnostic boundary."""
    return _bounded_utf8(_redact_secret(value, secret), max_bytes)


def _utf8_tail(value: str, max_bytes: int) -> str:
    data = value.encode("utf-8", errors="replace")
    return data[-max_bytes:].decode("utf-8", errors="ignore")


_REASONING_TAIL_BYTES = 8192


class _ReasoningBuffer:
    """Keep a bounded, credential-redacted tail across arbitrary SSE chunks."""

    def __init__(self, secret: str):
        self.secret = secret
        self.pending = ""
        self.tail = ""
        self.byte_count = 0

    def append(self, text: str) -> None:
        if not text:
            return
        self.byte_count += len(text.encode("utf-8", errors="replace"))
        text = self.pending + text
        self.pending = ""
        if self.secret:
            text = text.replace(self.secret, "[REDACTED]")
            # Hold a possible credential prefix until the next chunk arrives.
            for size in range(min(len(self.secret) - 1, len(text)), 0, -1):
                if self.secret.startswith(text[-size:]):
                    self.pending, text = text[-size:], text[:-size]
                    break
        self.tail = _utf8_tail(self.tail + text, _REASONING_TAIL_BYTES)

    def finish(self) -> str:
        # A partial credential at the cutoff must not be exposed either.
        return _utf8_tail(self.tail + ("[REDACTED]" if self.pending else ""),
                          _REASONING_TAIL_BYTES)


def _reasoning_text(message: dict) -> str:
    value = message.get("reasoning_content")
    if value is None or value == "":
        value = message.get("reasoning")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ProviderError("Malformed provider reasoning")
    return value


def _safe_error_raw(value: Any, secret: str) -> str:
    """Never retain fragments of an echoed credential on failed responses."""
    return "[REDACTED]" if secret and value else _bounded_utf8(value)


_CONTEXT_ERROR_HINT = re.compile(
    r"maximum context|context length|context window|context size|too many tokens|"
    r"prompt (?:is )?too long|exceeds? (?:the )?(?:model )?(?:context|token)|"
    r"token(?:s)? (?:exceed|limit)|input length exceeds",
    re.IGNORECASE,
)


def _safe_http_error(value: str, secret: str) -> str:
    """Keep context-limit classification without retaining arbitrary server text."""
    if not secret:
        return _bounded_utf8(value, 500)
    if _CONTEXT_ERROR_HINT.search(value):
        return "Provider exceeded maximum context length [REDACTED]"
    return "Provider HTTP error [REDACTED]"


def _safe_sse_event(payload: str) -> str:
    """Retain only trusted-frame metadata, never raw deltas.

    SSE can split a secret across separate content deltas or escape it as JSON
    unicode. Whole-string replacement on each raw frame cannot protect either.
    """
    try:
        data = json.loads(payload)
    except (ValueError, TypeError):
        return '{"frame":"malformed_sse_json"}'
    if not isinstance(data, dict):
        return '{"frame":"malformed_sse_shape"}'
    summary: dict[str, Any] = {"frame": "sse"}
    choices = data.get("choices")
    if isinstance(choices, list):
        safe_choices = []
        for choice in choices[:16]:
            if not isinstance(choice, dict):
                continue
            info: dict[str, Any] = {}
            if type(choice.get("index")) is int:
                info["index"] = choice["index"]
            reason = choice.get("finish_reason")
            if reason in ("stop", "length", "tool_calls", "content_filter", "function_call"):
                info["finish_reason"] = reason
            elif reason is not None:
                info["finish_reason"] = "other"
            safe_choices.append(info)
        summary["choices"] = safe_choices
    if data.get("error"):
        summary["error"] = True
    if isinstance(data.get("usage"), dict):
        summary["usage"] = {
            key: data["usage"][key]
            for key in ("prompt_tokens", "completion_tokens")
            if _valid_token_count(data["usage"].get(key))
        }
    return _bounded_utf8(json.dumps(summary, separators=(",", ":")))


class ProviderError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, *,
                 raw_content: str = "", last_sse_event: str = ""):
        super().__init__(message)
        self.status_code = status_code
        # Diagnostic fields are bounded and redacted again at the provider
        # boundary, before a runner can persist them in SQLite.
        self.raw_content = _bounded_utf8(raw_content)
        self.last_sse_event = _bounded_utf8(last_sse_event)


@dataclass
class Completion:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    duration: float = 0.0
    ttft: float | None = None
    finish_reason: str | None = None
    token_source: str = "estimated"
    streamed: bool = False
    last_sse_event: str = ""
    reasoning_content: str = field(default="", repr=False)
    _reasoning_bytes: int = field(default=0, init=False, repr=False)

    def metrics(self, prompt: str = "") -> dict:
        input_count = self.usage.get("prompt_tokens")
        output_count = self.usage.get("completion_tokens")
        source = ("synthetic" if self.token_source == "synthetic" else
                  "provider" if _valid_token_count(input_count) and _valid_token_count(output_count) else "estimated")
        input_count = input_count if _valid_token_count(input_count) else estimate_tokens(prompt)
        if not _valid_token_count(output_count):
            output_count = estimate_tokens(self.content) if self.content else 0
            reasoning_bytes = self._reasoning_bytes or len(self.reasoning_content.encode("utf-8", errors="replace"))
            if reasoning_bytes:
                output_count += (reasoning_bytes + 2) // 3
            if self.tool_calls:
                output_count += estimate_tokens(json.dumps(self.tool_calls))
            output_count = max(1, output_count)
        return {
            "prompt_tokens": input_count,
            "completion_tokens": output_count,
            "token_source": source,
            "duration": self.duration,
            "ttft": self.ttft,
            "output_tps": (output_count / (self.duration - self.ttft)
                           if self.ttft is not None and self.duration > self.ttft else None),
            "streamed": self.streamed,
            "finish_reason": self.finish_reason,
        }


def chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if not value.startswith(("http://", "https://")):
        raise ProviderError("Endpoint must use http:// or https://")
    return value + ("/chat/completions" if value.endswith("/v1") else "/v1/chat/completions")


def models_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if not value.startswith(("http://", "https://")):
        raise ProviderError("Invalid API base URL")
    return value + ("/models" if value.endswith("/v1") else "/v1/models")


class OpenAIProvider:
    def __init__(self, model: dict):
        self.model = dict(model)
        self.url = chat_url(model["base_url"])
        self.name = model.get("provider_model") or model.get("name")
        self.headers = {"Content-Type": "application/json"}
        if model.get("api_key"):
            self.headers["Authorization"] = f"Bearer {model['api_key']}"

    async def complete(self, prompt: str = "", **kwargs) -> Completion:
        """Enforce a wall-clock deadline, including servers that drip data indefinitely."""
        timeout = float(kwargs.get("timeout", 120))
        secret = self.model.get("api_key") or ""
        try:
            completion = await asyncio.wait_for(self._complete_impl(prompt=prompt, **kwargs), timeout=timeout)
            completion.content = _redact_secret(completion.content, secret)
            completion.tool_calls = _redact_secret(completion.tool_calls, secret)
            completion.reasoning_content = _redact_secret(completion.reasoning_content, secret)
            completion.last_sse_event = _redacted_preview(completion.last_sse_event, secret)
            return completion
        except asyncio.TimeoutError as exc:
            raise ProviderError(f"Provider absolute timeout after {timeout}s") from exc
        except ProviderError as exc:
            masked = _redact_secret(str(exc), secret)
            raw = _safe_error_raw(exc.raw_content, secret)
            event = _redacted_preview(exc.last_sse_event, secret)
            if masked != str(exc) or raw != exc.raw_content or event != exc.last_sse_event:
                raise ProviderError(masked, exc.status_code,
                                    raw_content=raw, last_sse_event=event) from exc
            raise

    async def _complete_impl(
        self, prompt: str = "", *, messages: list[dict] | None = None, temperature: float = 0,
        max_tokens: int = 1024, timeout: float = 120, tools: list[dict] | None = None,
        stream: bool = True, seed: int | None = None, top_p: float | None = None,
        top_k: int | None = None, min_p: float | None = None,
        reasoning_effort: str | None = None, enable_thinking: bool | None = None,
    ) -> Completion:
        secret = self.model.get("api_key") or ""
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": self.name, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": stream}
        # Use model defaults only when the run did not freeze an override.
        for key, value in (
            ("top_p", top_p), ("top_k", top_k), ("min_p", min_p),
            ("reasoning_effort", reasoning_effort), ("enable_thinking", enable_thinking),
        ):
            configured = self.model.get(key) if value is None else value
            if configured is not None and not (key == "reasoning_effort" and configured == "none"):
                body[key] = configured
        if seed is not None and self.model.get("send_seed", False):
            body["seed"] = seed
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if stream:
            body["stream_options"] = {"include_usage": True}
        first = time.perf_counter()
        result = Completion(streamed=stream)
        reasoning = _ReasoningBuffer(secret)
        fragments: dict[int, dict] = {}
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=min(15, timeout)), trust_env=False) as client:
                if not stream:
                    response = await client.post(self.url, json=body, headers=self.headers)
                    if response.status_code >= 400:
                        raise ProviderError(_safe_http_error(response.text, secret), response.status_code)
                    data = response.json()
                    reasoning.append(self._apply_nonstream(result, data))
                else:
                    for attempt in range(2):
                        async with client.stream("POST", self.url, json=body, headers=self.headers) as response:
                            if response.status_code >= 400:
                                # Several OpenAI-compatible servers implement SSE but
                                # do not recognize stream_options.include_usage.
                                # Retry once without that optional parameter.
                                error_body = (await response.aread()).decode(errors="replace")
                                if (attempt == 0 and response.status_code in {400, 422}
                                        and "stream_options" in body and "stream_options" in error_body.lower()):
                                    body.pop("stream_options")
                                    continue
                                raise ProviderError(_safe_http_error(error_body, secret), response.status_code)
                            payload_lines: list[str] = []
                            async for line in response.aiter_lines():
                                if line.startswith("data:"):
                                    payload_lines.append(line[5:].strip())
                                if line == "" and payload_lines:
                                    payload = "\n".join(payload_lines)
                                    payload_lines.clear()
                                    if payload == "[DONE]":
                                        break
                                    reasoning.append(self._apply_stream(result, payload, fragments, first))
                            if payload_lines:
                                if payload_lines != ["[DONE]"]:
                                    reasoning.append(self._apply_stream(result, "\n".join(payload_lines), fragments, first))
                            break
                    if result.finish_reason is None:
                        raise ProviderError("SSE stream ended without finish_reason; response is incomplete")
        except ProviderError as exc:
            if not exc.raw_content:
                exc.raw_content = _safe_error_raw(result.content, secret)
            if not exc.last_sse_event:
                exc.last_sse_event = _redacted_preview(result.last_sse_event, secret)
            raise
        except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
            detail = f"Provider timeout after {timeout}s" if secret else f"Provider timeout after {timeout}s: {exc}"
            raise ProviderError(detail,
                                raw_content=_safe_error_raw(result.content, secret),
                                last_sse_event=_redacted_preview(result.last_sse_event, secret)) from exc
        except (httpx.HTTPError, OSError, ValueError) as exc:
            detail = (f"Provider transport/protocol error: {type(exc).__name__}" if secret
                      else f"Provider transport/protocol error: {exc}")
            raise ProviderError(detail,
                                raw_content=_safe_error_raw(result.content, secret),
                                last_sse_event=_redacted_preview(result.last_sse_event, secret)) from exc
        if result.finish_reason == "content_filter":
            raise ProviderError(f"Provider completion truncated or filtered: finish_reason={result.finish_reason}")
        result.duration = max(0, time.perf_counter() - first)
        result._reasoning_bytes = reasoning.byte_count
        if result.finish_reason == "length":
            result.reasoning_content = reasoning.finish()
        result.tool_calls = [fragments[k] for k in sorted(fragments)] if fragments else result.tool_calls
        if result.finish_reason == "tool_calls" and not result.tool_calls and not result.content:
            raise ProviderError("Provider indicated tool_calls but supplied no tool calls")
        if stream and not result.content and not result.tool_calls and result.finish_reason != "length":
            raise ProviderError("Empty SSE completion: no content or tool calls")
        return result

    @staticmethod
    def _apply_nonstream(result: Completion, data: dict) -> str:
        if not isinstance(data, dict):
            raise ProviderError("Malformed non-stream JSON: expected response object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError("No choices in provider response")
        msg = choices[0].get("message", {})
        if not isinstance(msg, dict):
            raise ProviderError("Malformed provider message")
        result.content = msg.get("content") or ""
        if not isinstance(result.content, str):
            raise ProviderError("Malformed provider content")
        result.tool_calls = msg.get("tool_calls") or []
        if not isinstance(result.tool_calls, list):
            raise ProviderError("Malformed provider tool calls")
        result.finish_reason = choices[0].get("finish_reason")
        result.usage = data.get("usage") or {}
        if not isinstance(result.usage, dict):
            result.usage = {}
        return _reasoning_text(msg)

    @staticmethod
    def _apply_stream(result: Completion, payload: str, fragments: dict[int, dict], start: float) -> str:
        result.last_sse_event = _safe_sse_event(payload)
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Malformed SSE JSON frame: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError("Malformed SSE JSON frame: expected object")
        if data.get("error"):
            detail = ("SSE error: maximum context length exceeded"
                      if _CONTEXT_ERROR_HINT.search(str(data["error"])) else "SSE error from provider")
            raise ProviderError(detail)
        if isinstance(data.get("usage"), dict):
            result.usage = data["usage"]
        choices = data.get("choices") or []
        if not isinstance(choices, list):
            raise ProviderError("Malformed SSE choices array")
        reasoning_parts = []
        for choice in choices:
            if not isinstance(choice, dict):
                raise ProviderError("Malformed SSE choice object")
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                raise ProviderError("Malformed SSE delta object")
            text = delta.get("content")
            if text is not None and not isinstance(text, str):
                raise ProviderError("Malformed SSE content delta")
            reasoning = _reasoning_text(delta)
            if reasoning:
                reasoning_parts.append(reasoning)
            # Thinking tokens are output too: start TTFT at the first emitted
            # token, not at the later (possibly empty) visible answer.
            if reasoning and result.ttft is None:
                result.ttft = time.perf_counter() - start
            if isinstance(text, str) and text:
                if result.ttft is None:
                    result.ttft = time.perf_counter() - start
                result.content += text
            tool_calls = delta.get("tool_calls") or []
            if not isinstance(tool_calls, list):
                raise ProviderError("Malformed SSE tool_calls delta")
            for call in tool_calls:
                if not isinstance(call, dict):
                    raise ProviderError("Malformed SSE tool call")
                try:
                    index = int(call.get("index", 0))
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ProviderError("Malformed SSE tool call index") from exc
                if index < 0 or index > 1024:
                    raise ProviderError("Malformed SSE tool call index")
                if result.ttft is None:
                    result.ttft = time.perf_counter() - start
                entry = fragments.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if call.get("id"):
                    # Most providers send the ID only in the first delta. Some
                    # local servers repeat the complete ID in later deltas.
                    # Both patterns identify the same call.
                    fragment = str(call["id"])
                    if not entry["id"]:
                        entry["id"] = fragment
                    elif fragment == entry["id"] or fragment.startswith(entry["id"]):
                        entry["id"] = fragment
                    else:
                        entry["id"] += fragment
                func = call.get("function") or {}
                if not isinstance(func, dict):
                    raise ProviderError("Malformed SSE function delta")
                if func.get("name"):
                    name = str(func["name"])
                    previous = entry["function"]["name"]
                    if not previous or name.startswith(previous):
                        entry["function"]["name"] = name
                    elif name != previous:
                        entry["function"]["name"] += name
                if func.get("arguments"):
                    if not isinstance(func["arguments"], str):
                        raise ProviderError("Malformed SSE function arguments")
                    incoming = func["arguments"]
                    previous = entry["function"]["arguments"]
                    # A few providers resend the full accumulated argument JSON
                    # in consecutive deltas. Distinguish it from ordinary chunks
                    # by requiring a JSON-container prefix.
                    if previous.lstrip().startswith(("{", "[")) and incoming.startswith(previous):
                        entry["function"]["arguments"] = incoming
                    else:
                        entry["function"]["arguments"] += incoming
            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]
        return "".join(reasoning_parts)


async def discover_models(base_url: str, api_key: str | None = None, timeout: float = 8) -> list[str]:
    """Discover model IDs with an absolute deadline and bounded untrusted data."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limit_bytes, limit_models, limit_name_bytes = 1024 * 1024, 1024, 512

    async def fetch() -> list[str]:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            async with client.stream("GET", models_url(base_url), headers=headers) as response:
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(content) + len(chunk) > limit_bytes:
                        raise ProviderError("Model discovery response exceeds size limit")
                    content.extend(chunk)
        try:
            payload = json.loads(content)
        except (UnicodeError, ValueError) as exc:
            raise ProviderError("Malformed model discovery response") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ProviderError("Malformed model discovery data")
        models = payload["data"]
        if len(models) > limit_models:
            raise ProviderError("Model discovery returned too many models")
        names: list[str] = []
        for model in models:
            if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                raise ProviderError("Malformed model discovery entry")
            name = model["id"]
            if len(name.encode("utf-8", errors="replace")) > limit_name_bytes:
                raise ProviderError("Model discovery name exceeds size limit")
            if name:
                names.append(name)
        return names

    try:
        return await asyncio.wait_for(fetch(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        raise ProviderError("Model discovery absolute timeout") from exc


class MockProvider:
    """CPU-only system integration. Synthetic responses are always labelled synthetic."""

    def __init__(self, model: dict):
        self.model = model

    async def complete(self, prompt: str = "", *, case: dict | None = None, **kwargs: Any) -> Completion:
        if case is None:
            text = "NOEMA synthetic mock response"
        else:
            text = reference_answer(case)
        await asyncio.sleep(0)
        return Completion(content=text, duration=0.001, ttft=0.0001, finish_reason="stop", streamed=False,
                          usage={"prompt_tokens": estimate_tokens(prompt), "completion_tokens": estimate_tokens(text)}, token_source="synthetic")


def make_provider(model: dict) -> OpenAIProvider | MockProvider:
    return MockProvider(model) if model.get("base_url") == "mock://local" else OpenAIProvider(model)

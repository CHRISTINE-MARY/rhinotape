"""Core data models and exceptions for rhinotape."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TapeMode(str, Enum):
    """Controls how rhinotape records or replays HTTP interactions."""

    ONCE = "once"  # Replay if cassette exists; otherwise record and save.
    REPLAY = "replay"  # Strict offline replay; fail if cassette or interaction missing.
    RECORD = "record"  # Always hit live network and overwrite cassette.
    NEW_EPISODES = "new_episodes"  # Replay existing matches; record and append new requests.
    NONE = "none"  # Passthrough without recording or replaying.

    @classmethod
    def coerce(cls, value: TapeMode | str) -> TapeMode:
        if isinstance(value, cls):
            return value
        try:
            return cls(value.lower())
        except ValueError as exc:
            valid = ", ".join(m.value for m in cls)
            raise ValueError(f"Invalid tape mode {value!r}. Expected one of: {valid}") from exc


class TapeError(Exception):
    """Base exception for rhinotape."""


class TapeNotFoundError(TapeError):
    """Raised in replay mode when the expected cassette file does not exist."""


class CorruptCassetteError(TapeError):
    """Raised when a cassette file cannot be parsed or has an unsupported schema."""


class UnmatchedRequestError(TapeError):
    """Raised when an outgoing request does not match any recorded interaction."""

    def __init__(
        self,
        message: str,
        *,
        incoming: RecordedRequest | None = None,
        closest: RecordedRequest | None = None,
        diff_text: str = "",
    ) -> None:
        super().__init__(message)
        self.incoming = incoming
        self.closest = closest
        self.diff_text = diff_text


class TapeAssertionError(AssertionError, TapeError):
    """Raised when a tape assertion (budget, tokens, tool calls) fails."""


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    return value


def _require_non_neg_finite_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field_name} must be a finite number >= 0.0, got {value!r}")
    return fval


def _stream_object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _nonempty_stream_string(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _stream_event_has_content(event_type: str, payload: dict[str, Any]) -> bool | None:
    """Classify provider events. Unrecognized types use the generic stream heuristic."""
    if event_type in {
        "ping",
        "keepalive",
        "heartbeat",
        "error",
        "message_start",
        "message_delta",
        "message_stop",
        "content_block_stop",
        "message-start",
        "message-end",
        "content-end",
        "tool-call-end",
        "citation-start",
        "citation-end",
    }:
        return False

    if event_type.startswith("response."):
        if event_type == "response.output_item.added":
            item = _stream_object(payload.get("item"))
            return item.get("type") in ("function_call", "custom_tool_call") and (
                _nonempty_stream_string(item.get("name"))
            )
        if event_type == "response.image_generation_call.partial_image":
            return _nonempty_stream_string(payload.get("partial_image_b64"))
        return event_type.endswith(".delta") and _nonempty_stream_string(payload.get("delta"))

    if event_type == "content_block_start":
        block = _stream_object(payload.get("content_block"))
        if block.get("type") in ("tool_use", "server_tool_use"):
            return _nonempty_stream_string(block.get("name"))
        return any(_nonempty_stream_string(block.get(key)) for key in ("text", "thinking"))
    if event_type == "content_block_delta":
        delta = _stream_object(payload.get("delta"))
        return any(
            _nonempty_stream_string(delta.get(key)) for key in ("text", "thinking", "partial_json")
        )

    if event_type in {
        "content-start",
        "content-delta",
        "tool-plan-delta",
        "tool-call-start",
        "tool-call-delta",
    }:
        delta = _stream_object(payload.get("delta"))
        message = _stream_object(delta.get("message"))
        if event_type in ("content-start", "content-delta"):
            return _nonempty_stream_string(_stream_object(message.get("content")).get("text"))
        if event_type == "tool-plan-delta":
            return _nonempty_stream_string(message.get("tool_plan"))
        tool_call = _stream_object(message.get("tool_calls"))
        function = _stream_object(tool_call.get("function"))
        return any(_nonempty_stream_string(function.get(key)) for key in ("name", "arguments"))

    return None


def is_meaningful_stream_chunk(text: str) -> bool:
    """Return True if a streamed chunk carries actual token/content data rather than keepalives."""
    event_name = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            event_name = ""
            continue
        if line.startswith(":"):
            continue
        lower = line.lower()
        if lower.startswith(("id:", "retry:")):
            continue
        if lower.startswith("event:"):
            event_name = line[6:].strip()
            continue
        payload = line[5:].strip() if lower.startswith("data:") else line
        if not payload or payload == "[DONE]":
            continue
        if not payload.startswith("{"):
            return True
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return True
        if not isinstance(obj, dict):
            return True
        event_type = obj.get("type")
        if not isinstance(event_type, str) or not event_type:
            event_type = event_name
        has_content = _stream_event_has_content(event_type, obj)
        if has_content is not None:
            if has_content:
                return True
            continue
        choices = obj.get("choices")
        if isinstance(choices, list):
            if not choices:
                continue
            has_choice_token = False
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                if choice.get("text"):
                    has_choice_token = True
                    break
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if any(
                        bool(delta.get(k))
                        for k in (
                            "content",
                            "reasoning_content",
                            "reasoning",
                            "tool_calls",
                            "function_call",
                            "refusal",
                            "audio",
                        )
                    ):
                        has_choice_token = True
                        break
                elif "message" in choice:
                    has_choice_token = True
                    break
            if has_choice_token:
                return True
            continue
        return True
    return False


def compute_ttft_from_chunks(
    chunks: Sequence[str],
    delays_ms: Sequence[float],
) -> float | None:
    """Compute cumulative TTFT (ms) up to and including the first meaningful content chunk."""
    if not chunks or len(chunks) != len(delays_ms):
        return None
    elapsed = 0.0
    for chunk, delay in zip(chunks, delays_ms, strict=True):
        if math.isfinite(delay) and delay >= 0.0:
            elapsed += float(delay)
        if is_meaningful_stream_chunk(chunk):
            return round(elapsed, 2)
    return None


def _validate_headers(raw_headers: Any) -> dict[str, str]:
    if raw_headers is None:
        return {}
    if not isinstance(raw_headers, dict):
        raise TypeError(f"headers must be a dict or None, got {type(raw_headers).__name__}")
    if not raw_headers:
        return {}
    if all(type(k) is str and type(v) is str for k, v in raw_headers.items()):
        return dict(raw_headers)
    return {str(k): str(v) for k, v in raw_headers.items()}


@dataclass(frozen=True)
class ToolCall:
    """Normalized representation of a single LLM tool/function call."""

    name: str
    arguments: dict[str, Any] | str = field(default_factory=dict)
    call_id: str | None = None
    _arguments_were_null: bool = field(default=False, repr=False, compare=False, kw_only=True)

    def to_dict(self) -> dict[str, Any]:
        # Preserve the serialized value covered by legacy cassette signatures.
        arguments = None if self._arguments_were_null and self.arguments == {} else self.arguments
        return {
            "name": self.name,
            "arguments": arguments,
            "call_id": self.call_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        if not isinstance(data, dict):
            raise TypeError(f"ToolCall must be a dict, got {type(data).__name__}")
        raw_call_id = data.get("call_id")
        raw_arguments = data.get("arguments", {})
        return cls(
            name=str(data["name"]),
            arguments={} if raw_arguments is None else raw_arguments,
            call_id=None if raw_call_id is None else str(raw_call_id),
            _arguments_were_null=raw_arguments is None,
        )


@dataclass(frozen=True)
class Usage:
    """Normalized token usage for an LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0

    def __add__(self, other: object) -> Usage:
        """Combine the token counts from two calls."""
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }
        if self.cached_input_tokens:
            payload["cached_input_tokens"] = self.cached_input_tokens
        if self.cache_creation_tokens:
            payload["cache_creation_tokens"] = self.cache_creation_tokens
        if self.reasoning_tokens:
            payload["reasoning_tokens"] = self.reasoning_tokens
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Usage:
        if not isinstance(data, dict):
            raise TypeError(f"Usage must be a dict, got {type(data).__name__}")
        if not data:
            return _ZERO_USAGE
        in_tok = _require_int(data.get("input_tokens", 0), "input_tokens")
        out_tok = _require_int(data.get("output_tokens", 0), "output_tokens")
        cached_tok = _require_int(data.get("cached_input_tokens", 0), "cached_input_tokens")
        create_tok = _require_int(data.get("cache_creation_tokens", 0), "cache_creation_tokens")
        reason_tok = _require_int(data.get("reasoning_tokens", 0), "reasoning_tokens")
        if not (in_tok or out_tok or cached_tok or create_tok or reason_tok):
            return _ZERO_USAGE
        return cls(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_input_tokens=cached_tok,
            cache_creation_tokens=create_tok,
            reasoning_tokens=reason_tok,
        )


_ZERO_USAGE = Usage()


@dataclass(frozen=True)
class LLMCallSummary:
    """Extracted LLM-level metadata for a single recorded HTTP interaction."""

    provider: str = "unknown"
    model: str | None = None
    usage: Usage = field(default_factory=Usage)
    estimated_cost_usd: float = 0.0
    tool_calls: tuple[ToolCall, ...] = ()
    text: str = ""
    thinking: str = ""
    is_stream: bool = False
    ttft_ms: float | None = None
    tokens_per_second: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "usage": self.usage.to_dict(),
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "text": self.text,
            "is_stream": self.is_stream,
        }
        if self.thinking:
            payload["thinking"] = self.thinking
        if self.ttft_ms is not None:
            payload["ttft_ms"] = round(self.ttft_ms, 2)
        if self.tokens_per_second is not None:
            payload["tokens_per_second"] = round(self.tokens_per_second, 2)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMCallSummary:
        if not isinstance(data, dict):
            raise TypeError(f"LLMCallSummary must be a dict, got {type(data).__name__}")
        raw_usage = data.get("usage")
        raw_cost = data.get("estimated_cost_usd", 0.0)
        if isinstance(raw_cost, bool):
            raise TypeError("estimated_cost_usd must be a number, got bool")
        raw_tool_calls = data.get("tool_calls", [])
        if not isinstance(raw_tool_calls, list):
            raise TypeError("tool_calls must be a list")
        raw_model = data.get("model")
        raw_ttft = data.get("ttft_ms")
        ttft_ms = (
            _require_non_neg_finite_float(raw_ttft, "ttft_ms") if raw_ttft is not None else None
        )
        raw_tps = data.get("tokens_per_second")
        tokens_per_second = (
            _require_non_neg_finite_float(raw_tps, "tokens_per_second")
            if raw_tps is not None
            else None
        )
        return cls(
            provider=str(data.get("provider", "unknown")),
            model=None if raw_model is None else str(raw_model),
            usage=_ZERO_USAGE if raw_usage is None else Usage.from_dict(raw_usage),
            estimated_cost_usd=float(raw_cost),
            tool_calls=tuple(ToolCall.from_dict(tc) for tc in raw_tool_calls)
            if raw_tool_calls
            else (),
            text=str(data.get("text", "")),
            thinking=str(data.get("thinking", "")),
            is_stream=bool(data.get("is_stream", False)),
            ttft_ms=ttft_ms,
            tokens_per_second=tokens_per_second,
        )


@dataclass(frozen=True)
class RecordedRequest:
    """Sanitized HTTP request saved inside a cassette."""

    method: str
    url: str
    headers: dict[str, str]
    body: Any
    fingerprint: str
    body_encoding: str = "json"  # "json" | "text" | "base64" | "empty"

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "url": self.url,
            "headers": self.headers,
            "body": self.body,
            "fingerprint": self.fingerprint,
            "body_encoding": self.body_encoding,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordedRequest:
        if not isinstance(data, dict):
            raise TypeError(f"RecordedRequest must be a dict, got {type(data).__name__}")
        body = data.get("body")
        raw_encoding = data.get("body_encoding")
        default_enc = (
            "empty" if body is None else ("json" if isinstance(body, (dict, list)) else "text")
        )
        return cls(
            method=str(data["method"]),
            url=str(data["url"]),
            headers=_validate_headers(data.get("headers")),
            body=body,
            fingerprint=str(data["fingerprint"]),
            body_encoding=default_enc if raw_encoding is None else str(raw_encoding),
        )


@dataclass(frozen=True)
class RecordedResponse:
    """Sanitized HTTP response saved inside a cassette."""

    status_code: int
    headers: dict[str, str]
    body: Any
    body_encoding: str = "json"  # "json" | "text" | "base64" | "empty" | "stream"
    stream_chunks: tuple[str, ...] | None = None
    chunk_delays_ms: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status_code": self.status_code,
            "headers": self.headers,
            "body": self.body,
            "body_encoding": self.body_encoding,
        }
        if self.stream_chunks is not None:
            payload["stream_chunks"] = list(self.stream_chunks)
        if self.chunk_delays_ms is not None:
            payload["chunk_delays_ms"] = [round(d, 2) for d in self.chunk_delays_ms]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecordedResponse:
        if not isinstance(data, dict):
            raise TypeError(f"RecordedResponse must be a dict, got {type(data).__name__}")
        body = data.get("body")
        raw_encoding = data.get("body_encoding")
        raw_chunks = data.get("stream_chunks")
        if raw_chunks is not None and not isinstance(raw_chunks, (list, tuple)):
            raise TypeError("stream_chunks must be a list or None")
        chunks = tuple(str(c) for c in raw_chunks) if raw_chunks is not None else None
        raw_delays = data.get("chunk_delays_ms")
        if raw_delays is not None:
            if not isinstance(raw_delays, (list, tuple)):
                raise TypeError("chunk_delays_ms must be a list or None")
            if chunks is None:
                raise ValueError("chunk_delays_ms cannot be set when stream_chunks is None")
            parsed_delays = tuple(
                _require_non_neg_finite_float(d, "chunk_delays_ms item") for d in raw_delays
            )
            if len(parsed_delays) != len(chunks):
                raise ValueError(
                    f"chunk_delays_ms length ({len(parsed_delays)}) must match "
                    f"stream_chunks length ({len(chunks)})"
                )
            chunk_delays_ms: tuple[float, ...] | None = parsed_delays
        else:
            chunk_delays_ms = None
        if chunks is not None:
            default_enc = "stream"
        elif body is None:
            default_enc = "empty"
        elif isinstance(body, (dict, list)):
            default_enc = "json"
        else:
            default_enc = "text"
        return cls(
            status_code=_require_int(data["status_code"], "status_code"),
            headers=_validate_headers(data.get("headers")),
            body=body,
            body_encoding=default_enc if raw_encoding is None else str(raw_encoding),
            stream_chunks=chunks,
            chunk_delays_ms=chunk_delays_ms,
        )


@dataclass(frozen=True)
class Interaction:
    """A single recorded HTTP request/response pair plus parsed LLM metadata."""

    request: RecordedRequest
    response: RecordedResponse
    latency_ms: float = 0.0
    llm: LLMCallSummary = field(default_factory=LLMCallSummary)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request": self.request.to_dict(),
            "response": self.response.to_dict(),
            "latency_ms": round(self.latency_ms, 2),
            "llm": self.llm.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Interaction:
        if not isinstance(data, dict):
            raise TypeError(f"Interaction must be a dict, got {type(data).__name__}")
        raw_latency = data.get("latency_ms", 0.0)
        if isinstance(raw_latency, bool):
            raise TypeError("latency_ms must be a number, got bool")
        raw_llm = data.get("llm")
        return cls(
            request=RecordedRequest.from_dict(data["request"]),
            response=RecordedResponse.from_dict(data["response"]),
            latency_ms=float(raw_latency),
            llm=LLMCallSummary.from_dict({} if raw_llm is None else raw_llm),
        )

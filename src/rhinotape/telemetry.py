"""Live OpenTelemetry GenAI span telemetry, W3C traceparent helpers, and OTLP export."""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rhinotape.models import Interaction

if TYPE_CHECKING:
    from rhinotape.session import TapeSession

__all__ = [
    "GenAISpan",
    "TelemetryCollector",
    "format_w3c_traceparent",
    "parse_w3c_traceparent",
]

_TRACEPARENT_RE = re.compile(r"^\s*00-([0-9a-fA-F]{32})-([0-9a-fA-F]{16})-([0-9a-fA-F]{2})\s*$")
_HEX32_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_HEX16_RE = re.compile(r"^[0-9a-fA-F]{16}$")
_HEX2_RE = re.compile(r"^[0-9a-fA-F]{2}$")


def parse_w3c_traceparent(header: str | None) -> tuple[str, str, str] | None:
    """Parse a W3C `traceparent` header into `(trace_id, parent_span_id, flags)` or None."""
    if not header:
        return None
    m = _TRACEPARENT_RE.match(header)
    if m is None:
        return None
    trace_id, parent_id, flags = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
    if trace_id == "0" * 32 or parent_id == "0" * 16:
        return None
    return trace_id, parent_id, flags


def format_w3c_traceparent(trace_id: str, span_id: str, flags: str = "01") -> str:
    """Format a validated W3C `traceparent` header (`00-<trace_id>-<span_id>-<flags>`)."""
    tid = trace_id.strip().lower()
    sid = span_id.strip().lower()
    fl = flags.strip().lower()
    if not _HEX32_RE.match(tid) or tid == "0" * 32:
        raise ValueError(f"trace_id must be 32 non-zero hex chars, got {trace_id!r}")
    if not _HEX16_RE.match(sid) or sid == "0" * 16:
        raise ValueError(f"span_id must be 16 non-zero hex chars, got {span_id!r}")
    if not _HEX2_RE.match(fl):
        raise ValueError(f"flags must be 2 hex chars, got {flags!r}")
    return f"00-{tid}-{sid}-{fl}"


def _otlp_attr_value(val: Any) -> dict[str, Any]:
    if isinstance(val, bool):
        return {"boolValue": val}
    if isinstance(val, int):
        return {"intValue": val}
    if isinstance(val, float):
        return {"doubleValue": val}
    return {"stringValue": str(val)}


def _encode_otlp_attrs(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": _otlp_attr_value(v)} for k, v in attrs.items() if v is not None]


@dataclass(frozen=True)
class GenAISpan:
    """Recorded OpenTelemetry GenAI semantic span derived from an Interaction."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    attributes: dict[str, Any]
    status_code: str = "OK"
    events: tuple[dict[str, Any], ...] = ()

    def to_otlp_span(self) -> dict[str, Any]:
        span: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": 3,  # SPAN_KIND_CLIENT
            "startTimeUnixNano": str(self.start_time_unix_nano),
            "endTimeUnixNano": str(self.end_time_unix_nano),
            "attributes": _encode_otlp_attrs(self.attributes),
            "status": {"code": 2 if self.status_code == "ERROR" else 1},
        }
        if self.parent_span_id is not None:
            span["parentSpanId"] = self.parent_span_id
        if self.events:
            span["events"] = [
                {
                    "name": ev["name"],
                    "timeUnixNano": str(self.end_time_unix_nano),
                    "attributes": _encode_otlp_attrs(ev["attributes"]),
                }
                for ev in self.events
            ]
        return span

    def to_openinference_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "context": {
                "trace_id": self.trace_id,
                "span_id": self.span_id,
                "parent_span_id": self.parent_span_id,
            },
            "span_kind": "LLM",
            "status_code": self.status_code,
            "start_time_unix_nano": self.start_time_unix_nano,
            "end_time_unix_nano": self.end_time_unix_nano,
            "attributes": {
                "openinference.span.kind": "LLM",
                "llm.model_name": self.attributes.get("gen_ai.request.model"),
                "llm.provider": self.attributes.get("gen_ai.system"),
                "llm.token_count.prompt": self.attributes.get("gen_ai.usage.input_tokens", 0),
                "llm.token_count.completion": self.attributes.get("gen_ai.usage.output_tokens", 0),
                "llm.cost.total": self.attributes.get("gen_ai.rhinotape.cost_usd", 0.0),
                "output.value": self.attributes.get("gen_ai.output.text", ""),
                **self.attributes,
            },
        }


def _extract_traceparent_header(headers: dict[str, str]) -> tuple[str, str, str] | None:
    for k, v in headers.items():
        if k.lower() == "traceparent":
            parsed = parse_w3c_traceparent(v)
            if parsed is not None:
                return parsed
    return None


class TelemetryCollector:
    """Thread-safe GenAI span collector with OTLP JSON, OpenInference JSONL, and tracer bridge."""

    def __init__(
        self,
        *,
        service_name: str = "rhinotape",
        tracer: Any | None = None,
    ) -> None:
        self._service_name = service_name
        self._tracer = tracer
        self._lock = threading.Lock()
        self._spans: list[GenAISpan] = []

    @property
    def spans(self) -> list[GenAISpan]:
        with self._lock:
            return list(self._spans)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    def record_interaction(self, interaction: Interaction, was_recorded: bool) -> GenAISpan:
        """Convert `interaction` into a `GenAISpan`, store it, and forward to optional `tracer`."""
        parsed_tp = _extract_traceparent_header(interaction.request.headers)
        if parsed_tp is not None:
            trace_id, parent_span_id, _ = parsed_tp
        else:
            trace_id = secrets.token_hex(16)
            parent_span_id = None
        span_id = secrets.token_hex(8)

        end_ns = time.time_ns()
        dur_ns = max(1, int(max(0.0, interaction.latency_ms) * 1_000_000.0))
        start_ns = max(0, end_ns - dur_ns)

        llm = interaction.llm
        provider = llm.provider or "unknown"
        model = llm.model or "unknown"
        name = f"chat {model}" if model != "unknown" else f"llm {provider}"

        req_body = interaction.request.body
        req_body_str = (
            req_body
            if isinstance(req_body, str)
            else (json.dumps(req_body, ensure_ascii=False) if req_body is not None else None)
        )
        attrs: dict[str, Any] = {
            "gen_ai.system": provider,
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": llm.usage.input_tokens,
            "gen_ai.usage.output_tokens": llm.usage.output_tokens,
            "gen_ai.usage.cached_input_tokens": llm.usage.cached_input_tokens,
            "gen_ai.usage.cache_creation_tokens": llm.usage.cache_creation_tokens,
            "gen_ai.usage.reasoning_tokens": llm.usage.reasoning_tokens,
            "gen_ai.rhinotape.was_recorded": was_recorded,
            "gen_ai.rhinotape.cost_usd": llm.estimated_cost_usd,
            "gen_ai.rhinotape.is_stream": llm.is_stream,
            "http.request.method": interaction.request.method,
            "url.full": interaction.request.url,
            "http.response.status_code": interaction.response.status_code,
        }
        if llm.ttft_ms is not None:
            attrs["gen_ai.rhinotape.ttft_ms"] = llm.ttft_ms
        if llm.tokens_per_second is not None:
            attrs["gen_ai.rhinotape.tokens_per_second"] = llm.tokens_per_second
        if llm.text:
            attrs["gen_ai.output.text"] = llm.text
        if llm.thinking:
            attrs["gen_ai.output.thinking"] = llm.thinking
        if req_body_str is not None:
            attrs["http.request.body"] = req_body_str

        tool_events = tuple(
            {
                "name": "gen_ai.tool.call",
                "attributes": {
                    "gen_ai.tool.name": tc.name,
                    "gen_ai.tool.call_id": tc.call_id,
                    "gen_ai.tool.arguments": json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in llm.tool_calls
        )
        status_code = "ERROR" if interaction.response.status_code >= 400 else "OK"

        span = GenAISpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name=name,
            start_time_unix_nano=start_ns,
            end_time_unix_nano=end_ns,
            attributes=attrs,
            status_code=status_code,
            events=tool_events,
        )
        with self._lock:
            self._spans.append(span)

        if self._tracer is not None:
            with self._tracer.start_as_current_span(span.name) as ext_span:
                set_attr = getattr(ext_span, "set_attribute", None)
                if callable(set_attr):
                    for ak, av in span.attributes.items():
                        set_attr(ak, av)
        return span

    def make_hook(self) -> Callable[[Interaction, bool], None]:
        """Return a `TapeSession(on_interaction=...)` callback feeding this collector."""

        def _hook(interaction: Interaction, was_recorded: bool) -> None:
            self.record_interaction(interaction, was_recorded)

        return _hook

    def attach(self, session: TapeSession) -> TelemetryCollector:
        """Attach this collector to an existing `TapeSession` (chaining any existing hook)."""
        prev_hook = session.on_interaction
        hook = self.make_hook()
        if prev_hook is None:
            session.on_interaction = hook
        else:

            def _chained(interaction: Interaction, was_recorded: bool) -> None:
                prev_hook(interaction, was_recorded)
                hook(interaction, was_recorded)

            session.on_interaction = _chained
        return self

    def to_otlp_json(self) -> dict[str, Any]:
        """Export collected spans as an OTLP/JSON `resourceSpans` document."""
        spans_snapshot = self.spans
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": self._service_name}}
                        ]
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "rhinotape"},
                            "spans": [sp.to_otlp_span() for sp in spans_snapshot],
                        }
                    ],
                }
            ]
        }

    def export_otlp(self, path: str | Path) -> Path:
        """Atomically write collected spans in OTLP JSON format to `path`."""
        out_path = Path(path)
        _atomic_write(out_path, json.dumps(self.to_otlp_json(), indent=2) + "\n")
        return out_path

    def export_openinference_jsonl(self, path: str | Path) -> Path:
        """Atomically write collected spans in OpenInference JSONL format to `path`."""
        out_path = Path(path)
        spans_snapshot = self.spans
        lines = [
            json.dumps(sp.to_openinference_dict(), ensure_ascii=False) for sp in spans_snapshot
        ]
        _atomic_write(out_path, ("\n".join(lines) + "\n") if lines else "")
        return out_path


def _atomic_write(out_path: Path, text: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(text.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

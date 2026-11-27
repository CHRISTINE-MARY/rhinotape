"""Tests for Wave 16 live GenAI span collector, W3C traceparent, and on_interaction hook."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    GenAISpan,
    TelemetryCollector,
    format_w3c_traceparent,
    import_from_otel,
    parse_w3c_traceparent,
    tape,
)


class _FakeOtelSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attrs: dict[str, Any] = {}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attrs[key] = value


class _FakeOtelTracer:
    def __init__(self) -> None:
        self.recorded: list[_FakeOtelSpan] = []

    @contextmanager
    def start_as_current_span(self, name: str) -> Any:
        sp = _FakeOtelSpan(name)
        self.recorded.append(sp)
        yield sp


def test_w3c_traceparent_helpers() -> None:
    tid = "0af7651916cd43dd8448eb211c80319c"
    sid = "b7ad6b7169203331"
    header = format_w3c_traceparent(tid, sid, "01")
    assert header == f"00-{tid}-{sid}-01"
    assert parse_w3c_traceparent(f"  {header.upper()} ") == (tid, sid, "01")

    assert parse_w3c_traceparent("00-" + ("0" * 32) + "-" + sid + "-01") is None
    assert parse_w3c_traceparent("00-" + tid + "-" + ("0" * 16) + "-01") is None
    assert parse_w3c_traceparent("bad-header") is None

    with pytest.raises(ValueError):
        format_w3c_traceparent("short", sid)
    with pytest.raises(ValueError):
        format_w3c_traceparent(tid, "0" * 16)
    with pytest.raises(ValueError):
        format_w3c_traceparent(tid, sid, "xyz")


def test_live_on_interaction_no_deadlock_otlp_roundtrip_and_tracer(tmp_path: Path) -> None:
    cas_path = tmp_path / "live_otel.tape.json"
    tracer = _FakeOtelTracer()
    collector = TelemetryCollector(service_name="billing-agent", tracer=tracer)

    tid = "4bf92f3577b34da6a3ce929d0e0e4736"
    pid = "00f067aa0ba902b7"

    def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "id": "chatcmpl-1",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Total is $42.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "calc_bill", "arguments": '{"id": 7}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35},
            },
        )

    transport = httpx.MockTransport(mock_handler)
    seen_inside_cb: list[int] = []

    def _safe_cb(inter: Any, recorded: bool) -> None:
        # Must NOT deadlock when accessing session properties acquiring self._lock!
        seen_inside_cb.append(len(sess_rec.interactions))

    with tape(cas_path, mode="record", on_interaction=_safe_cb) as sess_rec:
        collector.attach(sess_rec)
        with httpx.Client(transport=transport) as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"traceparent": f"00-{tid}-{pid}-01"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Invoice #7"}]},
            )

    assert seen_inside_cb == [1]
    assert len(collector.spans) == 1
    sp_rec = collector.spans[0]
    assert isinstance(sp_rec, GenAISpan)
    assert sp_rec.trace_id == tid and sp_rec.parent_span_id == pid
    assert sp_rec.attributes["gen_ai.rhinotape.was_recorded"] is True
    assert len(sp_rec.events) == 1
    assert (
        len(tracer.recorded) == 1 and tracer.recorded[0].attrs["gen_ai.request.model"] == "gpt-4o"
    )

    # Replay also triggers on_interaction with was_recorded=False & supports make_hook()
    replay_collector = TelemetryCollector()
    with tape(cas_path, mode="replay", on_interaction=replay_collector.make_hook()) as sess_rep:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"traceparent": f"00-{tid}-{pid}-01"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Invoice #7"}]},
            )
        assert len(sess_rep.interactions) == 1
    assert len(replay_collector.spans) == 1
    assert replay_collector.spans[0].attributes["gen_ai.rhinotape.was_recorded"] is False

    # OTLP export + roundtrip cleanly back through import_from_otel!
    otlp_path = collector.export_otlp(tmp_path / "trace.otlp.json")
    oi_path = collector.export_openinference_jsonl(tmp_path / "trace.oi.jsonl")
    imported = import_from_otel(otlp_path)
    assert len(imported.interactions) == 1
    assert imported.interactions[0].llm.usage.input_tokens == 25
    assert imported.interactions[0].llm.tool_calls[0].name == "calc_bill"

    oi_row = json.loads(oi_path.read_text(encoding="utf-8").splitlines()[0])
    assert oi_row["span_kind"] == "LLM"
    assert oi_row["attributes"]["llm.token_count.prompt"] == 25

    collector.clear()
    assert collector.spans == []

    # Verify unused CassetteBuilder smoke works with error status too
    err_cas = tmp_path / "err.tape.json"
    CassetteBuilder(err_cas).add_openai_chat("fail", status_code=500, model="gpt-4o").save(err_cas)
    err_col = TelemetryCollector()
    with tape(err_cas, mode="replay", on_interaction=err_col.make_hook()):
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "fail"}]},
            )
    assert err_col.spans[0].status_code == "ERROR"

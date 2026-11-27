"""Tests for W3C traceparent, baggage, and MCP hop continuity auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    TapeAssertionError,
    TapeMode,
    audit_trace_continuity,
    format_w3c_traceparent,
    render_trace_markdown,
    render_trace_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request

TRACE_A = "4bf92f3577b34da6a3ce929d0e0e4736"
TRACE_B = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SPAN_1 = "00f067aa0ba902b7"
SPAN_2 = "b7ad6b7169203331"
SPAN_3 = "c7ad6b7169203332"


def _make_chat_interaction(
    prompt: str,
    *,
    headers: dict[str, str] | None = None,
    resp_headers: dict[str, str] | None = None,
    reply: str = "ok",
) -> Interaction:
    req_body = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": prompt}],
    }
    req_headers = {"content-type": "application/json", **(headers or {})}
    req = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers=req_headers,
        body=req_body,
        fingerprint=fingerprint_request(
            "POST",
            "https://api.openai.com/v1/chat/completions",
            req_body,
        ),
    )
    resp_body = {
        "id": "chatcmpl-trc",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }
    resp = RecordedResponse(
        status_code=200,
        headers={"content-type": "application/json", **(resp_headers or {})},
        body=resp_body,
    )
    return Interaction(
        request=req,
        response=resp,
        latency_ms=12.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o", text=reply),
    )


def _make_mcp_interaction(
    tool_name: str,
    *,
    headers: dict[str, str] | None = None,
    meta: dict[str, str] | None = None,
) -> Interaction:
    params: dict[str, object] = {"name": tool_name, "arguments": {"q": "test"}}
    if meta is not None:
        params["_meta"] = meta
    req_body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}
    req = RecordedRequest(
        method="POST",
        url="https://mcp.example.com/rpc",
        headers={"content-type": "application/json", **(headers or {})},
        body=req_body,
        fingerprint=fingerprint_request(
            "POST",
            "https://mcp.example.com/rpc",
            req_body,
        ),
    )
    resp = RecordedResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body={"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "ok"}]}},
    )
    return Interaction(request=req, response=resp, latency_ms=5.0)


def test_healthy_distributed_trace_with_mcp_and_baggage_passes(tmp_path: Path) -> None:
    tp1 = format_w3c_traceparent(TRACE_A, SPAN_1)
    tp2 = format_w3c_traceparent(TRACE_A, SPAN_2)
    tp3 = format_w3c_traceparent(TRACE_A, SPAN_3)
    cas = Cassette(
        path=tmp_path / "ok.tape.json",
        interactions=[
            _make_chat_interaction(
                "Step 1",
                headers={"traceparent": tp1, "baggage": "tenant=acme,env=prod"},
                resp_headers={"traceparent": tp1},
            ),
            _make_mcp_interaction(
                "search_docs",
                headers={"Traceparent": tp2, "baggage": "tenant=acme,env=prod"},
                meta={"traceparent": tp2},
            ),
            _make_chat_interaction(
                "Step 2",
                headers={"traceparent": tp3, "baggage": "env=prod,tenant=acme;ttl=60"},
            ),
        ],
    )
    rep = audit_trace_continuity(cas, expected_trace_id=TRACE_A, strict_baggage=True)
    assert rep.passed is True
    assert rep.turns_checked == 3
    assert rep.trace_ids == [TRACE_A]
    assert rep.broken_spans == 0
    assert rep.orphan_mcp_hops == 0
    assert rep.baggage_issues == 0
    assert rep.issues == []


def test_trc001_missing_and_malformed_traceparent(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "trc001.tape.json",
        interactions=[
            _make_chat_interaction("No header"),
            _make_chat_interaction(
                "Bad header",
                headers={"traceparent": "00-" + "0" * 32 + "-1234-01"},
            ),
        ],
    )
    rep = audit_trace_continuity(cas)
    assert rep.passed is False
    assert rep.broken_spans == 2
    assert [i.rule_id for i in rep.issues] == ["TRC001", "TRC001"]

    # Optional no-require mode still flags invalid syntax while tolerating omission on turn 0
    rep_opt = audit_trace_continuity(cas, require_traceparent=False)
    assert rep_opt.passed is False
    assert len(rep_opt.issues) == 1
    assert rep_opt.issues[0].turn_index == 1


def test_trc002_split_brain_trace_id_and_response_mismatch(tmp_path: Path) -> None:
    tp_a = format_w3c_traceparent(TRACE_A, SPAN_1)
    tp_b = format_w3c_traceparent(TRACE_B, SPAN_2)
    cas = Cassette(
        path=tmp_path / "trc002.tape.json",
        interactions=[
            _make_chat_interaction("First", headers={"traceparent": tp_a}),
            _make_chat_interaction(
                "Second",
                headers={"traceparent": tp_b},
                resp_headers={"traceparent": tp_a},
            ),
        ],
    )
    rep = audit_trace_continuity(cas)
    assert rep.passed is False
    assert rep.broken_spans == 2
    assert all(i.rule_id == "TRC002" for i in rep.issues)
    assert rep.trace_ids == [TRACE_A, TRACE_B]


def test_trc003_orphaned_mcp_hops(tmp_path: Path) -> None:
    tp_a = format_w3c_traceparent(TRACE_A, SPAN_1)
    tp_b = format_w3c_traceparent(TRACE_B, SPAN_2)
    cas = Cassette(
        path=tmp_path / "trc003.tape.json",
        interactions=[
            _make_chat_interaction("Root", headers={"traceparent": tp_a}),
            _make_mcp_interaction("unlinked_tool"),
            _make_mcp_interaction(
                "split_meta_tool",
                headers={"traceparent": tp_a},
                meta={"traceparent": tp_b},
            ),
            _make_mcp_interaction("bad_meta_tool", meta={"traceparent": "not-w3c"}),
        ],
    )
    rep = audit_trace_continuity(cas)
    assert rep.passed is False
    assert rep.orphan_mcp_hops == 4  # turn 1 missing, turn 2 mismatch, turn 3 malformed+missing
    assert all(i.rule_id == "TRC003" for i in rep.issues)


def test_trc004_baggage_drop_and_mutation_warning_vs_strict(tmp_path: Path) -> None:
    tp1 = format_w3c_traceparent(TRACE_A, SPAN_1)
    tp2 = format_w3c_traceparent(TRACE_A, SPAN_2)
    tp3 = format_w3c_traceparent(TRACE_A, SPAN_3)
    cas = Cassette(
        path=tmp_path / "trc004.tape.json",
        interactions=[
            _make_chat_interaction(
                "Init", headers={"traceparent": tp1, "baggage": "tenant=acme,user=alice"}
            ),
            _make_chat_interaction(
                "Mutate", headers={"traceparent": tp2, "baggage": "tenant=evil"}
            ),
            _make_chat_interaction("DropAll", headers={"traceparent": tp3}),
        ],
    )
    rep_warn = audit_trace_continuity(cas, strict_baggage=False)
    assert rep_warn.passed is True
    assert rep_warn.baggage_issues == 2
    assert all(i.rule_id == "TRC004" and i.severity == "warning" for i in rep_warn.issues)

    rep_strict = audit_trace_continuity(cas, strict_baggage=True)
    assert rep_strict.passed is False
    assert all(i.severity == "error" for i in rep_strict.issues)


def test_directory_per_cassette_isolation_and_renderers(tmp_path: Path) -> None:
    c1 = Cassette(
        path=tmp_path / "run1.tape.json",
        interactions=[
            _make_chat_interaction(
                "r1",
                headers={"traceparent": format_w3c_traceparent(TRACE_A, SPAN_1)},
            )
        ],
    )
    c2 = Cassette(
        path=tmp_path / "run2.tape.json",
        interactions=[
            _make_chat_interaction(
                "r2",
                headers={"traceparent": format_w3c_traceparent(TRACE_B, SPAN_2)},
            )
        ],
    )
    c1.save()
    c2.save()

    rep_dir = audit_trace_continuity(tmp_path)
    assert rep_dir.passed is True
    assert rep_dir.trace_ids == [TRACE_A, TRACE_B]

    assert "PASS" in render_trace_text(rep_dir)
    assert "## Trace & W3C Baggage Continuity Audit: `PASS`" in render_trace_markdown(rep_dir)

    with pytest.raises(TapeNotFoundError):
        audit_trace_continuity(tmp_path / "missing.tape.json")


def test_invalid_expected_trace_id_raises_and_cli_handles_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "trc.tape.json"
    cas = Cassette(path=cas_path, interactions=[_make_chat_interaction("hi")])
    cas.save()

    with pytest.raises(ValueError, match="expected_trace_id"):
        audit_trace_continuity(cas, expected_trace_id="bad-hex")

    capsys.readouterr()
    assert cli_main(["trace-audit", str(cas_path), "--expected-trace-id", "bad"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_trace_audit_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_trc.tape.json"
    cas = Cassette(path=cas_path, interactions=[_make_chat_interaction("missing tp")])
    cas.save()

    capsys.readouterr()
    assert cli_main(["trace-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["broken_spans"] == 1

    out_md = tmp_path / "trace.md"
    assert (
        cli_main(["trace-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "| `TRC001`" in out_md.read_text(encoding="utf-8")


def test_tape_session_assert_trace_continuity(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_trc.tape.json"
    tp_a = format_w3c_traceparent(TRACE_A, SPAN_1)
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_chat_interaction("Check trace", headers={"traceparent": tp_a}),
            _make_mcp_interaction("orphan_call"),
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r1 = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Check trace"}]},
        )
        r2 = httpx.post(
            "https://mcp.example.com/rpc",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "orphan_call", "arguments": {"q": "test"}},
            },
        )
        assert r1.status_code == 200
        assert r2.status_code == 200
        with pytest.raises(TapeAssertionError, match="TRC003"):
            session.assert_trace_continuity()

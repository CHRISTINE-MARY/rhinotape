"""Offline unit tests covering additional branches and edge cases across 12 modules."""

from __future__ import annotations

import base64
import json
import os
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from rhinotape.agreement import (
    bradley_terry_ratings,
    cohen_kappa,
    evaluate_judge_agreement,
    fleiss_kappa,
    krippendorff_alpha,
    render_agreement_text,
    run_agreement_cli,
)
from rhinotape.cache_security import (
    audit_cache_security,
    render_cache_security_text,
    run_cache_audit_cli,
)
from rhinotape.cassette import Cassette
from rhinotape.citations import (
    render_citations_markdown,
    run_citations_cli,
    verify_citations,
)
from rhinotape.metamorphic import (
    generate_metamorphic_cassette,
    render_metamorphic_markdown,
    render_metamorphic_text,
    run_metamorphic_cli,
    verify_metamorphic_relation,
)
from rhinotape.minimize import (
    compact_stream_chunks,
    minimize_cassette,
)
from rhinotape.mock import CassetteBuilder
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeNotFoundError,
    ToolCall,
    Usage,
)
from rhinotape.multimodal import (
    MINIMAL_1X1_PNG_B64,
    audit_media,
    compact_inline_media,
    parse_image_dimensions,
    run_media_cli,
)
from rhinotape.policy import (
    PolicyViolation,
    evaluate_policy,
    load_policy,
    render_policy_markdown,
    write_policy_output,
)
from rhinotape.prefix_optimizer import (
    analyze_prefix_cache,
    optimize_cassette_prefix_cache,
    render_prefix_cache_markdown,
    render_prefix_cache_text,
    run_optimize_prefix_cli,
)
from rhinotape.semantic_diff import (
    diff_cassettes,
    render_cassette_textconv,
    render_semantic_diff_markdown,
    render_semantic_diff_text,
    run_semantic_diff_cli,
)
from rhinotape.structured_output import (
    audit_structured_outputs,
    repair_json_text,
    run_structured_audit_cli,
)
from rhinotape.temporal_grounding import (
    audit_temporal_grounding,
    run_temporal_grounding_cli,
)
from rhinotape.tool_diet import (
    ToolDietSlimSummary,
    analyze_tool_output_bloat,
    render_tool_diet_markdown,
    render_tool_diet_text,
    run_tool_diet_cli,
    slim_cassette_tool_outputs,
)


def _make_interaction(
    *,
    method: str = "POST",
    url: str = "https://api.openai.com/v1/chat/completions",
    req_headers: dict[str, str] | None = None,
    req_body: Any = None,
    body_encoding: str = "json",
    status_code: int = 200,
    resp_headers: dict[str, str] | None = None,
    resp_body: Any = None,
    stream_chunks: tuple[str, ...] | None = None,
    chunk_delays_ms: tuple[float, ...] | None = None,
    latency_ms: float = 10.0,
    provider: str = "openai",
    model: str | None = "gpt-4o",
    text: str = "",
    thinking: str = "",
    tool_calls: tuple[ToolCall, ...] = (),
    usage: Usage | None = None,
    cost: float = 0.0,
    ttft_ms: float | None = None,
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method=method,
            url=url,
            headers=req_headers or {},
            body=req_body,
            fingerprint="fp-test",
            body_encoding=body_encoding,
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers=resp_headers or {},
            body=resp_body,
            stream_chunks=stream_chunks,
            chunk_delays_ms=chunk_delays_ms,
        ),
        latency_ms=latency_ms,
        llm=LLMCallSummary(
            provider=provider,
            model=model,
            text=text,
            thinking=thinking,
            tool_calls=tool_calls,
            usage=usage or Usage(),
            estimated_cost_usd=cost,
            is_stream=stream_chunks is not None,
            ttft_ms=ttft_ms,
        ),
    )


# ---------------------------------------------------------------------------
# 1. rhinotape.metamorphic
# ---------------------------------------------------------------------------


def test_metamorphic_mutations_and_edge_cases(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "meta_variants.tape.json",
        interactions=[
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "hi there"}]}
                    ],
                },
                resp_body={"choices": [{"message": {"role": "assistant", "content": "{bad json"}}]},
                text="{bad json",
            ),
            _make_interaction(
                url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                provider="gemini",
                model="gemini-2.5-flash",
                req_body={
                    "system": "Be concise.",
                    "contents": [{"parts": [{"text": "check status"}]}],
                },
                resp_body={"candidates": [{"content": {"parts": [{"text": ""}]}}]},
                text="",
            ),
            _make_interaction(
                req_body={"model": "gpt-4o", "input": "say hello"},
                resp_body={"output_text": "hello"},
                text="hello",
            ),
            _make_interaction(
                req_body="raw-non-dict-body",
                body_encoding="text",
                resp_body="ok",
                provider="unknown",
                model=None,
                text="",
            ),
        ],
    )

    p_ws = generate_metamorphic_cassette(cas, "whitespace_jitter")
    assert p_ws.interactions[0].request.body["messages"][0]["content"][0]["text"] == "hi  there  "
    assert p_ws.interactions[1].request.body["contents"][0]["parts"][0]["text"] == "check  status  "
    assert p_ws.interactions[2].request.body["input"] == "say  hello  "
    assert p_ws.interactions[3].request.body == "raw-non-dict-body"

    p_sys = generate_metamorphic_cassette(cas, "system_paraphrase_wrap")
    assert p_sys.interactions[0].request.body["messages"][0]["role"] == "system"
    assert "[Instruction Block]" in p_sys.interactions[0].request.body["messages"][0]["content"]
    assert p_sys.interactions[1].request.body["system"].startswith("[Instruction Block]")

    with pytest.raises(ValueError, match="seed must be an int"):
        generate_metamorphic_cassette(cas, "polite_prefix", seed=True)  # type: ignore[arg-type]

    with pytest.raises(TapeNotFoundError):
        verify_metamorphic_relation(tmp_path / "missing.tape.json", cas)

    with pytest.raises(ValueError, match="min_text_jaccard"):
        verify_metamorphic_relation(cas, cas, min_text_jaccard=True)  # type: ignore[arg-type]


def test_metamorphic_verify_mismatches_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = (
        CassetteBuilder(tmp_path / "base_m.tape.json")
        .add_openai_chat(
            "hello",
            reply="alpha beta",
            tool_calls=[{"name": "lookup", "arguments": {"id": 1}}],
        )
        .add_openai_chat("second turn", reply="")
        .build()
    )
    cand = Cassette(
        path=tmp_path / "cand_m.tape.json",
        interactions=[
            _make_interaction(
                req_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
                status_code=500,
                text="",
                tool_calls=(ToolCall(name="lookup", arguments={"id": 2}),),
            )
        ],
    )
    report = verify_metamorphic_relation(
        base,
        cand,
        check_tool_args=True,
        min_text_jaccard=0.5,
    )
    assert report.passed is False
    assert "status_codes" in report.cases[0].broken_relations
    assert "tool_args" in report.cases[0].broken_relations
    assert "text_jaccard" in report.cases[0].broken_relations
    assert report.cases[1].broken_relations == ["turn_count_mismatch"]

    # Empty vs empty text jaccard branch
    empty_cas = Cassette(
        path=tmp_path / "empty_m.tape.json",
        interactions=[_make_interaction(req_body={"messages": []}, text="")],
    )
    empty_rep = verify_metamorphic_relation(empty_cas, empty_cas, min_text_jaccard=0.5)
    assert empty_rep.mean_text_jaccard == 1.0

    txt = render_metamorphic_text(report)
    assert "BROKEN" in txt
    md = render_metamorphic_markdown(report)
    assert "| Turn | Passed |" in md

    base.save()
    cand.save()

    with pytest.raises(ValueError, match="Source cassette path is required"):
        run_metamorphic_cli("generate")
    with pytest.raises(ValueError, match="baseline and candidate"):
        run_metamorphic_cli("verify", baseline=base.path)
    with pytest.raises(ValueError, match="Unknown metamorphic action"):
        run_metamorphic_cli("invalid-action")

    out_cas = tmp_path / "gen_out.tape.json"
    assert run_metamorphic_cli("generate", source=base.path, output=out_cas) == 0
    assert "Generated metamorphic cassette" in capsys.readouterr().out

    md_out = tmp_path / "sub" / "meta_report.md"
    rc_md = run_metamorphic_cli(
        "verify", baseline=base.path, candidate=cand.path, as_markdown=True, output=md_out
    )
    assert rc_md == 1
    assert "Metamorphic Relation Verification" in md_out.read_text(encoding="utf-8")

    rc_txt = run_metamorphic_cli("verify", baseline=base.path, candidate=cand.path)
    assert rc_txt == 1
    assert "Metamorphic Relation Verification: FAIL" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 2. rhinotape.minimize
# ---------------------------------------------------------------------------


def test_minimize_compact_streams_all_providers_and_edge_cases(tmp_path: Path) -> None:
    # 1. AWS Bedrock EventStream should be skipped
    bedrock_inter = _make_interaction(
        url="https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/invoke-with-response-stream",
        provider="bedrock",
        resp_headers={"content-type": "application/vnd.amazon.eventstream"},
        stream_chunks=("a", "b", "c", "d"),
    )

    # 2. Ollama NDJSON stream (5 chunks -> 2 chunks)
    ollama_chunks = (
        '{"model":"llama3","message":{"role":"assistant","thinking":"step "},"done":false}\n',
        '{"model":"llama3","message":{"role":"assistant","content":"hi "},"done":false}\n',
        '{"model":"llama3","message":{"role":"assistant","content":"there"},"done":false}\n',
        (
            '{"model":"llama3","message":{"role":"assistant","content":"","tool_calls":'
            '[{"function":{"name":"ping","arguments":{"x":1}}}]},"done":false}\n'
        ),
        '{"model":"llama3","done":true,"prompt_eval_count":10,"eval_count":5}\n',
    )
    ollama_inter = _make_interaction(
        url="http://localhost:11434/api/chat",
        provider="ollama",
        model="llama3",
        resp_headers={"content-type": "application/x-ndjson"},
        stream_chunks=ollama_chunks,
        chunk_delays_ms=(1.0, 2.0, 3.0, 4.0, 5.0),
        text="hi there",
        thinking="step ",
        tool_calls=(ToolCall(name="ping", arguments={"x": 1}),),
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    # 3. OpenAI Chat Completions with cached + reasoning tokens and delays
    openai_chat_chunks = (
        'data: {"model":"gpt-4o","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"ok "}}]}\n\n',
        'data: {"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"done"}}]}\n\n',
        'data: {"model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        (
            'data: {"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":20,'
            '"completion_tokens":10,"total_tokens":30,"prompt_tokens_details":'
            '{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":3}}}\n\n'
        ),
        "data: [DONE]\n\n",
    )
    openai_chat_inter = _make_interaction(
        url="https://api.openai.com/v1/chat/completions",
        provider="openai",
        model="gpt-4o",
        resp_headers={"content-type": "text/event-stream"},
        stream_chunks=openai_chat_chunks,
        chunk_delays_ms=(5.0, 5.0, 5.0, 5.0, 5.0),
        text="ok done",
        usage=Usage(
            input_tokens=20,
            output_tokens=10,
            cached_input_tokens=4,
            reasoning_tokens=3,
        ),
    )

    # 4. OpenAI Responses API stream (with thinking, text, tool_calls, cached/reasoning)
    responses_chunks = (
        'data: {"type":"response.created","response":{"model":"gpt-4o"}}\n\n',
        'data: {"type":"response.reasoning_summary_text.delta","delta":"hmm"}\n\n',
        'data: {"type":"response.output_text.delta","delta":"ans"}\n\n',
        (
            'data: {"type":"response.function_call_arguments.done",'
            '"call_id":"fc_0","name":"fn","arguments":"{\\"a\\":1}"}\n\n'
        ),
        (
            'data: {"type":"response.completed","response":{"model":"gpt-4o",'
            '"usage":{"input_tokens":8,"output_tokens":4}}}\n\n'
        ),
    )
    responses_inter = _make_interaction(
        url="https://api.openai.com/v1/responses",
        provider="openai",
        model="gpt-4o",
        resp_headers={"content-type": "text/event-stream"},
        stream_chunks=responses_chunks,
        text="ans",
        thinking="hmm",
        tool_calls=(ToolCall(name="fn", arguments={"a": 1}, call_id="fc_0"),),
        usage=Usage(
            input_tokens=8,
            output_tokens=4,
            cached_input_tokens=2,
            reasoning_tokens=1,
        ),
    )

    # 5. Anthropic with cached_input_tokens and cache_creation_tokens
    anth_chunks = (
        (
            'event: message_start\ndata: {"type":"message_start","message":'
            '{"model":"claude-3-5-sonnet-20241022","usage":{"input_tokens":5,'
            '"cache_read_input_tokens":3,"cache_creation_input_tokens":2}}}\n\n'
        ),
        (
            'event: content_block_start\ndata: {"type":"content_block_start",'
            '"index":0,"content_block":{"type":"text","text":""}}\n\n'
        ),
        (
            'event: content_block_delta\ndata: {"type":"content_block_delta",'
            '"index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
        ),
        (
            'event: content_block_delta\ndata: {"type":"content_block_delta",'
            '"index":0,"delta":{"type":"text_delta","text":"!"}}\n\n'
        ),
        (
            'event: message_delta\ndata: {"type":"message_delta",'
            '"delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}\n\n'
        ),
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    anth_inter = _make_interaction(
        url="https://api.anthropic.com/v1/messages",
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        resp_headers={"content-type": "text/event-stream"},
        stream_chunks=anth_chunks,
        text="hi!",
        usage=Usage(
            input_tokens=10,
            output_tokens=2,
            cached_input_tokens=3,
            cache_creation_tokens=2,
        ),
    )

    # 6. Gemini stream (with thinking, text, tool_calls, cached + reasoning tokens)
    gem_chunks = (
        (
            'data: {"candidates":[{"content":{"role":"model",'
            '"parts":[{"text":"think","thought":true}]}}]}\n\n'
        ),
        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"gem"}]}}]}\n\n',
        (
            'data: {"candidates":[{"content":{"role":"model","parts":'
            '[{"functionCall":{"name":"toolg","args":{"k":1}}}]},"finishReason":"STOP"}]}\n\n'
        ),
        (
            'data: {"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":4,'
            '"thoughtsTokenCount":2,"cachedContentTokenCount":3,"totalTokenCount":18}}\n\n'
        ),
    )
    gem_inter = _make_interaction(
        url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent",
        provider="gemini",
        model="gemini-2.5-flash",
        resp_headers={"content-type": "text/event-stream"},
        stream_chunks=gem_chunks,
        text="gem",
        thinking="think",
        tool_calls=(ToolCall(name="toolg", arguments={"k": 1}),),
        usage=Usage(
            input_tokens=12,
            output_tokens=6,
            cached_input_tokens=3,
            reasoning_tokens=2,
        ),
    )

    # 7. Unknown provider stream -> None
    unk_inter = _make_interaction(
        url="https://custom.local/stream",
        provider="unknown",
        model=None,
        resp_headers={"content-type": "text/event-stream"},
        stream_chunks=("data: 1\n\n", "data: 2\n\n", "data: 3\n\n", "data: 4\n\n"),
    )

    cas = Cassette(
        path=tmp_path / "streams.tape.json",
        interactions=[
            bedrock_inter,
            ollama_inter,
            openai_chat_inter,
            responses_inter,
            anth_inter,
            gem_inter,
            unk_inter,
        ],
    )
    compacted, saved = compact_stream_chunks(cas)
    assert saved > 0
    assert compacted.interactions[1].response.chunk_delays_ms == (0.0, 15.0)
    assert compacted.interactions[2].response.chunk_delays_ms == (0.0, 0.0, 25.0)
    assert len(compacted.interactions[5].response.stream_chunks or ()) == 1

    # minimize_cassette empty-passing and max_steps exhaustion
    res_empty = minimize_cassette(cas, lambda _c: True)
    assert res_empty.minimized_interactions == 0

    calls = 0

    def _limited_pred(c: Cassette) -> bool:
        nonlocal calls
        calls += 1
        return len(c.interactions) == len(cas.interactions)

    res_limited = minimize_cassette(cas, _limited_pred, max_steps=2)
    assert res_limited.steps_run <= 2


# ---------------------------------------------------------------------------
# 3. rhinotape.multimodal
# ---------------------------------------------------------------------------


def test_multimodal_jpeg_parsing_audio_gemini_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # JPEG edge cases
    assert parse_image_dimensions(b"\xff\xd8\xff") is None
    assert parse_image_dimensions(b"\xff\xd8\xff\x01\xff\xd9") is None
    assert parse_image_dimensions(b"\xff\xd8\xff\xc0\x00\x02") is None
    assert parse_image_dimensions(b"\xff\xd8\xff\xe0\x00") is None
    assert parse_image_dimensions(b"\xff\xd8\xff\xe0\x00\x01") is None
    # Valid JPEG with APP0 skip segment followed by SOF0
    app0 = b"\xff\xe0" + struct.pack(">H", 4) + b"\x00\x00"
    sof0 = b"\xff\xc0" + struct.pack(">HBHH", 8, 8, 12, 34) + b"\x00"
    assert parse_image_dimensions(b"\xff\xd8" + app0 + sof0) == (34, 12)

    png_bytes = base64.b64decode(MINIMAL_1X1_PNG_B64)
    big_blob = base64.b64encode(png_bytes + b"\x00" * 1200).decode("ascii")
    audio_blob = base64.b64encode(b"RIFF" + b"\x00" * 1200).decode("ascii")

    cas = Cassette(
        path=tmp_path / "media.tape.json",
        interactions=[
            _make_interaction(req_body=None, body_encoding="empty"),
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": f"data:image/png;base64,{big_blob}",
                                },
                                {
                                    "type": "image_url",
                                    "image_url": "data:image/png;base64,!!!invalid!!!",
                                },
                                {"type": "image_url", "image_url": "data:image/png;base64,   "},
                                {
                                    "type": "input_audio",
                                    "input_audio": {"data": audio_blob, "format": "mp3"},
                                },
                            ],
                        }
                    ],
                }
            ),
            _make_interaction(
                url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                provider="gemini",
                req_body={
                    "contents": [
                        {
                            "parts": [
                                {"inlineData": {"mimeType": "image/jpeg", "data": big_blob}},
                                {"inline_data": {"mime_type": "image/webp", "data": big_blob}},
                            ]
                        }
                    ]
                },
            ),
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "plain text"}],
                },
            ),
        ],
    )
    cas.save()

    rep = audit_media(cas)
    assert rep.total_attachments == 4

    with pytest.raises(ValueError, match="min_bytes"):
        compact_inline_media(cas, min_bytes=-1)

    comp, saved = compact_inline_media(cas, min_bytes=100)
    assert saved > 3000
    assert (
        comp.interactions[1]
        .request.body["messages"][0]["content"][0]["image_url"]
        .startswith("data:image/png;base64,")
    )
    assert (
        comp.interactions[1].request.body["messages"][0]["content"][3]["input_audio"]["data"] == ""
    )
    assert (
        comp.interactions[2].request.body["contents"][0]["parts"][0]["inlineData"]["mimeType"]
        == "image/png"
    )
    assert (
        comp.interactions[2].request.body["contents"][0]["parts"][1]["inline_data"]["mime_type"]
        == "image/png"
    )

    with pytest.raises(ValueError, match="--output is required"):
        run_media_cli(cas.path, compact=True)

    assert run_media_cli(cas.path) == 0
    assert "Media Audit:" in capsys.readouterr().out

    assert run_media_cli(cas.path, as_json=True) == 0
    assert '"total_attachments": 4' in capsys.readouterr().out

    out_p = tmp_path / "comp_media.tape.json"
    assert run_media_cli(cas.path, compact=True, output=out_p) == 0
    assert "Compacted 4 attachment(s)" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 4. rhinotape.temporal_grounding
# ---------------------------------------------------------------------------


def test_temporal_grounding_branches_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_dir = tmp_path / "empty_tg"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        audit_temporal_grounding(empty_dir)

    cas = Cassette(
        path=tmp_path / "tg.tape.json",
        interactions=[
            # Unknown empty interaction -> skipped
            _make_interaction(provider="unknown", model=None, text="", req_body={}),
            # Non-mapping body -> ("", "")
            _make_interaction(req_body="raw", body_encoding="text", text="ok"),
            # List content, systemInstruction, invalid ISO/named dates, prompt fallback
            _make_interaction(
                req_body={
                    "system": "Current date is 2026-02-30 and February 30, 2026.",
                    "systemInstruction": {"parts": [{"text": "Today is 2026-05-01."}]},
                    "messages": [
                        "non-dict-msg",
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "What happened today?"}],
                        },
                    ],
                },
                text=(
                    "```json\n"
                    '{"start_date": "2026-05-10", "end_date": "2026-05-01T12:00:00"}\n'
                    "```\n"
                    "```json\n"
                    '{"start_at": "bad-date", "end_at": "2026-01-01"}\n'
                    "```\n"
                    "```json\n{invalid\n```\n"
                    "Monday, 2026-02-30 and Monday, February 30, 2026."
                ),
            ),
            # String arguments in ToolCall + invalid JSON reply + prompt fallback
            _make_interaction(
                req_body={"prompt": "schedule next week"},
                text="{not-json",
                tool_calls=(
                    ToolCall(
                        name="book",
                        arguments=json.dumps(
                            {
                                "nested": {"start_date": "2026-06-10", "end_date": "2026-06-05"},
                                "items": [{"date": "2026-06-10"}],
                            }
                        ),
                    ),
                    ToolCall(name="bad_str", arguments="{broken"),
                ),
            ),
            # MCP tools/call with inverted date range
            _make_interaction(
                url="https://mcp.local/rpc",
                provider="unknown",
                model="mcp",
                req_body={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "query_range",
                        "arguments": {"from_date": "2026-08-20T00:00:00Z", "to_date": "2026-08-10"},
                    },
                },
                resp_body={"jsonrpc": "2.0", "id": 1, "result": {"ok": True}},
                text="Queried.",
            ),
            # Naive datetime & invalid datetime parse check
            _make_interaction(
                req_body={"input": "check window"},
                text=json.dumps({"start": "2026-02-30T10:00:00", "end": "2026-05-01T10:00:00"}),
            ),
        ],
    )
    cas.save()

    rep = audit_temporal_grounding(cas)
    assert rep.inverted_range_count >= 3
    assert rep.unanchored_turns >= 1

    rc = run_temporal_grounding_cli(cas.path)
    assert rc == 1
    assert "Temporal Grounding & Cutoff Drift Audit: FAIL" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 5. rhinotape.cache_security
# ---------------------------------------------------------------------------


def test_cache_security_branches_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError):
        audit_cache_security(tmp_path / "does_not_exist.tape.json")

    empty_dir = tmp_path / "empty_cache_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        audit_cache_security(empty_dir)

    cas_dir = tmp_path / "cache_dir"
    cas_dir.mkdir()

    # Turn 0: tenant A stores response with body.user + metadata + tools + output_text
    t0 = _make_interaction(
        req_body={
            "model": "gpt-4o",
            "user": "user-alpha",
            "metadata": {"tenant_id": "t-a"},
            "tools": [{"type": "function", "function": {"name": "get_x"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "ID 11111111-1111-1111-1111-111111111111"}
                    ],
                }
            ],
        },
        resp_headers={"X-Cache": "MISS", "X-Cache-Key": "shared-k1", "Age": "not-an-int"},
        resp_body={"output_text": "result alpha"},
        text="",
        model=None,
    )
    # Turn 1: tenant B hits same cache_key -> CSH001 cross-tenant key collision
    t1 = _make_interaction(
        req_body={
            "model": "gpt-4o",
            "metadata": {"tenant_id": "t-b"},
            "prompt": "other prompt",
        },
        resp_headers={"X-Cache": "HIT", "X-Cache-Key": "shared-k1"},
        resp_body={"choices": [{"message": {"content": "result beta"}}]},
        text="",
    )
    # Turn 2: tenant C hits by reply_hash without cache_key -> CSH001 cross-tenant reply_hash
    t2 = _make_interaction(
        req_body={"model": "gpt-4o", "metadata": {"org_id": "org-c"}, "input": "third"},
        resp_headers={"X-Cache": "HIT"},
        resp_body={"extra": "data"},
        text="result alpha",
    )
    # Turn 3: same tenant A semantic hit with differing tools + UUID mismatch
    t3 = _make_interaction(
        req_body={
            "model": "gpt-4o",
            "user": "user-alpha",
            "metadata": {"tenant_id": "t-a"},
            "tools": [{"type": "function", "function": {"name": "get_y"}}],
            "messages": [{"role": "user", "content": "ID 22222222-2222-2222-2222-222222222222"}],
        },
        resp_headers={"X-Cache": "HIT", "X-Semantic-Cache": "HIT"},
        resp_body="plain string body",
        text="result alpha",
    )
    # Turn 4 & 5: email divergence and numeric divergence on semantic cache hit
    t4 = _make_interaction(
        req_body={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "email a@example.com"}],
        },
        resp_headers={"X-Cache": "MISS", "X-Cache-Key": "k-ent"},
        text="emailed",
    )
    t5 = _make_interaction(
        req_body={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "email b@example.com"}],
        },
        resp_headers={"X-Cache": "HIT", "X-Cache-Key": "k-ent"},
        text="emailed",
    )
    t6 = _make_interaction(
        req_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "invoice 100"}]},
        resp_headers={"X-Cache": "MISS", "X-Cache-Key": "k-num"},
        text="paid",
    )
    t7 = _make_interaction(
        req_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "invoice 200"}]},
        resp_headers={"X-Cache": "HIT", "X-Cache-Key": "k-num"},
        text="paid",
    )
    t8 = _make_interaction(req_body="non-mapping", resp_body="raw", text="raw")

    cas = Cassette(
        path=cas_dir / "cache.tape.json", interactions=[t0, t1, t2, t3, t4, t5, t6, t7, t8]
    )
    cas.save()

    rep = audit_cache_security(cas_dir)
    rule_ids = {i.rule_id for i in rep.issues}
    assert "CSH001" in rule_ids
    assert "CSH002" in rule_ids

    txt = render_cache_security_text(rep)
    assert "CSH001" in txt

    assert run_cache_audit_cli(tmp_path / "missing_cli.tape.json") == 1
    assert "Error:" in capsys.readouterr().err

    assert run_cache_audit_cli(cas.path) == 1
    assert "LLM Gateway & Cache Security Audit [FAIL]" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 6. rhinotape.agreement
# ---------------------------------------------------------------------------


def test_agreement_metrics_errors_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="empty"):
        cohen_kappa([], [])

    with pytest.raises(ValueError, match="empty"):
        fleiss_kappa([])
    with pytest.raises(ValueError, match="at least 2"):
        fleiss_kappa([["A"], ["A"]])
    with pytest.raises(ValueError, match="uniform rater count"):
        fleiss_kappa([["A", "B"], ["A"]])
    assert fleiss_kappa([["A", "A"], ["A", "A"]]) == 1.0

    with pytest.raises(ValueError, match="Unsupported measurement level"):
        krippendorff_alpha([["A", "A"]], level="ratio")
    with pytest.raises(ValueError, match="empty units"):
        krippendorff_alpha([])
    with pytest.raises(ValueError, match="at least one unit"):
        krippendorff_alpha([["A", None], [None, None]])
    with pytest.raises(ValueError, match="boolean"):
        krippendorff_alpha([[True, False]], level="interval")
    with pytest.raises(ValueError, match="numeric"):
        krippendorff_alpha([["x", "y"]], level="interval")
    assert krippendorff_alpha([["A", "A"], ["B", None]]) == 1.0

    with pytest.raises(ValueError, match="empty matches"):
        bradley_terry_ratings([])
    with pytest.raises(ValueError, match="positive integer"):
        bradley_terry_ratings([("m1", "m2", 1.0)], iterations=0)
    with pytest.raises(ValueError, match="against itself"):
        bradley_terry_ratings([("m1", "m1", 1.0)])
    with pytest.raises(ValueError, match="numeric"):
        bradley_terry_ratings([("m1", "m2", True)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="must be in"):
        bradley_terry_ratings([("m1", "m2", 1.5)])

    with pytest.raises(ValueError, match="at least 2 named raters"):
        evaluate_judge_agreement({"only_one": ["A"]})
    with pytest.raises(ValueError, match="min_alpha"):
        evaluate_judge_agreement({"a": ["A"], "b": ["A"]}, min_alpha=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="between -1.0 and 1.0"):
        evaluate_judge_agreement({"a": ["A"], "b": ["A"]}, min_alpha=2.0)
    with pytest.raises(TypeError, match="Unsupported source type"):
        evaluate_judge_agreement({"a": ["A"], "b": 123})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="No items found"):
        evaluate_judge_agreement({"a": [], "b": []})

    # Exercise verdict extraction variants + Landis-Koch buckets + text renderer
    j1 = Cassette(
        path=tmp_path / "j1.tape.json",
        interactions=[
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text='{"model_a": "m1", "model_b": "m2", "winner": "b", "score": 2}',
            ),
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text='{"winner": "tie"}',
            ),
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text="Assistant A is better overall.",
            ),
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text="It is a tie between both.",
            ),
            _make_interaction(req_body={}, text="{invalid json"),
            _make_interaction(req_body={}, text=""),
        ],
    )
    j2 = Cassette(
        path=tmp_path / "j2.tape.json",
        interactions=[
            _make_interaction(req_body={}, text="2"),
            _make_interaction(req_body={}, text="TIE"),
            _make_interaction(req_body={}, text="Assistant B is better."),
            _make_interaction(req_body={}, text="A=B"),
            _make_interaction(req_body={}, text="custom verdict line"),
            _make_interaction(req_body={}, text="PASS"),
        ],
    )
    j1.save()
    j2.save()

    rep = evaluate_judge_agreement({"j1": j1, "j2": j2}, min_alpha=-1.0)
    txt = render_agreement_text(rep)
    assert "Inter-Rater Reliability Report:" in txt
    assert "Bradley-Terry Elo Leaderboard:" in txt

    # Landis-Koch buckets coverage via varied alpha values
    rep_sub = evaluate_judge_agreement(
        {"a": [1, 1, 1, 2, 2, 2, 3, 3, 3, 1], "b": [1, 1, 1, 2, 2, 2, 3, 3, 2, 1]},
        warn_only=True,
    )
    assert rep_sub.interpretation in {
        "almost_perfect",
        "substantial",
        "moderate",
        "fair",
        "slight",
        "poor",
    }
    rep_poor = evaluate_judge_agreement(
        {"a": ["A", "B", "A", "B"], "b": ["B", "A", "B", "A"]}, warn_only=True
    )
    assert rep_poor.interpretation == "poor"
    rep_fair = evaluate_judge_agreement(
        {
            "a": ["A", "A", "A", "B", "B", "C", "C", "C"],
            "b": ["A", "B", "C", "B", "A", "C", "A", "B"],
        },
        warn_only=True,
    )
    assert rep_fair.interpretation in {"fair", "slight", "moderate", "poor"}

    with pytest.raises(ValueError, match="Invalid --rater"):
        run_agreement_cli(rater_specs=["missing_equals"])
    with pytest.raises(ValueError, match="empty rater name"):
        run_agreement_cli(rater_specs=[" =path.json"])
    with pytest.raises(TapeNotFoundError):
        run_agreement_cli(rater_specs=[f"j1={tmp_path / 'missing.tape.json'}"])
    with pytest.raises(TapeNotFoundError):
        run_agreement_cli(jsonl_path=tmp_path / "missing.jsonl")

    rc = run_agreement_cli(
        rater_specs=[f"j1={j1.path}", f"j2={j2.path}"],
        min_alpha=-1.0,
    )
    assert rc == 0
    assert "Inter-Rater Reliability Report: PASS" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 7. rhinotape.semantic_diff
# ---------------------------------------------------------------------------


def test_semantic_diff_flatten_removed_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    left = Cassette(
        path=tmp_path / "left_sd.tape.json",
        recorded_at="2026-01-01T00:00:00Z",
        interactions=[
            _make_interaction(
                req_body={
                    "system": "Sys prompt",
                    "input": "Direct input string",
                    "messages": [
                        "plain-str-msg",
                        {
                            "role": "assistant",
                            "content": [
                                "str-part",
                                {"type": "tool_use", "name": "search", "input": {"q": "x"}},
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "t1",
                                    "content": {"ok": True},
                                },
                                {"functionCall": {"name": "gfn"}},
                                {"custom": 123},
                                42,
                            ],
                        },
                    ],
                },
                resp_body={"raw": "dict-resp"},
                text="",
                provider="openai",
            ),
            _make_interaction(
                req_body="raw-string-body",
                body_encoding="text",
                resp_body="raw-string-resp",
                text="",
                provider="anthropic",
            ),
            _make_interaction(
                req_body={"other": 1},
                resp_body={"choices": []},
                text="removed turn",
            ),
        ],
    )
    right = Cassette(
        path=tmp_path / "right_sd.tape.json",
        interactions=[
            _make_interaction(
                req_body=left.interactions[0].request.body,
                resp_body={"raw": "dict-resp"},
                text="",
                provider="openai",
            ),
            _make_interaction(
                req_body="raw-string-body",
                body_encoding="text",
                resp_body="raw-string-resp-2",
                text="",
                provider="gemini",
            ),
        ],
    )
    left.save()
    right.save()

    tc = render_cassette_textconv(left, include_timestamps=True)
    assert "recorded_at=2026-01-01T00:00:00Z" in tc
    assert "[tool_use search" in tc
    assert "[tool_result t1" in tc

    with pytest.raises(ValueError, match="context_lines"):
        diff_cassettes(left, right, context_lines=True)  # type: ignore[arg-type]

    d = diff_cassettes(left, right)
    assert d.unchanged_turns == 1
    assert d.modified_turns == 1
    assert d.removed_turns == 1

    txt = render_semantic_diff_text(d)
    assert "provider: anthropic -> gemini" in txt
    md = render_semantic_diff_markdown(d)
    assert "Turn 2 (`removed`)" in md

    assert run_semantic_diff_cli(left.path, right.path, as_markdown=True) == 0
    assert "### Semantic Diff" in capsys.readouterr().out

    assert run_semantic_diff_cli(left.path, left.path, exit_code=True) == 0
    assert "IDENTICAL" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 8. rhinotape.citations
# ---------------------------------------------------------------------------


def test_citations_sources_keyed_empty_and_cli(tmp_path: Path) -> None:
    with pytest.raises(TapeNotFoundError):
        verify_citations(tmp_path / "missing_cit.tape.json")

    empty_dir = tmp_path / "empty_cit_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        verify_citations(empty_dir)

    cit_dir = tmp_path / "cit_dir"
    cit_dir.mkdir()
    cas = Cassette(
        path=cit_dir / "cit.tape.json",
        interactions=[
            _make_interaction(req_body="not-a-mapping", text="ok"),
            _make_interaction(
                req_body={
                    "system": [{"text": "[1] Alpha passage."}],
                    "messages": [
                        "not-a-mapping",
                        {"role": "tool", "content": ""},
                        {"role": "tool", "content": "{not json"},
                        {"role": "tool", "content": "plain tool doc"},
                        {"role": "tool", "content": []},
                        {"role": "tool", "content": {"documents": ["Doc from dict"]}},
                        {"role": "tool", "content": {"single": "val"}},
                        {
                            "role": "user",
                            "content": [
                                "skip",
                                {"type": "tool_result", "content": ["list item doc"]},
                                {"type": "document", "snippet": "Document block text"},
                            ],
                        },
                    ],
                    "prompt": "Cite your sources [2].",
                },
                text="Answer with empty [] and keyed [source_0] and [doc_99] and [doc_1].",
            ),
        ],
    )
    cas.save()

    rep = verify_citations(cit_dir)
    rule_ids = {i.rule_id for i in rep.issues}
    assert "CIT001" in rule_ids
    assert "CIT002" in rule_ids

    out_md = tmp_path / "cit_out" / "report.md"
    rc = run_citations_cli(cas.path, as_markdown=True, output=out_md)
    assert rc == 1
    assert "Citation & Source Attribution Audit" in out_md.read_text(encoding="utf-8")
    assert "## Citation & Source Attribution Audit" in render_citations_markdown(rep)


# ---------------------------------------------------------------------------
# 9. rhinotape.prefix_optimizer
# ---------------------------------------------------------------------------


def test_prefix_optimizer_variants_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError):
        analyze_prefix_cache(tmp_path / "missing_pref.tape.json")

    empty_dir = tmp_path / "empty_pref_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        analyze_prefix_cache(empty_dir)

    with pytest.raises(ValueError, match="min_shared_prefix_ratio"):
        analyze_prefix_cache(
            Cassette(path=tmp_path / "x.tape.json", interactions=[]),
            min_shared_prefix_ratio=True,  # type: ignore[arg-type]
        )

    pref_dir = tmp_path / "pref_dir"
    pref_dir.mkdir()

    t0 = _make_interaction(provider="unknown", model=None, req_body={})
    t1 = _make_interaction(
        url="https://api.anthropic.com/v1/messages",
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        req_body={
            "anthropic_version": "2023-06-01",
            "system": [
                {
                    "type": "text",
                    "text": "System instructions " + ("a" * 300),
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "Second block " + ("b" * 300)},
            ],
            "tools": [
                {"name": "tool_z", "input_schema": {}},
                {"name": "tool_a", "input_schema": {}},
                "non-dict-tool",
            ],
            "messages": [
                "non-dict-msg",
                {"role": "user", "content": ["part1", {"text": "part2"}, {"other": 1}, 99]},
            ],
        },
        resp_body={"content": [{"type": "text", "text": "ok"}]},
    )
    t2 = _make_interaction(
        url="https://api.anthropic.com/v1/messages",
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        req_body={
            "anthropic_version": "2023-06-01",
            "system": [{"type": "text", "text": "System instructions nonce=99999999"}],
            "tools": [{"name": "tool_a", "input_schema": {}}],
            "messages": [
                {"role": "user", "content": [{"text": "changed message"}]},
            ],
        },
        resp_body={"content": [{"type": "text", "text": "ok"}]},
    )
    t3 = _make_interaction(req_body="raw-non-dict", body_encoding="text")

    cas = Cassette(path=pref_dir / "pref.tape.json", interactions=[t0, t1, t2, t3])
    cas.save()

    rep = analyze_prefix_cache(pref_dir)
    assert rep.prefix_bust_count >= 2
    assert "nonce" in {e.volatile_kind for e in rep.events}

    txt = render_prefix_cache_text(rep)
    assert "Prompt Prefix-Cache Stability Audit" in txt
    md = render_prefix_cache_markdown(rep)
    assert "| Turn | Baseline | Section |" in md

    with pytest.raises(ValueError, match="min_breakpoint_chars"):
        optimize_cassette_prefix_cache(cas, min_breakpoint_chars=-1)

    opt, mutations = optimize_cassette_prefix_cache(cas, sort_tools=False, min_breakpoint_chars=10)
    assert mutations >= 1
    assert "cache_control" in opt.interactions[1].request.body["system"][-1]

    with pytest.raises(TapeNotFoundError):
        run_optimize_prefix_cli(pref_dir, write_optimized=tmp_path / "bad.tape.json")

    opt_out = tmp_path / "opt_written.tape.json"
    rc_json = run_optimize_prefix_cli(
        cas.path,
        write_optimized=opt_out,
        sort_tools=False,
        min_breakpoint_chars=10,
        as_json=True,
        warn_only=True,
    )
    assert rc_json == 0
    assert '"mutations_applied"' in capsys.readouterr().out

    rc_txt = run_optimize_prefix_cli(cas.path)
    assert rc_txt == 1
    assert "Prompt Prefix-Cache Stability Audit: FAIL" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 10. rhinotape.policy
# ---------------------------------------------------------------------------


def test_policy_validation_rules_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pv = PolicyViolation("POL001", "error", "a.tape.json", 0, "bad provider")
    assert pv.to_dict()["rule_id"] == "POL001"

    # load_policy validation errors
    with pytest.raises(ValueError, match="non-empty string"):
        load_policy({"name": "  "})
    assert load_policy({})["name"] == "rhinotape-policy"
    with pytest.raises(ValueError, match="non-negative number"):
        load_policy({"max_call_cost_usd": True})
    with pytest.raises(ValueError, match="finite and >= 0"):
        load_policy({"max_call_cost_usd": -1.0})
    with pytest.raises(ValueError, match="non-negative int"):
        load_policy({"max_call_tokens": -5})
    with pytest.raises(ValueError, match="list of non-empty strings"):
        load_policy({"allowed_providers": ["openai", " "]})
    with pytest.raises(ValueError, match="must be a bool"):
        load_policy({"require_encryption": "yes"})
    with pytest.raises(ValueError, match="Invalid regex"):
        load_policy({"forbid_prompt_patterns": ["[unclosed"]})
    with pytest.raises(ValueError, match="must be a dict/table"):
        load_policy({"rule_severities": "error"})
    with pytest.raises(ValueError, match="must be 'error' or 'warning'"):
        load_policy({"rule_severities": {"POL001": "critical"}})

    bad_ext = tmp_path / "pol.yaml"
    bad_ext.write_text("name: test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported policy file extension"):
        load_policy(bad_ext)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(TapeError, match="Failed to read policy file"):
        load_policy(bad_utf8)

    nan_json = tmp_path / "nan.json"
    nan_json.write_text('{"max_call_cost_usd": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON policy"):
        load_policy(nan_json)

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping/table"):
        load_policy(list_json)

    with pytest.raises(TapeNotFoundError):
        evaluate_policy(tmp_path / "missing_target", {})

    # Construct cassette directory with corrupt tape + excluded tape + violating tape
    pol_dir = tmp_path / "pol_tapes"
    pol_dir.mkdir()

    corrupt = pol_dir / "corrupt.tape.json"
    corrupt.write_text("{not valid json", encoding="utf-8")

    excluded = Cassette(
        path=pol_dir / "skip_me.tape.json",
        interactions=[_make_interaction(cost=999.0)],
    )
    excluded.save()

    old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat().replace("+00:00", "Z")
    violating = Cassette(
        path=pol_dir / "bad.tape.json",
        recorded_at=old_ts,
        interactions=[
            _make_interaction(
                req_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                stream_chunks=("data: secret_token_output\n\n",),
                text="secret_token_output",
                usage=Usage(input_tokens=50, output_tokens=50),
                cost=0.50,
                ttft_ms=500.0,
            ),
            _make_interaction(
                req_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "two"}]},
                text="ok",
                usage=Usage(input_tokens=10, output_tokens=10),
                cost=0.50,
            ),
        ],
    )
    violating.save()

    rep = evaluate_policy(
        pol_dir,
        {
            "exclude_globs": ["skip_me*"],
            "max_age_days": 5.0,
            "max_calls_per_cassette": 1,
            "max_ttft_ms": 100.0,
            "forbid_output_patterns": ["secret_token_output"],
            "max_cassette_cost_usd": 0.60,
            "max_cassette_tokens": 50,
            "max_suite_cost_usd": 0.60,
        },
    )
    rids = {v.rule_id for v in rep.violations}
    assert {"POL000", "POL011", "POL019", "POL007", "POL015", "POL017", "POL018", "POL016"} <= rids

    # Single-file evaluation passing + render_policy_markdown clean path
    clean_file = pol_dir / "clean.tape.json"
    Cassette(
        path=clean_file,
        recorded_at="not-an-iso-date",
        interactions=[_make_interaction(text="clean", cost=0.01)],
    ).save()
    clean_rep = evaluate_policy(clean_file, {"max_age_days": 365.0})
    assert clean_rep.passed is True
    assert "All compliance checks passed cleanly." in render_policy_markdown(clean_rep)

    # write_policy_output cleanup when os.replace raises
    def _boom(_src: Any, _dst: Any) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="replace failed"):
        write_policy_output(tmp_path / "atomic_fail.txt", "hello")


# ---------------------------------------------------------------------------
# 11. rhinotape.structured_output
# ---------------------------------------------------------------------------


def test_structured_output_repair_edges_and_cli(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Empty string"):
        repair_json_text("   ")

    # Escapes inside strings across outer prose, python literals, trailing commas, truncated JSON
    raw_escaped = (
        'Here is output: {"msg": "quote \\" and True, None", "ok": True, "arr": [1, ],} trailing'
    )
    obj, steps = repair_json_text(raw_escaped)
    assert obj == {"msg": 'quote " and True, None', "ok": True, "arr": [1]}
    assert "strip_prose_wrapper" in steps
    assert "replace_python_literals" in steps
    assert "remove_trailing_commas" in steps

    # Unclosed markdown fence & truncated trailing backslash / colon / comma
    obj_open, steps_open = repair_json_text('```json\n{"b": [1, 2], "c":')
    assert obj_open["b"] == [1, 2]
    assert obj_open["c"] is None
    assert "strip_markdown_fence" in steps_open
    assert "close_truncated_delimiters" in steps_open

    obj_bs, _ = repair_json_text('{"x": "ab\\')
    assert obj_bs == {"x": "ab"}

    obj_comma, _ = repair_json_text('{"x": "ab", "y": 1,')
    assert obj_comma == {"x": "ab", "y": 1}

    with pytest.raises(ValueError, match="Unrecoverable JSON syntax error"):
        repair_json_text('{"x": [1, 2', close_truncated=False)

    with pytest.raises(ValueError, match="Unrecoverable JSON syntax error"):
        repair_json_text('{"bad": @@@')

    with pytest.raises(TapeNotFoundError):
        audit_structured_outputs(tmp_path / "missing_so.tape.json")

    empty_dir = tmp_path / "empty_so_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        audit_structured_outputs(empty_dir)

    so_dir = tmp_path / "so_dir"
    so_dir.mkdir()
    cas = Cassette(
        path=so_dir / "so.tape.json",
        interactions=[
            _make_interaction(req_body="non-mapping", text="plain"),
            _make_interaction(
                url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                provider="gemini",
                req_body={"generationConfig": {"responseMimeType": "application/json"}},
                text='{"k": True}',
            ),
            _make_interaction(
                req_body={"model": "gpt-4o", "messages": [{"role": "user", "content": "call"}]},
                tool_calls=(
                    ToolCall(name="good_repair", arguments='{"a": 1,}'),  # type: ignore[arg-type]
                    ToolCall(name="bad_args", arguments="{unrecoverable @@@"),  # type: ignore[arg-type]
                ),
            ),
        ],
    )
    cas.save()

    rep = audit_structured_outputs(so_dir)
    assert rep.repairable_turns == 1
    assert rep.unrecoverable_turns == 1

    out_md = tmp_path / "so_out" / "so.md"
    assert run_structured_audit_cli(cas.path, as_markdown=True, output=out_md) == 1
    assert "Structured Output JSON Audit" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 12. rhinotape.tool_diet
# ---------------------------------------------------------------------------


def test_tool_diet_slim_mcp_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summ = ToolDietSlimSummary(
        turns_modified=1, chars_before=100, chars_after=40, estimated_tokens_saved=15
    )
    assert summ.to_dict()["estimated_tokens_saved"] == 15

    with pytest.raises(TapeNotFoundError):
        analyze_tool_output_bloat(tmp_path / "missing_td.tape.json")

    empty_dir = tmp_path / "empty_td_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        analyze_tool_output_bloat(empty_dir)

    td_dir = tmp_path / "td_dir"
    td_dir.mkdir()

    bloated_payload = {
        "keep": "abcdef",
        "empty_field": None,
        "items": [None, "", {"empty_nested": {}}, {"ok": "hello world"}],
    }
    cas = Cassette(
        path=td_dir / "td.tape.json",
        interactions=[
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [
                        "non-dict-msg",
                        {"role": "tool", "name": "t1", "content": "{not json"},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_1",
                                    "content": json.dumps(bloated_payload),
                                }
                            ],
                        },
                    ],
                },
                text="done",
            ),
            _make_interaction(
                url="https://mcp.local/rpc",
                provider="unknown",
                model="mcp",
                req_body={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "search", "arguments": {}},
                },
                resp_body={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"data": "val", "n": None, "e": []},
                },
            ),
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "no tool output"}],
                },
                text="plain",
            ),
        ],
    )
    cas.save()

    with pytest.raises(ValueError, match="max_waste_ratio"):
        analyze_tool_output_bloat(cas, max_waste_ratio=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_payload_chars"):
        analyze_tool_output_bloat(cas, min_payload_chars=-1)

    rep = analyze_tool_output_bloat(td_dir, max_waste_ratio=0.10, min_payload_chars=10)
    assert rep.passed is False
    assert rep.tool_results_analyzed == 2

    txt = render_tool_diet_text(rep)
    assert "Tool Output JSON Diet Audit: FAIL" in txt
    md = render_tool_diet_markdown(rep)
    assert "| Turn | Tool |" in md

    slimmed, s_sum = slim_cassette_tool_outputs(cas, max_string_chars=3)
    assert s_sum.turns_modified == 2
    assert slimmed.interactions[1].response.body["result"] == {"data": "val"}

    with pytest.raises(TapeNotFoundError):
        run_tool_diet_cli(td_dir, write_slimmed=tmp_path / "bad_td.tape.json")

    slim_out = tmp_path / "slimmed.tape.json"
    rc_json = run_tool_diet_cli(
        cas.path,
        write_slimmed=slim_out,
        max_waste_ratio=0.10,
        as_json=True,
        warn_only=True,
    )
    assert rc_json == 0
    assert '"slim_summary"' in capsys.readouterr().out

    rc_txt = run_tool_diet_cli(cas.path, max_waste_ratio=0.10)
    assert rc_txt == 1
    assert "Tool Output JSON Diet Audit: FAIL" in capsys.readouterr().out


def test_remaining_edge_branches(tmp_path: Path) -> None:
    from rhinotape.agreement import _landis_koch_bucket
    from rhinotape.policy import _is_cassette_encrypted_on_disk

    # agreement: buckets, arena markers [[A]] / [[TIE]], numeric JSON score
    assert _landis_koch_bucket(0.70) == "substantial"
    assert _landis_koch_bucket(0.50) == "moderate"
    assert _landis_koch_bucket(0.30) == "fair"
    j_a = Cassette(
        path=tmp_path / "ja.tape.json",
        interactions=[
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text='{"score": 5}',
            ),
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text="Verdict: [[A]]",
            ),
            _make_interaction(
                req_body={"metadata": {"model_a": "m1", "model_b": "m2"}},
                text="Verdict: [[TIE]]",
            ),
        ],
    )
    j_b = Cassette(
        path=tmp_path / "jb.tape.json",
        interactions=[
            _make_interaction(req_body={}, text='{"score": 5}'),
            _make_interaction(req_body={}, text="[[A]]"),
            _make_interaction(req_body={}, text="[[TIE]]"),
        ],
    )
    ag_rep = evaluate_judge_agreement({"a": j_a, "b": j_b}, warn_only=True)
    assert len(ag_rep.elo_leaderboard) == 2

    # cache_security: empty prompt, dict/str response fallback, UUID mismatch without tools mismatch
    cs_cas = Cassette(
        path=tmp_path / "cs_edge.tape.json",
        interactions=[
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "user", "content": "UUID 11111111-1111-1111-1111-111111111111"}
                    ],
                },
                resp_headers={"X-Cache": "MISS", "X-Cache-Key": "k-uuid"},
                resp_body={"other": 1},
                text="",
            ),
            _make_interaction(
                req_body={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "user", "content": "UUID 22222222-2222-2222-2222-222222222222"}
                    ],
                },
                resp_headers={"X-Cache": "HIT", "X-Cache-Key": "k-uuid"},
                resp_body="raw-str-body",
                text="",
            ),
            _make_interaction(req_body={"model": "gpt-4o"}, text="ok"),
        ],
    )
    cs_rep = audit_cache_security(cs_cas)
    assert any("UUID mismatch" in i.detail for i in cs_rep.issues)

    # citations: non-str/non-seq/non-mapping tool content
    cit_cas = Cassette(
        path=tmp_path / "cit_edge.tape.json",
        interactions=[
            _make_interaction(
                req_body={"messages": [{"role": "tool", "content": 12345}]},
                text="ok",
            )
        ],
    )
    assert verify_citations(cit_cas).sources_detected == 0

    # metamorphic: _try_parse_json_dict invalid json branch via verify_metamorphic_relation
    m_cas = Cassette(
        path=tmp_path / "m_badjson.tape.json",
        interactions=[_make_interaction(req_body={"messages": []}, text="{not-json")],
    )
    assert verify_metamorphic_relation(m_cas, m_cas).passed is True

    # minimize: semantic mismatch on compact_stream_chunks and max_steps=1
    min_cas = Cassette(
        path=tmp_path / "min_edge.tape.json",
        interactions=[
            _make_interaction(
                url="http://localhost:11434/api/chat",
                provider="ollama",
                model="llama3",
                resp_headers={"content-type": "application/x-ndjson"},
                stream_chunks=(
                    '{"model":"llama3","message":{"role":"assistant","content":"a"},"done":false}\n',
                    '{"model":"llama3","message":{"role":"assistant","content":"b"},"done":false}\n',
                    '{"model":"llama3","message":{"role":"assistant","content":"c"},"done":false}\n',
                    '{"model":"llama3","done":true,"prompt_eval_count":10,"eval_count":5}\n',
                ),
                text="abc",
                usage=Usage(input_tokens=10, output_tokens=5, cached_input_tokens=3),
            ),
            _make_interaction(req_body={"messages": []}, text="second"),
        ],
    )
    _, min_saved = compact_stream_chunks(min_cas)
    assert min_saved == 0
    min_res = minimize_cassette(min_cas, lambda c: len(c.interactions) == 2, max_steps=1)
    assert min_res.steps_run == 1

    # multimodal: empty whitespace + invalid base64 in input_audio, non-dict body
    mm_cas = Cassette(
        path=tmp_path / "mm_edge.tape.json",
        interactions=[
            _make_interaction(
                req_body={
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_audio",
                                    "input_audio": {"data": "   ", "format": "wav"},
                                },
                                {
                                    "type": "input_audio",
                                    "input_audio": {"data": "!!!", "format": "wav"},
                                },
                            ],
                        }
                    ]
                }
            ),
            _make_interaction(req_body="raw-str", body_encoding="text"),
        ],
    )
    assert audit_media(mm_cas).total_attachments == 1

    # policy: missing path in _is_cassette_encrypted_on_disk, naive timestamp, stream_chunks scan
    assert _is_cassette_encrypted_on_disk(tmp_path / "nope.tape.json") is False
    pol_file = tmp_path / "pol_stream.tape.json"
    Cassette(
        path=pol_file,
        recorded_at="2020-01-01T00:00:00",
        interactions=[
            _make_interaction(
                stream_chunks=("data: sk-1234567890abcdef1234567890abcdef\n\n",),
                text="ok",
            )
        ],
    ).save()
    pol_rep = evaluate_policy(pol_file, {"forbid_secrets": True, "max_age_days": 10.0})
    assert any(v.rule_id == "POL011" for v in pol_rep.violations)

    # prefix_optimizer: system list, non-dict system, message part cache_control
    po_cas = Cassette(
        path=tmp_path / "po_edge.tape.json",
        interactions=[
            _make_interaction(
                url="https://api.anthropic.com/v1/messages",
                provider="anthropic",
                model="claude-3-5-sonnet-20241022",
                req_body={
                    "anthropic_version": "2023-06-01",
                    "system": ["sys-str", {"other": 1}, 99],
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "hi",
                                    "cache_control": {"type": "ephemeral"},
                                }
                            ],
                        }
                    ],
                },
            ),
            _make_interaction(
                url="https://api.anthropic.com/v1/messages",
                provider="anthropic",
                model="claude-3-5-sonnet-20241022",
                req_body={
                    "anthropic_version": "2023-06-01",
                    "system": 123,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ),
        ],
    )
    opt_po, _ = optimize_cassette_prefix_cache(po_cas, min_breakpoint_chars=1)
    assert len(opt_po.interactions) == 2

    # semantic_diff: content list with {"text": "..."} and non-mapping content
    sd_cas = Cassette(
        path=tmp_path / "sd_edge.tape.json",
        interactions=[
            _make_interaction(
                req_body={
                    "messages": [
                        {"role": "user", "content": [{"text": "hello part"}]},
                        {"role": "user", "content": 12345},
                    ]
                },
                text="ok",
            )
        ],
    )
    assert "hello part" in render_cassette_textconv(sd_cas)

    # temporal_grounding: non-str/non-list msg content, invalid/empty range dates
    tg_cas = Cassette(
        path=tmp_path / "tg_edge.tape.json",
        interactions=[
            _make_interaction(
                req_body={"messages": [{"role": "user", "content": 12345}]},
                text=(
                    "```json\n"
                    '{"start_date": "", "end_date": "2026-01-01"}\n'
                    "```\n"
                    "```json\n"
                    '{"start_date": "2026-02-30", "end_date": "2026-01-01"}\n'
                    "```\n"
                    "```json\n"
                    '{"start_date": "2026-02-30T10:00:00", "end_date": "2026-01-01"}\n'
                    "```\n"
                    "```json\n"
                    '{"start_date": "not-a-date", "end_date": "2026-01-01"}\n'
                    "```"
                ),
            )
        ],
    )
    assert audit_temporal_grounding(tg_cas).inverted_range_count == 0

    # tool_diet: non-str/non-dict/non-list tool content
    td_cas = Cassette(
        path=tmp_path / "td_edge.tape.json",
        interactions=[
            _make_interaction(
                req_body={"messages": [{"role": "tool", "name": "t_num", "content": 12345}]},
                text="ok",
            )
        ],
    )
    assert analyze_tool_output_bloat(td_cas).tool_results_analyzed == 0

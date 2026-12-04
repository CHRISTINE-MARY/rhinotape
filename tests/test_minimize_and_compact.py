"""Tests for Wave 18 Zeller ddmin failure-minimizer & SSE/NDJSON stream chunk compactor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    LLMCallSummary,
    MinimizeResult,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeMode,
    ToolCall,
    Usage,
    compact_stream_chunks,
    minimize_cassette,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.parsers import parse_llm_interaction


def test_ddmin_finds_minimal_two_call_failing_interaction_subset(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "noisy.tape.json")
    for idx in range(10):
        if idx == 2:
            builder.add_openai_chat("step 2", reply="need token_A", model="gpt-4o")
        elif idx == 7:
            builder.add_openai_chat("step 7", reply="CRASH trigger_B", model="gpt-4o")
        else:
            builder.add_openai_chat(f"step {idx}", reply=f"harmless {idx}", model="gpt-4o")
    cas = builder.build()

    # Failure only occurs when BOTH interaction containing "token_A" AND "trigger_B" remain!
    def fails_on_pair(cand: Cassette) -> bool:
        joined = "\n".join(i.llm.text for i in cand.interactions)
        return "token_A" in joined and "trigger_B" in joined

    res = minimize_cassette(cas, fails_on_pair)
    assert isinstance(res, MinimizeResult)
    assert res.original_interactions == 10
    assert res.minimized_interactions == 2
    assert res.reduction_pct == 80.0
    assert [i.llm.text for i in res.cassette.interactions] == ["need token_A", "CRASH trigger_B"]
    assert res.to_dict()["minimized_interactions"] == 2

    # Predicate returning False on initial cassette raises TapeError cleanly
    with pytest.raises(TapeError):
        minimize_cassette(cas, lambda c: False)
    with pytest.raises(ValueError):
        minimize_cassette(cas, lambda c: True, max_steps=0)


def test_compact_stream_chunks_preserves_llm_metadata_and_cuts_chunks(tmp_path: Path) -> None:
    long_text = "word " * 120
    cas = (
        CassetteBuilder(tmp_path / "streams.tape.json")
        .add_openai_chat(
            "stream oai",
            reply=long_text,
            thinking="oai thought",
            tool_calls=[{"name": "t1", "arguments": {"k": 1}}],
            stream=True,
        )
        .add_anthropic_message(
            "stream anth",
            reply=long_text,
            thinking="anth thought",
            tool_calls=[{"name": "t2", "arguments": {"x": 2}}],
            stream=True,
        )
        .add_gemini_generate(
            "stream gem",
            reply=long_text,
            thinking="gem thought",
            tool_calls=[{"name": "t3", "arguments": {"y": 3}}],
            stream=True,
        )
        .build()
    )
    orig_chunk_total = sum(len(i.response.stream_chunks or ()) for i in cas.interactions)
    compacted, saved = compact_stream_chunks(cas)
    new_chunk_total = sum(len(i.response.stream_chunks or ()) for i in compacted.interactions)

    assert saved > 0
    assert new_chunk_total < orig_chunk_total
    for orig_i, new_i in zip(cas.interactions, compacted.interactions, strict=True):
        assert new_i.llm.text == orig_i.llm.text
        assert new_i.llm.thinking == orig_i.llm.thinking
        assert [(t.name, t.arguments) for t in new_i.llm.tool_calls] == [
            (t.name, t.arguments) for t in orig_i.llm.tool_calls
        ]
        assert new_i.llm.usage == orig_i.llm.usage


def test_minimize_cli_subprocess_and_direct_compaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_min.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("ok1", reply="ok1").add_openai_chat(
        "boom_turn",
        reply=" ".join(["badchunk"] * 40) + " BUG_MARKER",
        stream=True,
    ).add_openai_chat("ok3", reply="ok3").save(cas_path)

    check_script = tmp_path / "repro.py"
    check_script.write_text(
        """
import os, sys
from pathlib import Path
from rhinotape import Cassette

p = Path(sys.argv[1])
cas = Cassette.load(p)
if any("BUG_MARKER" in i.llm.text for i in cas.interactions):
    sys.exit(2)
sys.exit(0)
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_cas = tmp_path / "minimized.tape.json"
    assert (
        cli_main(
            [
                "minimize",
                str(cas_path),
                "-o",
                str(out_cas),
                "--compact-streams",
                "--json",
                "--",
                sys.executable,
                str(check_script),
                "{cassette}",
            ]
        )
        == 0
    )
    res: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert res["original_interactions"] == 3
    assert res["minimized_interactions"] == 1
    assert res["chunks_compacted"] > 0
    loaded = Cassette.load(out_cas)
    assert len(loaded.interactions) == 1
    assert "BUG_MARKER" in loaded.interactions[0].llm.text

    # Direct compaction mode without `-- <cmd>`
    compact_only = tmp_path / "compact_only.tape.json"
    assert cli_main(["minimize", str(cas_path), "-o", str(compact_only), "--compact-streams"]) == 0
    assert len(Cassette.load(compact_only).interactions) == 3


def test_compact_openai_responses_stream_preserves_cached_and_reasoning_tokens(
    tmp_path: Path,
) -> None:
    sse_frames = [
        b'data: {"type":"response.created","response":{"model":"o4-mini"}}\n\n',
        b'data: {"type":"response.reasoning_summary_text.delta","delta":"step 1, "}\n\n',
        b'data: {"type":"response.reasoning_summary_text.delta","delta":"step 2"}\n\n',
        b'data: {"type":"response.output_text.delta","delta":"Hello "}\n\n',
        b'data: {"type":"response.output_text.delta","delta":"Responses "}\n\n',
        b'data: {"type":"response.output_text.delta","delta":"API!"}\n\n',
        (
            b'data: {"type":"response.function_call_arguments.done",'
            b'"call_id":"fc_1","name":"lookup","arguments":"{\\"id\\": 42}"}\n\n'
        ),
        (
            b'data: {"type":"response.completed","response":{"model":"o4-mini",'
            b'"output":[{"type":"reasoning","summary":'
            b'[{"type":"summary_text","text":"step 1, step 2"}]},'
            b'{"type":"message","role":"assistant","content":'
            b'[{"type":"output_text","text":"Hello Responses API!"}]},'
            b'{"type":"function_call","call_id":"fc_1","name":"lookup",'
            b'"arguments":"{\\"id\\": 42}"}],'
            b'"usage":{"input_tokens":120,"output_tokens":45,"total_tokens":165,'
            b'"input_tokens_details":{"cached_tokens":80},'
            b'"output_tokens_details":{"reasoning_tokens":25}}}}\n\n'
        ),
    ]

    class _ResponsesSSE(httpx.SyncByteStream):
        def __iter__(self) -> Any:
            yield from sse_frames

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ResponsesSSE(),
        )

    cas_path = tmp_path / "responses_stream.tape.json"
    req_payload = {"model": "o4-mini", "input": "lookup 42", "stream": True}
    with tape(cas_path, mode=TapeMode.RECORD):
        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            with client.stream(
                "POST", "https://api.openai.com/v1/responses", json=req_payload
            ) as r:
                _ = r.read()

    cas = Cassette.load(cas_path)
    orig_inter = cas.interactions[0]
    expected_usage = Usage(
        input_tokens=120,
        output_tokens=45,
        cached_input_tokens=80,
        reasoning_tokens=25,
    )
    assert orig_inter.llm.usage == expected_usage
    assert len(orig_inter.response.stream_chunks or ()) == 8

    compacted, saved = compact_stream_chunks(cas)
    comp_inter = compacted.interactions[0]
    comp_chunks = comp_inter.response.stream_chunks
    assert saved > 0
    assert comp_chunks is not None
    assert len(comp_chunks) < len(orig_inter.response.stream_chunks or ())
    assert comp_inter.llm.usage == expected_usage

    joined_compacted = "".join(comp_chunks)
    assert '"input_tokens_details"' in joined_compacted
    assert '"output_tokens_details"' in joined_compacted
    assert '"input_token_details"' not in joined_compacted
    assert '"output_token_details"' not in joined_compacted

    compacted.save()
    with tape(cas_path, mode=TapeMode.REPLAY):
        with httpx.Client() as client:
            with client.stream(
                "POST", "https://api.openai.com/v1/responses", json=req_payload
            ) as r:
                replayed_text = r.read().decode("utf-8")

    reparsed = parse_llm_interaction(
        url="https://api.openai.com/v1/responses",
        request_body=req_payload,
        response_body=None,
        stream_chunks=(replayed_text,),
        content_type="text/event-stream",
    )
    assert reparsed.usage == expected_usage
    assert reparsed.text == "Hello Responses API!"
    assert reparsed.thinking == "step 1, step 2"
    assert [(t.name, t.arguments, t.call_id) for t in reparsed.tool_calls] == [
        ("lookup", {"id": 42}, "fc_1")
    ]


def _stream_inter(
    url: str,
    provider: str,
    model: str,
    chunks: tuple[str, ...],
    arg_value: dict[str, Any] | str,
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body={"model": model},
            fingerprint="fp",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=chunks,
        ),
        llm=LLMCallSummary(
            provider=provider,
            model=model,
            usage=Usage(input_tokens=10, output_tokens=5),
            tool_calls=(ToolCall(name="fn", arguments=arg_value, call_id="c_0"),),
            is_stream=True,
        ),
    )


def test_compact_stream_chunks_preserves_string_tool_call_arguments(tmp_path: Path) -> None:
    gem_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:streamGenerateContent"
    )
    responses_chunks = (
        'data: {"type":"response.created","response":{"model":"gpt-4o"}}\n\n',
        'data: {"type":"response.in_progress","response":{"model":"gpt-4o"}}\n\n',
        (
            'data: {"type":"response.output_item.added",'
            '"item":{"id":"i1","type":"function_call","name":"fn"}}\n\n'
        ),
        (
            'data: {"type":"response.function_call_arguments.done",'
            '"call_id":"c_0","name":"fn","arguments":"{\\"city\\": \\"Paris"}\n\n'
        ),
        (
            'data: {"type":"response.completed","response":{"model":"gpt-4o",'
            '"usage":{"input_tokens":10,"output_tokens":5}}}\n\n'
        ),
    )
    chat_chunks = (
        'data: {"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n',
        (
            'data: {"model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":'
            '[{"index":0,"id":"c_0","type":"function",'
            '"function":{"name":"fn","arguments":"{\\"city\\": "}}]}}]}\n\n'
        ),
        (
            'data: {"model":"gpt-4o","choices":[{"index":0,"delta":{"tool_calls":'
            '[{"index":0,"function":{"arguments":"\\"Paris"}}]},"finish_reason":"tool_calls"}]}\n\n'
        ),
        (
            'data: {"model":"gpt-4o","choices":[],'
            '"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n'
        ),
        "data: [DONE]\n\n",
    )
    anth_chunks = (
        (
            'event: message_start\ndata: {"type":"message_start","message":'
            '{"model":"claude-3-5-sonnet-20241022","usage":{"input_tokens":10,"output_tokens":0}}}\n\n'
        ),
        (
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
            '"content_block":{"type":"tool_use","id":"c_0","name":"fn","input":{}}}\n\n'
        ),
        (
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"input_json_delta","partial_json":"{\\"city\\": "}}\n\n'
        ),
        (
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
            '"delta":{"type":"input_json_delta","partial_json":"\\"Paris"}}\n\n'
        ),
        (
            'event: message_delta\ndata: {"type":"message_delta",'
            '"delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}\n\n'
        ),
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    )
    gem_chunks = (
        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":""}]}}]}\n\n',
        'data: {"candidates":[{"content":{"role":"model","parts":[{"text":""}]}}]}\n\n',
        (
            'data: {"candidates":[{"content":{"role":"model","parts":'
            '[{"functionCall":{"name":"fn","args":"{\\"city\\": \\"Paris"}}]},'
            '"finishReason":"STOP"}]}\n\n'
        ),
        (
            'data: {"usageMetadata":{"promptTokenCount":10,'
            '"candidatesTokenCount":5,"totalTokenCount":15}}\n\n'
        ),
    )

    unparsed_arg = '{"city": "Paris'
    unparsed_cas = Cassette(
        path=tmp_path / "unparsed_str_args.tape.json",
        interactions=[
            _stream_inter(
                "https://api.openai.com/v1/responses",
                "openai",
                "gpt-4o",
                responses_chunks,
                unparsed_arg,
            ),
            _stream_inter(
                "https://api.openai.com/v1/chat/completions",
                "openai",
                "gpt-4o",
                chat_chunks,
                unparsed_arg,
            ),
            _stream_inter(
                "https://api.anthropic.com/v1/messages",
                "anthropic",
                "claude-3-5-sonnet-20241022",
                anth_chunks,
                unparsed_arg,
            ),
            _stream_inter(gem_url, "gemini", "gemini-2.5-flash", gem_chunks, unparsed_arg),
        ],
    )
    comp_unparsed, saved_unparsed = compact_stream_chunks(unparsed_cas)
    assert saved_unparsed > 0
    double_encoded_unparsed = json.dumps(json.dumps(unparsed_arg))
    for orig_i, new_i in zip(unparsed_cas.interactions, comp_unparsed.interactions, strict=True):
        assert len(new_i.response.stream_chunks or ()) < len(orig_i.response.stream_chunks or ())
        joined = "".join(new_i.response.stream_chunks or ())
        assert double_encoded_unparsed not in joined
        assert new_i.llm.tool_calls[0].arguments == unparsed_arg

    raw_json_arg = '{"city": "Paris"}'
    raw_json_cas = Cassette(
        path=tmp_path / "raw_json_str_args.tape.json",
        interactions=[
            _stream_inter(
                "https://api.openai.com/v1/responses",
                "openai",
                "gpt-4o",
                responses_chunks,
                raw_json_arg,
            ),
            _stream_inter(
                "https://api.openai.com/v1/chat/completions",
                "openai",
                "gpt-4o",
                chat_chunks,
                raw_json_arg,
            ),
            _stream_inter(
                "https://api.anthropic.com/v1/messages",
                "anthropic",
                "claude-3-5-sonnet-20241022",
                anth_chunks,
                raw_json_arg,
            ),
            _stream_inter(gem_url, "gemini", "gemini-2.5-flash", gem_chunks, raw_json_arg),
        ],
    )
    comp_raw, saved_raw = compact_stream_chunks(raw_json_cas)
    assert saved_raw > 0
    double_encoded_raw = json.dumps(json.dumps(raw_json_arg))
    for orig_i, new_i in zip(raw_json_cas.interactions, comp_raw.interactions, strict=True):
        assert len(new_i.response.stream_chunks or ()) < len(orig_i.response.stream_chunks or ())
        joined = "".join(new_i.response.stream_chunks or ())
        assert double_encoded_raw not in joined
        assert new_i.llm.tool_calls[0].arguments == {"city": "Paris"}
    gem_payload = json.loads((comp_raw.interactions[3].response.stream_chunks or ("",))[0][6:])
    assert gem_payload["candidates"][0]["content"]["parts"][0]["functionCall"]["args"] == {
        "city": "Paris"
    }

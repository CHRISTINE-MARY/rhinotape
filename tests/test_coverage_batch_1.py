"""Comprehensive offline unit tests covering remaining branches for batch 1 modules."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    CorruptCassetteError,
    TapeAssertionError,
    TapeError,
    TapeMode,
    TapeNotFoundError,
    UnmatchedRequestError,
    WSCassette,
    WSFrame,
    ws_tape,
)
from rhinotape.cassette import Cassette
from rhinotape.context_window import (
    _allocate_segment_tokens,
    _extract_finish_reason,
    _extract_segment_chars,
    _text_char_len,
    inspect_context_window,
    render_context_text,
    resolve_context_window,
    run_context_cli,
)
from rhinotape.dataset import (
    _build_sft_record,
    _extract_request_conversation,
    _flatten_block_text,
    _format_assistant_text_fallback,
    _load_cassettes_from_target,
    _redact_dataset_value,
    _strip_cassette_stem,
    export_dataset_jsonl,
    extract_dpo_pairs,
    extract_sft_records,
)
from rhinotape.dataset import (
    _parse_json_args as dataset_parse_json_args,
)
from rhinotape.embeddings import (
    EmbeddingAuditIssue,
    _compact_raw_vec,
    _decode_embedding_vector,
    _extract_input_texts,
    _extract_turn_vectors,
    audit_embeddings,
    compact_cassette_embeddings,
    cosine_similarity,
    render_embeddings_text,
    run_embeddings_cli,
)
from rhinotape.eval_bridges import (
    _coerce_cassettes,
    _content_to_text,
    _decode_vcr_body,
    _emit_yaml_lines,
    _extract_prompt_and_messages,
    _flatten_vcr_headers,
    _yaml_key,
    _yaml_scalar,
    export_to_langsmith_jsonl,
    export_to_promptfoo,
    export_to_vcrpy,
    import_from_vcrpy,
    run_eval_bridge_cli,
)
from rhinotape.jsonschema_validator import (
    _check_format,
    _compile_schema_regex,
    _resolve_local_ref,
    extract_declared_response_schema,
    load_json_schema,
    validate_json_schema,
)
from rhinotape.mock import CassetteBuilder
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    ToolCall,
    Usage,
)
from rhinotape.scrubbing import resolve_pii_patterns
from rhinotape.synth import (
    run_synth_cli,
    synthesize_cassette_from_schema,
    synthesize_json_value,
)
from rhinotape.tool_contracts import (
    _extract_declared_tool_specs,
    _extract_openapi_operations,
    _load_openapi_spec,
    render_contracts_markdown,
    render_contracts_text,
    run_contracts_cli,
    validate_tool_contracts,
)
from rhinotape.trajectory import (
    _extract_answered_tool_call_ids,
    _extract_declared_tools,
    analyze_trajectory,
    render_trajectory_markdown,
    render_trajectory_text,
    run_trajectory_cli,
)
from rhinotape.transpile import (
    _block_text,
    _encode_target_request,
    _encode_target_response,
    _extract_canonical_request,
    _resolve_target_model,
    run_transpile_cli,
    transpile_cassette,
    transpile_interaction,
)
from rhinotape.transpile import (
    _parse_json_args as transpile_parse_json_args,
)
from rhinotape.websocket_tape import (
    RecordingWebSocket,
    ReplayWebSocket,
    _decode_raw_ws_payload,
    _decoded_b64_len,
    _detect_ws_provider,
    _encode_ws_outbound_frame,
    _normalize_ws_compare_key,
    _parse_ws_json_args,
    _WSAssertionsMixin,
    summarize_ws_realtime,
)


def _mk_interaction(
    *,
    url: str = "https://api.openai.com/v1/chat/completions",
    method: str = "POST",
    req_body: Any = None,
    req_encoding: str = "json",
    status_code: int = 200,
    resp_body: Any = None,
    resp_encoding: str = "json",
    stream_chunks: tuple[str, ...] | None = None,
    provider: str = "openai",
    model: str = "gpt-4o",
    text: str = "",
    thinking: str = "",
    tool_calls: tuple[ToolCall, ...] = (),
    input_tokens: int = 0,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method=method,
            url=url,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint="fp_1",
            body_encoding=req_encoding,
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers={"content-type": "application/json"},
            body=resp_body,
            body_encoding=resp_encoding,
            stream_chunks=stream_chunks,
        ),
        latency_ms=12.5,
        llm=LLMCallSummary(
            provider=provider,
            model=model,
            text=text,
            thinking=thinking,
            tool_calls=tool_calls,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
            ),
        ),
    )


# ---------------------------------------------------------------------------
# 1. eval_bridges.py
# ---------------------------------------------------------------------------


def test_eval_bridges_coerce_extract_and_promptfoo_edges(tmp_path: Path) -> None:
    cas_file = tmp_path / "one.tape.json"
    cas = (
        CassetteBuilder(cas_file)
        .add_openai_chat("hello", reply="{not valid json", model="gpt-4o")
        .build()
    )
    cas.save()

    # Single Cassette coercion and Path file/dir coercion
    assert len(_coerce_cassettes(cas)) == 1
    assert len(_coerce_cassettes(cas_file)) == 1
    assert len(_coerce_cassettes(tmp_path)) == 1

    with pytest.raises(TapeNotFoundError):
        _coerce_cassettes(tmp_path / "missing.tape.json")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        _coerce_cassettes(empty_dir)

    with pytest.raises(TypeError):
        _coerce_cassettes(["not_a_cassette"])  # type: ignore[list-item]

    assert _content_to_text(["a", {"text": "b"}, {"content": "c"}, {"other": 1}]) == "a\nb\nc"

    # Prompt extraction branches
    assert _extract_prompt_and_messages(_mk_interaction(req_body="raw")) == ("", [])

    gem_inter = _mk_interaction(
        req_body={
            "system": [{"text": "sys list"}],
            "contents": [{"role": "user", "parts": [{"text": "gemini prompt"}]}],
        }
    )
    prompt, msgs = _extract_prompt_and_messages(gem_inter)
    assert prompt == "gemini prompt"
    assert msgs[0]["role"] == "system"

    str_sys_inter = _mk_interaction(
        req_body={
            "system": "sys str",
            "messages": [{"role": "assistant", "content": "only assistant"}],
        }
    )
    p2, _ = _extract_prompt_and_messages(str_sys_inter)
    assert p2 == "only assistant"

    inp_inter = _mk_interaction(req_body={"input": "from input"})
    assert _extract_prompt_and_messages(inp_inter)[0] == "from input"

    prompt_inter = _mk_interaction(req_body={"prompt": "from prompt"})
    assert _extract_prompt_and_messages(prompt_inter)[0] == "from prompt"

    with pytest.raises(ValueError):
        export_to_promptfoo(cas, min_similarity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        export_to_promptfoo(cas, min_similarity=1.5)

    # Empty interaction skipped and fallback providers when none discovered
    empty_inter = _mk_interaction(req_body={"messages": []}, provider="unknown", model="")
    empty_cas = Cassette(path=tmp_path / "empty_turn.tape.json", interactions=[empty_inter])
    pf = export_to_promptfoo(empty_cas)
    assert pf["providers"] == ["openai:gpt-4o"]
    assert pf["tests"] == []
    assert export_to_langsmith_jsonl(empty_cas) == ""

    # Malformed JSON reply still emits promptfoo test without is-json assert
    pf_bad = export_to_promptfoo(cas)
    assert all(a["type"] != "is-json" for a in pf_bad["tests"][0]["assert"])


def test_eval_bridges_yaml_vcr_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _yaml_scalar(None) == "null"
    assert _yaml_scalar(False) == "false"
    assert _yaml_scalar(True) == "true"
    assert _yaml_scalar(object()).startswith('"')
    assert _yaml_key("has space") == '"has space"'

    assert _emit_yaml_lines({}, 0) == ["{}"]
    assert _emit_yaml_lines([], 0) == ["[]"]
    assert _emit_yaml_lines("scalar", 0) == ['"scalar"']
    yaml_lines = _emit_yaml_lines(
        {
            "empty_map": {},
            "empty_list": [],
            "items": [
                {},
                {"empty_sub": {}, "empty_arr": [], "non_empty": [1]},
                {"nested": {"k": "v"}},
                {"arr": ["x"]},
                [],
                ["nested_item"],
            ],
        },
        0,
    )
    rendered = "\n".join(yaml_lines)
    assert "empty_map: {}" in rendered
    assert "empty_list: []" in rendered
    assert "- {}" in rendered
    assert "- []" in rendered

    # export_to_vcrpy empty/text/unknown status code
    inter_empty = _mk_interaction(
        req_body=None,
        req_encoding="empty",
        status_code=999,
        resp_body=None,
        resp_encoding="empty",
    )
    inter_text = _mk_interaction(
        req_body="hello",
        req_encoding="text",
        status_code=200,
        resp_body="world",
        resp_encoding="text",
    )
    vcr = export_to_vcrpy(
        Cassette(path=tmp_path / "v.tape.json", interactions=[inter_empty, inter_text])
    )
    assert vcr["interactions"][0]["request"]["body"] is None
    assert vcr["interactions"][0]["response"]["status"]["message"] == ""
    assert vcr["interactions"][1]["request"]["body"] == "hello"
    assert vcr["interactions"][1]["response"]["body"]["string"] == "world"

    assert _flatten_vcr_headers("invalid") == {}
    assert _flatten_vcr_headers({"X-Test": "abc"}) == {"X-Test": "abc"}
    assert _decode_vcr_body(None) == (None, "empty")
    assert _decode_vcr_body({"a": 1}) == ({"a": 1}, "json")
    assert _decode_vcr_body(b'{"b": 2}') == ({"b": 2}, "json")
    assert _decode_vcr_body(42) == ("42", "text")

    # import_from_vcrpy error cases and body encodings
    with pytest.raises(ValueError, match="UTF-8"):
        import_from_vcrpy(b"\xff\xfe")
    with pytest.raises(TypeError):
        import_from_vcrpy(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mapping"):
        import_from_vcrpy("[]")
    with pytest.raises(ValueError, match="must be a mapping"):
        import_from_vcrpy({"version": 1, "interactions": ["bad"]})
    with pytest.raises(ValueError, match="missing 'request'"):
        import_from_vcrpy({"version": 1, "interactions": [{"request": {}}]})
    with pytest.raises(ValueError, match="missing request URI"):
        import_from_vcrpy(
            {"version": 1, "interactions": [{"request": {"method": "GET"}, "response": {}}]}
        )
    with pytest.raises(ValueError, match="invalid status code"):
        import_from_vcrpy(
            {
                "version": 1,
                "interactions": [
                    {
                        "request": {"method": "GET", "uri": "https://example.com"},
                        "response": {"status": {"code": True}},
                    }
                ],
            }
        )

    b64_json = base64.b64encode(b'{"ok":true}').decode("ascii")
    imported = import_from_vcrpy(
        {
            "version": 1,
            "interactions": [
                {
                    "request": {
                        "method": "POST",
                        "uri": "https://api.openai.com/v1/chat/completions",
                    },
                    "response": {"status": 201, "body": {"string": b'{"id":"1"}'}},
                },
                {
                    "request": {"method": "GET", "uri": "https://example.com/1"},
                    "response": {"status": "bad_ignored", "body": {"base64_string": b64_json}},
                },
                {
                    "request": {"method": "GET", "uri": "https://example.com/2"},
                    "response": {"status": 200, "body": {"string": 123}},
                },
                {
                    "request": {"method": "GET", "uri": "https://example.com/3"},
                    "response": {"status": 200, "body": "raw string body"},
                },
                {
                    "request": {"method": "GET", "uri": "https://example.com/4"},
                    "response": {"status": 200, "body": 999},
                },
            ],
        }
    )
    assert len(imported.interactions) == 5
    assert imported.interactions[1].response.body == {"ok": True}

    # CLI paths
    tape_path = tmp_path / "cli.tape.json"
    CassetteBuilder(tape_path).add_openai_chat("hi", reply="hello", model="gpt-4o").save()

    assert run_eval_bridge_cli("export", tape_path, fmt="promptfoo-json") == 0
    out_pf_json = capsys.readouterr().out
    assert '"providers"' in out_pf_json

    assert run_eval_bridge_cli("export", tape_path, fmt="promptfoo", as_json=True) == 0
    assert '"tests"' in capsys.readouterr().out

    assert run_eval_bridge_cli("export", tape_path, fmt="promptfoo", as_json=False) == 0
    assert "prompts:" in capsys.readouterr().out

    with pytest.raises(ValueError):
        run_eval_bridge_cli("export", tape_path, fmt="unknown_fmt")

    with pytest.raises(TapeNotFoundError):
        run_eval_bridge_cli("import-vcr", tmp_path / "no_such_vcr.json")

    vcr_file = tmp_path / "vcr.json"
    vcr_ok = export_to_vcrpy(
        Cassette(
            path=tmp_path / "v_ok.tape.json",
            interactions=[inter_text],
        )
    )
    vcr_file.write_text(json.dumps(vcr_ok), encoding="utf-8")
    assert (
        run_eval_bridge_cli(
            "import-vcr", vcr_file, output=tmp_path / "reimported.tape.json", as_json=True
        )
        == 0
    )
    assert '"records_count": 1' in capsys.readouterr().out

    with pytest.raises(ValueError):
        run_eval_bridge_cli("unknown_action", tape_path)


# ---------------------------------------------------------------------------
# 2. transpile.py
# ---------------------------------------------------------------------------


def test_transpile_helpers_and_multiformat_roundtrips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _block_text(None) == ""
    assert _block_text(["a", {"text": "b"}]) == "a\nb"
    assert _block_text({"text": "t"}) == "t"
    assert _block_text({"parts": [{"text": "p"}]}) == "p"
    assert _block_text(123) == "123"

    assert transpile_parse_json_args('{"x": 1}') == {"x": 1}
    assert transpile_parse_json_args("not json") == {"value": "not json"}

    # Canonical request extraction: non-dict, anthropic blocks, gemini contents, prompt fallback
    sys_p, msgs_p, tools_p = _extract_canonical_request("plain")
    assert sys_p == [] and msgs_p[0]["text"] == "plain" and tools_p == []

    ant_body = {
        "system": "Be brief",
        "messages": [
            "skip_non_dict",
            {"role": "developer", "content": "dev rule"},
            {
                "role": "assistant",
                "content": [
                    "skip_non_dict_blk",
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"q": "a"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "result_ok"},
                    {"type": "text", "text": "thanks"},
                ],
            },
            {"role": "tool", "tool_call_id": "tu_1", "name": "lookup", "content": "res2"},
        ],
        "tools": [
            "skip_non_dict",
            {"functionDeclarations": ["skip", {"name": "g_fn", "description": "d"}]},
        ],
    }
    sys_a, msgs_a, tools_a = _extract_canonical_request(ant_body)
    assert sys_a == ["Be brief", "dev rule"]
    assert any(m["role"] == "tool" for m in msgs_a)
    assert tools_a[0]["name"] == "g_fn"

    gem_body = {
        "contents": [
            "skip_non_dict",
            {
                "role": "model",
                "parts": [
                    "skip_non_dict_part",
                    {"text": "thinking"},
                    {"functionCall": {"name": "search", "args": {"k": "v"}}},
                ],
            },
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "search", "response": {"hits": 1}}}],
            },
        ]
    }
    _, msgs_g, _ = _extract_canonical_request(gem_body)
    assert msgs_g[0]["role"] == "assistant"
    assert msgs_g[1]["role"] == "tool"

    _, msgs_fb, _ = _extract_canonical_request({"prompt": "hi"})
    assert msgs_fb[0]["text"] == "hi"

    # Model resolution matching source provider
    assert _resolve_target_model("gpt-4o-mini", "openai", None) == "gpt-4o-mini"
    assert _resolve_target_model("claude-3-7-sonnet", "anthropic", None) == "claude-3-7-sonnet"
    assert _resolve_target_model("gemini-2.5-pro", "gemini", None) == "gemini-2.5-pro"

    # Request encoding with tools + tool calls across all 3 providers
    sample_msgs = [
        {"role": "user", "text": "go", "tool_calls": []},
        {
            "role": "assistant",
            "text": "calling",
            "tool_calls": [{"id": "c1", "name": "fn", "arguments": {"a": 1}}],
        },
        {"role": "tool", "tool_call_id": "c1", "tool_name": "fn", "text": "ok"},
    ]
    sample_tools = [{"name": "fn", "description": "desc", "parameters": {"type": "object"}}]
    _, oai_req = _encode_target_request("openai", "gpt-4o", ["sys"], sample_msgs, sample_tools)
    assert "tools" in oai_req and oai_req["messages"][-1]["role"] == "tool"
    _, ant_req = _encode_target_request(
        "anthropic", "claude-sonnet-4", ["sys"], sample_msgs, sample_tools
    )
    assert ant_req["messages"][1]["content"][0]["type"] == "text"
    _, gem_req = _encode_target_request(
        "gemini", "gemini-2.5-flash", ["sys"], sample_msgs, sample_tools
    )
    assert gem_req["contents"][1]["parts"][0]["text"] == "calling"

    # Response encoding: errors, thinking, empty bodies
    err_inter = _mk_interaction(status_code=500, resp_body={"error": "boom"})
    assert _encode_target_response("anthropic", "claude", err_inter)["type"] == "error"
    assert _encode_target_response("gemini", "gem", err_inter)["error"]["code"] == 500

    rich_inter = _mk_interaction(
        thinking="deep thought",
        text="",
        tool_calls=(ToolCall(name="fn", arguments={"x": 1}, call_id="c1"),),
    )
    assert (
        _encode_target_response("openai", "gpt-4o", rich_inter)["choices"][0]["message"][
            "reasoning_content"
        ]
        == "deep thought"
    )
    assert (
        _encode_target_response("anthropic", "claude", rich_inter)["content"][0]["type"]
        == "thinking"
    )
    assert (
        _encode_target_response("gemini", "gem", rich_inter)["candidates"][0]["content"]["parts"][
            0
        ]["thought"]
        is True
    )

    empty_inter = _mk_interaction(text="", tool_calls=())
    assert _encode_target_response("anthropic", "claude", empty_inter)["content"] == [
        {"type": "text", "text": ""}
    ]
    assert _encode_target_response("gemini", "gem", empty_inter)["candidates"][0]["content"][
        "parts"
    ] == [{"text": ""}]

    # transpile_interaction & transpile_cassette & CLI
    tr = transpile_interaction(rich_inter, target_provider="anthropic")
    assert tr.llm.provider == "anthropic"

    with pytest.raises(TapeNotFoundError):
        transpile_cassette(tmp_path / "missing.tape.json", target_provider="openai")

    src_path = tmp_path / "src.tape.json"
    out_path = tmp_path / "out.tape.json"
    CassetteBuilder(src_path).add_openai_chat("hello", reply="world", model="gpt-4o").save()
    assert run_transpile_cli(src_path, output=out_path, to_provider="gemini", as_json=False) == 0
    assert "Transpiled 1 interaction(s) -> gemini" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 3. dataset.py
# ---------------------------------------------------------------------------


def test_dataset_normalization_sft_dpo_and_atomic_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_file = tmp_path / "chat.json"
    cas = (
        CassetteBuilder(src_file)
        .add_openai_chat("Hi there", reply="Hello!", model="gpt-4o", output_tokens=5)
        .build()
    )
    cas.save()

    assert len(_load_cassettes_from_target(src_file)) == 1
    with pytest.raises(TypeError):
        _load_cassettes_from_target(["bad"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        _load_cassettes_from_target(123)  # type: ignore[arg-type]

    assert _strip_cassette_stem("dir/sample.json") == "dir/sample"
    assert _strip_cassette_stem("sample.json") == "sample"

    assert _flatten_block_text({"type": "tool_result", "content": "ok"}) == "ok"
    assert '"fn"' in _flatten_block_text({"functionCall": {"name": "fn", "args": {"a": 1}}})
    assert '"res"' in _flatten_block_text({"functionResponse": {"response": {"res": 2}}})
    assert _flatten_block_text({"content": "nested"}) == "nested"
    assert _flatten_block_text({"unknown": 1}) == ""

    assert dataset_parse_json_args('{"k": 1}') == {"k": 1}
    assert dataset_parse_json_args("raw_txt") == {"raw": "raw_txt"}

    # _extract_request_conversation branches
    assert _extract_request_conversation("plain str") == (
        [{"role": "user", "content": "plain str"}],
        None,
    )
    assert _extract_request_conversation(123) == ([], None)

    oai_tool_msgs, oai_tools = _extract_request_conversation(
        {
            "tools": [{"type": "function", "function": {"name": "t"}}],
            "messages": [
                "skip_non_dict",
                {"role": "developer", "content": ["str_blk"]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        "skip_bad_tc",
                        {"id": "c1", "function": {"name": "t", "arguments": {"x": 1}}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "done"},
            ],
        }
    )
    assert oai_tools is not None
    assert oai_tool_msgs[0]["role"] == "system"
    assert oai_tool_msgs[1]["tool_calls"][0]["id"] == "c1"
    assert oai_tool_msgs[2]["tool_call_id"] == "c1"

    assert _extract_request_conversation({"input": "text_in"})[0][0]["content"] == "text_in"
    assert _extract_request_conversation({"input": ["str_in"]})[0][0]["content"] == "str_in"
    assert (
        _extract_request_conversation(
            {"contents": ["skip", {"role": "model", "parts": [{"text": "m"}]}]}
        )[0][0]["role"]
        == "assistant"
    )
    sys_msg_conv, _ = _extract_request_conversation({"system": "sys", "prompt": "p"})
    assert [m["role"] for m in sys_msg_conv] == ["system", "user"]
    assert _extract_request_conversation({"system": "sys"})[0][0]["role"] == "system"

    assert _format_assistant_text_fallback("", [{"name": "a", "arguments": {}}]).startswith("[")
    assert _format_assistant_text_fallback("hi", [{"name": "a", "arguments": {}}]).startswith(
        "hi\n\n["
    )
    assert _format_assistant_text_fallback("", []) == ""

    # _build_sft_record branches
    assert (
        _build_sft_record(
            "openai",
            [{"role": "user", "content": "u"}],
            None,
            "",
            [],
            include_tools=True,
            include_system=True,
        )
        is None
    )
    oai_rec = _build_sft_record(
        "openai",
        [{"role": "user", "content": "u"}],
        [{"type": "function", "function": {"name": "fn"}}],
        "ok",
        [],
        include_tools=True,
        include_system=True,
    )
    assert oai_rec is not None and "tools" in oai_rec

    ant_rec = _build_sft_record(
        "anthropic",
        [{"role": "tool", "tool_call_id": "c1", "content": "res"}],
        None,
        "final",
        [],
        include_tools=True,
        include_system=True,
    )
    assert ant_rec is not None and ant_rec["messages"][0]["content"][0]["type"] == "tool_result"

    sgpt_rec = _build_sft_record(
        "sharegpt",
        [{"role": "user", "content": "u"}],
        None,
        "ok",
        [{"id": "c1", "name": "fn", "arguments": {"a": 1}}],
        include_tools=True,
        include_system=True,
    )
    assert sgpt_rec is not None and sgpt_rec["conversations"][-1]["from"] == "function_call"

    alp_rec = _build_sft_record(
        "alpaca",
        [{"role": "user", "content": "q1"}, {"role": "user", "content": "q2"}],
        None,
        "ans",
        [],
        include_tools=True,
        include_system=False,
    )
    assert alp_rec == {"instruction": "q1", "input": "q2", "output": "ans"}

    # extract_sft_records filters & errors
    with pytest.raises(ValueError, match="Unsupported SFT dataset format"):
        extract_sft_records([cas], fmt="parquet")

    inter_no_msgs = _mk_interaction(req_body={}, text="reply", output_tokens=5)
    inter_no_reply = _mk_interaction(
        req_body={"messages": [{"role": "user", "content": "u"}]}, text="", output_tokens=5
    )
    inter_low_tok = _mk_interaction(
        req_body={"messages": [{"role": "user", "content": "u"}]}, text="hi", output_tokens=1
    )
    inter_pii_tools = _mk_interaction(
        req_body={
            "messages": [{"role": "user", "content": "email me@example.com"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "fn", "description": "mail me@example.com"},
                }
            ],
        },
        text="sent",
        output_tokens=10,
    )
    mix_cas = Cassette(
        path=tmp_path / "mix.tape.json",
        interactions=[inter_no_msgs, inter_no_reply, inter_low_tok, inter_pii_tools],
    )
    sft_recs, sft_stats = extract_sft_records([mix_cas], min_output_tokens=5, redact_pii=True)
    assert len(sft_recs) == 1
    assert sft_stats.filtered_skipped == 3
    assert "[REDACTED" in sft_recs[0]["tools"][0]["function"]["description"]

    # extract_dpo_pairs error, empty, identical, and duplicate branches
    err_inter = _mk_interaction(
        status_code=500, req_body={"messages": [{"role": "user", "content": "p"}]}
    )
    empty_inter = _mk_interaction(
        req_body={"messages": [{"role": "user", "content": "p"}]}, text=""
    )
    same_a = _mk_interaction(
        req_body={"messages": [{"role": "user", "content": "same"}]}, text="identical"
    )
    diff_1 = _mk_interaction(req_body={"messages": [{"role": "user", "content": "q"}]}, text="good")
    diff_2 = _mk_interaction(req_body={"messages": [{"role": "user", "content": "q"}]}, text="good")
    bad_1 = _mk_interaction(req_body={"messages": [{"role": "user", "content": "q"}]}, text="bad")

    chosen_cas = Cassette(
        path=tmp_path / "ch.tape.json",
        interactions=[err_inter, empty_inter, same_a, diff_1, diff_2],
    )
    rej_cas = Cassette(
        path=tmp_path / "rj.tape.json", interactions=[err_inter, empty_inter, same_a, bad_1]
    )
    pairs, dpo_stats = extract_dpo_pairs([chosen_cas], [rej_cas], deduplicate=True)
    assert len(pairs) == 1
    assert dpo_stats.errors_skipped == 2
    assert dpo_stats.filtered_skipped == 2
    assert dpo_stats.duplicates_skipped == 2

    # export_dataset_jsonl cleanup when os.replace fails
    def fail_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        export_dataset_jsonl([{"a": 1}], output=tmp_path / "fail.jsonl")
    assert not any(p.suffix == ".tmp" for p in tmp_path.iterdir())


# ---------------------------------------------------------------------------
# 4. synth.py
# ---------------------------------------------------------------------------


def test_synth_all_schema_features_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert synthesize_json_value(True) == {"ok": True}
    with pytest.raises(ValueError):
        synthesize_json_value(False)
    with pytest.raises(TypeError):
        synthesize_json_value(123)  # type: ignore[arg-type]

    # Deep recursion (>16) stops cleanly
    deep: dict[str, Any] = {"type": "string"}
    for _ in range(20):
        deep = {"type": "object", "properties": {"next": deep}, "required": ["next"]}
    synthesize_json_value(deep)

    # Cyclic $ref, unresolvable external $ref, missing $ref, const, allOf with $ref
    complex_schema: dict[str, Any] = {
        "$defs": {
            "node": {"$ref": "#/$defs/node"},
            "base": {
                "type": "object",
                "properties": {"a": {"type": "integer", "multipleOf": 5}},
                "required": ["a"],
            },
        },
        "type": "object",
        "properties": {
            "cycle": {"$ref": "#/$defs/node"},
            "ext": {"$ref": "https://example.com/schema.json"},
            "missing": {"$ref": "#/$defs/does_not_exist"},
            "fixed": {"const": "CONSTANT"},
            "merged": {
                "allOf": [
                    {"$ref": "#/$defs/base"},
                    "skip_non_mapping",
                    {"properties": {"b": {"type": "boolean"}}, "required": ["b"]},
                ]
            },
            "any_choice": {"anyOf": [False, {"type": "null"}, {"type": "string"}]},
            "nullable_str": {"type": ["null", "string"]},
            "only_null": {"type": "null"},
            "implicit_obj": {"properties": {"k": {"type": "string"}}},
            "implicit_arr": {"items": [{"type": "integer"}, {"type": "string"}], "minItems": 2},
            "empty_schema": {},
            "bounded_num": {
                "type": "number",
                "exclusiveMinimum": 10.0,
                "exclusiveMaximum": 5.0,
            },
            "uri_str": {"type": "string", "format": "uri", "minLength": 40, "maxLength": 45},
            "ip_str": {"type": "string", "format": "ipv4", "maxLength": 10},
            "plain_str": {"type": "string"},
        },
        "required": [
            "cycle",
            "fixed",
            "merged",
            "any_choice",
            "nullable_str",
            "only_null",
            "implicit_obj",
            "implicit_arr",
            "empty_schema",
            "bounded_num",
            "uri_str",
            "ip_str",
            "plain_str",
        ],
    }
    val = synthesize_json_value(complex_schema, seed=7)
    assert val["fixed"] == "CONSTANT"
    assert val["merged"]["a"] % 5 == 0
    assert isinstance(val["merged"]["b"], bool)
    assert val["only_null"] is None
    with pytest.raises(ValueError, match="boolean schema False"):
        synthesize_json_value({"oneOf": [False]})
    assert len(val["uri_str"]) == 40
    assert len(val["ip_str"]) <= 10

    # Errors in synthesize_cassette_from_schema
    with pytest.raises(ValueError, match="Top-level schema"):
        synthesize_cassette_from_schema(tmp_path / "x.tape.json", "true")
    with pytest.raises(ValueError, match="Unsupported provider"):
        synthesize_cassette_from_schema(
            tmp_path / "x.tape.json", {"type": "object"}, provider="cohere"
        )
    with pytest.raises(ValueError, match="Unsupported synthesis mode"):
        synthesize_cassette_from_schema(tmp_path / "x.tape.json", {"type": "object"}, mode="stream")
    with pytest.raises(ValueError, match="failed schema check"):
        synthesize_cassette_from_schema(
            tmp_path / "bad.tape.json", {"type": "string", "minLength": 10, "maxLength": 3}
        )

    # Response mode for gemini & anthropic
    obj_schema = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    gem_cas = synthesize_cassette_from_schema(
        tmp_path / "gem_resp.tape.json", obj_schema, provider="gemini", mode="response"
    )
    assert gem_cas.interactions[0].llm.provider == "gemini"
    ant_cas = synthesize_cassette_from_schema(
        tmp_path / "ant_resp.tape.json", obj_schema, provider="anthropic", mode="response"
    )
    assert ant_cas.interactions[0].llm.provider == "anthropic"

    # Tools mode with non-dict scalar schema + openai + gemini
    scalar_schema = {"title": "echo_str", "type": "string"}
    oai_tool_cas = synthesize_cassette_from_schema(
        tmp_path / "oai_tool.tape.json", scalar_schema, provider="openai", mode="tools"
    )
    assert oai_tool_cas.interactions[0].llm.tool_calls[0].name == "echo_str"

    gem_tool_cas = synthesize_cassette_from_schema(
        tmp_path / "gem_tool.tape.json", obj_schema, provider="gemini", mode="tools"
    )
    assert gem_tool_cas.interactions[0].llm.provider == "gemini"

    # CLI non-json output
    sch_file = tmp_path / "sch.json"
    sch_file.write_text(json.dumps(obj_schema), encoding="utf-8")
    assert run_synth_cli(sch_file, output=tmp_path / "cli_synth.tape.json", as_json=False) == 0
    assert "Synthesized 1 interaction(s)" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 5. websocket_tape.py
# ---------------------------------------------------------------------------


def test_websocket_tape_helpers_errors_and_replay_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(TypeError):
        WSFrame.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WSFrame.from_dict({"direction": "sideways"})
    with pytest.raises(ValueError):
        WSFrame.from_dict({"direction": "send", "opcode": "ping"})
    with pytest.raises(TypeError):
        WSFrame.from_dict({"direction": "send", "delay_ms": True})

    assert _decoded_b64_len("") == 0
    assert _decoded_b64_len("not valid base64!!!") == 0

    # Provider detection from frames
    assert (
        _detect_ws_provider(
            "wss://custom.example/ws", [WSFrame("recv", "text", {"serverContent": {}})]
        )
        == "gemini"
    )
    assert (
        _detect_ws_provider(
            "wss://custom.example/ws", [WSFrame("recv", "text", {"type": "session.created"})]
        )
        == "openai"
    )
    assert (
        _detect_ws_provider("wss://custom.example/ws", [WSFrame("recv", "text", "plain")])
        == "unknown"
    )

    assert _parse_ws_json_args("not-json") == {"raw": "not-json"}
    assert _parse_ws_json_args("") == {}

    # summarize_ws_realtime: binary recv, audio_buffer, transcript.done, usage details, Gemini
    b64 = base64.b64encode(b"\x01\x02\x03\x04").decode("ascii")
    summary = summarize_ws_realtime(
        "wss://api.openai.com/v1/realtime",
        [
            WSFrame("recv", "binary", b64),
            WSFrame("recv", "text", "non-dict text"),
            WSFrame("send", "text", {"type": "input_audio_buffer.append", "audio": b64}),
            WSFrame(
                "recv",
                "text",
                {"type": "response.audio_transcript.done", "transcript": "final words"},
            ),
            WSFrame(
                "recv",
                "text",
                {
                    "type": "response.done",
                    "response": {
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "input_token_details": {"cached_tokens": 4},
                            "output_token_details": {"reasoning_tokens": 2},
                        }
                    },
                },
            ),
            WSFrame(
                "recv",
                "text",
                {"serverContent": {"modelTurn": {"parts": ["skip_non_dict", {"text": "g"}]}}},
            ),
        ],
    )
    assert summary.audio_bytes_received == 4
    assert summary.audio_bytes_sent == 4
    assert summary.usage.cached_input_tokens == 4
    assert summary.usage.reasoning_tokens == 2

    assert _decode_raw_ws_payload("plain text") == ("text", "plain text", None)
    assert _decode_raw_ws_payload('{"serverContent": {}}')[2] == "serverContent"
    assert _encode_ws_outbound_frame(WSFrame("recv", "binary", b64)) == b"\x01\x02\x03\x04"
    assert _encode_ws_outbound_frame(WSFrame("recv", "text", "raw")) == "raw"
    assert _normalize_ws_compare_key("text", "hi", ignore_fields=()) == "txt:hi"

    # WSCassette persistence, compression, errors
    ws_path = tmp_path / "sess.ws.tape.json"
    cas = WSCassette(
        path=ws_path,
        url="wss://api.openai.com/v1/realtime",
        frames=[
            WSFrame("send", "text", {"type": "response.create"}),
            WSFrame(
                "recv", "text", {"type": "response.text.delta", "delta": "Hello"}, delay_ms=1.0
            ),
            WSFrame("recv", "binary", base64.b64encode(b'{"k":1}').decode("ascii")),
            WSFrame(
                "recv",
                "text",
                {
                    "type": "response.done",
                    "response": {"usage": {"input_tokens": 5, "output_tokens": 2}},
                },
            ),
        ],
    )
    gz_bytes = cas.to_bytes(compress=True)
    assert gz_bytes.startswith(b"\x1f\x8b")
    cas.save()
    loaded = WSCassette.load(ws_path)
    assert len(loaded.frames) == 4

    # Test save() cleanup on os.replace failure
    def boom_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("replace failed")

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", boom_replace)
        with pytest.raises(OSError, match="replace failed"):
            cas.save()

    # from_json & load errors
    with pytest.raises(CorruptCassetteError, match="Malformed"):
        WSCassette.from_json("{bad")
    with pytest.raises(CorruptCassetteError, match="must be a JSON object"):
        WSCassette.from_json("[]")
    with pytest.raises(CorruptCassetteError, match="ws_schema_version"):
        WSCassette.from_json('{"ws_schema_version": 0}')
    with pytest.raises(CorruptCassetteError, match="missing 'frames'"):
        WSCassette.from_json('{"ws_schema_version": 1}')
    with pytest.raises(CorruptCassetteError, match="Failed to read"):
        WSCassette.load(tmp_path)  # directory triggers IsADirectoryError -> OSError

    with monkeypatch.context() as mp:
        mp.setattr("rhinotape.websocket_tape.MAX_CASSETTE_BYTES", 5)
        with pytest.raises(CorruptCassetteError, match="exceeds size limit"):
            WSCassette.load(ws_path)

    # Assertions and mixin base NotImplementedError
    cas.assert_healthy_realtime()
    bad_ws = WSCassette(
        path=tmp_path / "bad_rt.ws.tape.json",
        url="wss://api.openai.com/v1/realtime",
        frames=[WSFrame("recv", "text", {"type": "error", "error": {"message": "server failed"}})],
    )
    with pytest.raises(TapeAssertionError):
        bad_ws.assert_healthy_realtime(strict_latency=True)

    base_mixin = _WSAssertionsMixin()
    with pytest.raises(NotImplementedError):
        _ = base_mixin.summary
    with pytest.raises(NotImplementedError):
        _ = base_mixin.frames

    async def _run_async() -> None:
        rws = ReplayWebSocket(cas, latency_scale=0.01, strict_outbound=False)
        assert len(rws.frames) == 4
        rws.assert_healthy_realtime()
        with pytest.raises(TapeAssertionError):
            rws.assert_transcript_contains("absent")
        with pytest.raises(ValueError):
            rws.assert_cost_under(True)  # type: ignore[arg-type]

        # Mismatch ignored when strict_outbound=False
        await rws.send("wrong frame")
        await rws.send_json({"type": "response.create"})
        # Queue now empty -> ignored when strict_outbound=False
        await rws.send("extra")

        strict_rws = ReplayWebSocket(WSCassette(path=ws_path, frames=[]), strict_outbound=True)
        with pytest.raises(UnmatchedRequestError, match="extra outbound"):
            await strict_rws.send("extra")

        msg1 = await rws.receive_json()
        assert msg1["delta"] == "Hello"
        msg2 = await rws.receive_json()
        assert msg2 == {"k": 1}

        await rws.close()
        with pytest.raises(TapeError, match="closed"):
            await rws.send("after close")

        # RecordingWebSocket _sanitize & receive_json & ws_tape branches
        class _DummyInner:
            def __init__(self) -> None:
                self._items: list[str | bytes] = [b'{"hello": "world"}', '{"ok": true}']

            async def send(self, data: str | bytes) -> None:
                pass

            async def recv(self) -> str | bytes:
                return self._items.pop(0)

            async def close(self) -> None:
                pass

        class _DummyAsyncCM:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            async def __aenter__(self) -> Any:
                return self._inner

            async def __aexit__(self, *args: Any) -> None:
                pass

        rec_ws = RecordingWebSocket(_DummyInner(), path=ws_path, redact_pii=True)
        san_dict = rec_ws._sanitize({"authorization": "secret", "text": "contact me@example.com"})
        assert san_dict["authorization"] == "[REDACTED]"
        assert "[REDACTED" in rec_ws._sanitize("mail me@example.com")
        assert isinstance(rec_ws._sanitize(["mail me@example.com"]), list)
        assert await rec_ws.receive_json() == {"hello": "world"}
        assert len(rec_ws.frames) == 1

        # ws_tape invalid mode
        with pytest.raises(ValueError, match="ws_tape supports"):
            async with ws_tape(ws_path, mode=TapeMode.NEW_EPISODES):
                pass

        # ws_tape with async context manager connect and exception inside body
        cm_path = tmp_path / "cm.ws.tape.json"
        with pytest.raises(RuntimeError, match="boom"):
            async with ws_tape(
                cm_path, mode="record", connect=lambda: _DummyAsyncCM(_DummyInner())
            ):
                raise RuntimeError("boom")
        assert not cm_path.exists()

        # ws_tape with plain sync connect factory
        sync_path = tmp_path / "sync.ws.tape.json"
        async with ws_tape(sync_path, mode="record", connect=lambda: _DummyInner()) as w:
            assert await w.receive_json() == {"hello": "world"}
        assert sync_path.exists()

    asyncio.run(_run_async())


# ---------------------------------------------------------------------------
# 6. tool_contracts.py
# ---------------------------------------------------------------------------


def test_tool_contracts_providers_openapi_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _extract_declared_tool_specs("not a mapping") == []
    specs = _extract_declared_tool_specs(
        {
            "tools": [
                "skip_non_mapping",
                {
                    "functionDeclarations": [
                        {"name": "gem_fn", "description": "g", "parameters": {"type": "object"}}
                    ]
                },
            ],
            "functions": [
                {"name": "legacy_fn", "description": "l", "parameters": {"type": "object"}}
            ],
            "toolConfig": {
                "tools": [
                    {
                        "toolSpec": {
                            "name": "bed_fn",
                            "description": "b",
                            "inputSchema": {"json": {"type": "object"}},
                        }
                    }
                ]
            },
        }
    )
    assert [s[0] for s in specs] == ["gem_fn", "legacy_fn", "bed_fn"]

    # OpenAPI resolution with $ref, non-mapping path_item, missing operationId
    assert _extract_openapi_operations({}) == {}
    openapi_doc = {
        "components": {
            "parameters": {
                "CityParam": {"name": "city", "required": True, "schema": {"type": "string"}}
            },
            "requestBodies": {
                "SearchBody": {
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"limit": {"$ref": "#/components/schemas/LimitProp"}},
                                "required": ["limit"],
                            }
                        }
                    }
                }
            },
            "schemas": {"LimitProp": {"type": "integer"}},
        },
        "paths": {
            "/bad": "skip",
            "/search": {
                "x-custom": {},
                "get": {"parameters": []},  # no operationId
                "post": {
                    "operationId": "search_items",
                    "parameters": [
                        {"$ref": "#/components/parameters/CityParam"},
                        {"$ref": "#/components/parameters/Missing"},
                        {"$ref": "external.json#/p"},
                    ],
                    "requestBody": {"$ref": "#/components/requestBodies/SearchBody"},
                },
            },
        },
    }
    ops = _extract_openapi_operations(openapi_doc)
    assert set(ops["search_items"]["required"]) == {"city", "limit"}

    # _load_openapi_spec variants
    assert _load_openapi_spec(openapi_doc) == openapi_doc
    with pytest.raises(TapeNotFoundError):
        _load_openapi_spec(tmp_path / "missing_openapi.json")
    bad_spec_path = tmp_path / "bad_openapi.json"
    bad_spec_path.write_text("true", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        _load_openapi_spec(bad_spec_path)
    with pytest.raises(ValueError, match="JSON object"):
        _load_openapi_spec('{"ok": true}' if False else str(bad_spec_path))
    assert _load_openapi_spec(json.dumps(openapi_doc)) == openapi_doc
    assert _load_openapi_spec("{}") == {}

    # validate_tool_contracts issues: duplicate, missing_description, malformed, drift, undeclared
    inter = _mk_interaction(
        req_body={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "search_items",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                },
                {"type": "function", "function": {"name": "search_items", "parameters": True}},
                {"type": "function", "function": {"name": "no_sch", "parameters": None}},
                {"type": "function", "function": {"name": "bad_sch", "parameters": "not_a_dict"}},
            ]
        },
        tool_calls=(ToolCall(name="undeclared_fn", arguments={}, call_id="c1"),),
    )
    cas = Cassette(path=tmp_path / "tc.tape.json", interactions=[inter])
    cas.save()

    rep = validate_tool_contracts(
        cas,
        openapi_spec=openapi_doc,
        require_descriptions=True,
        strict_schema=True,
    )
    kinds = {i.kind for i in rep.issues}
    assert {
        "duplicate_declaration",
        "missing_description",
        "malformed_tool_schema",
        "openapi_drift",
        "undeclared_tool_call",
    } <= kinds
    assert not rep.passed

    txt = render_contracts_text(rep)
    assert "duplicate_declaration" in txt
    md = render_contracts_markdown(rep)
    assert "#### Issues" in md

    out_md = tmp_path / "contracts.md"
    assert run_contracts_cli(tmp_path / "tc.tape.json", as_markdown=True, output=out_md) == 1
    assert out_md.exists()
    assert run_contracts_cli(tmp_path / "tc.tape.json", as_markdown=False) == 1
    assert "Tool Contract Validation [FAIL]" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 7. jsonschema_validator.py
# ---------------------------------------------------------------------------


def test_jsonschema_validator_loaders_refs_formats_and_constraints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        load_json_schema("   ")
    assert load_json_schema("true") is True
    assert load_json_schema("false") is False
    with pytest.raises(CorruptCassetteError, match="Invalid inline"):
        load_json_schema('{"a": NaN}')
    with pytest.raises(TypeError):
        load_json_schema(123)  # type: ignore[arg-type]

    # File errors: oversized, invalid utf8, non-object JSON
    sch_file = tmp_path / "s.json"
    sch_file.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="object or boolean"):
        load_json_schema(sch_file)

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe")
    with pytest.raises(TapeError, match="Failed to read"):
        load_json_schema(bad_utf8)

    with monkeypatch.context() as mp:
        mp.setattr("rhinotape.jsonschema_validator._MAX_SCHEMA_BYTES", 2)
        with pytest.raises(CorruptCassetteError, match="exceeds safety size limit"):
            load_json_schema(sch_file)

    assert extract_declared_response_schema("not_dict") is None
    assert extract_declared_response_schema({"model": "gpt-4o"}) is None

    # Format & regex & ref errors
    assert _check_format("192.0.2.1", "ipv4") is True
    assert _check_format("https://example.com/a", "uri") is True
    assert _check_format("anything", "custom-unknown") is True

    with pytest.raises(ValueError):
        _compile_schema_regex("a" * 5000)
    with pytest.raises(ValueError):
        _compile_schema_regex("[unclosed")

    root = {"title": "not_schema", "anyOf": [{"type": "string"}]}
    assert _resolve_local_ref("#", root) is root
    assert _resolve_local_ref("#/anyOf/0", root) == {"type": "string"}
    with pytest.raises(ValueError, match="local"):
        _resolve_local_ref("https://example.com/a", root)
    with pytest.raises(ValueError, match="Unresolvable"):
        _resolve_local_ref("#/missing/0", root)
    with pytest.raises(ValueError, match="not a schema"):
        _resolve_local_ref("#/title", root)

    # Validation edge cases
    assert validate_json_schema({"a": 1}, True) == []
    assert validate_json_schema({"a": 1}, False)[0].keyword == "false"
    assert (
        validate_json_schema(
            {"a": {"b": 1}},
            {"properties": {"a": {"properties": {"b": {"type": "integer"}}}}},
            max_depth=1,
        )[0].keyword
        == "$depth"
    )

    with pytest.raises(ValueError, match="Unsupported JSON Schema type"):
        validate_json_schema(1, {"type": "tuple"})
    with pytest.raises(ValueError, match="must be a list"):
        validate_json_schema(1, {"enum": "not_list"})
    with pytest.raises(TypeError):
        validate_json_schema(1, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_json_schema(1, {}, max_depth=0)

    # const, enum, anyOf, string/number/array/object constraints
    assert validate_json_schema(True, {"const": False})[0].keyword == "const"
    assert validate_json_schema([1.0, {"a": 2}], {"const": [1, {"a": 2}]}) == []
    assert validate_json_schema("z", {"enum": ["a", "b"]})[0].keyword == "enum"
    assert (
        validate_json_schema(5, {"anyOf": [{"type": "string"}, {"type": "boolean"}]})[0].keyword
        == "anyOf"
    )
    assert (
        validate_json_schema("abcdef", {"type": "string", "maxLength": 3, "pattern": "^z"})[
            0
        ].keyword
        == "maxLength"
    )
    assert validate_json_schema(1, {"type": "number", "minimum": 5})[0].keyword == "minimum"
    assert (
        validate_json_schema(10, {"type": "number", "exclusiveMaximum": 10})[0].keyword
        == "exclusiveMaximum"
    )
    assert (
        validate_json_schema(1e300, {"type": "number", "multipleOf": 1e-300})[0].keyword
        == "multipleOf"
    )
    assert validate_json_schema([], {"type": "array", "minItems": 1})[0].keyword == "minItems"
    assert (
        validate_json_schema([1, 2, 3], {"type": "array", "maxItems": 2})[0].keyword == "maxItems"
    )

    unique_arr = [None, True, 1, 2.0, 2.5, [1, 2], {"k": "v"}, {"k": "v"}]
    assert (
        validate_json_schema(unique_arr, {"type": "array", "uniqueItems": True})[0].keyword
        == "uniqueItems"
    )

    assert (
        validate_json_schema({}, {"type": "object", "minProperties": 1})[0].keyword
        == "minProperties"
    )
    assert (
        validate_json_schema({"a": 1, "b": 2}, {"type": "object", "maxProperties": 1})[0].keyword
        == "maxProperties"
    )
    assert (
        validate_json_schema(
            {"extra": "bad"}, {"type": "object", "additionalProperties": {"type": "integer"}}
        )[0].keyword
        == "type"
    )


# ---------------------------------------------------------------------------
# 8. embeddings.py
# ---------------------------------------------------------------------------


def test_embeddings_providers_compaction_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    issue = EmbeddingAuditIssue("EMB001", 0, 0, "bad")
    assert issue.to_dict()["rule_id"] == "EMB001"

    assert cosine_similarity([], []) == 0.0
    assert cosine_similarity([1.0, float("nan")], [1.0, 2.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    assert _decode_embedding_vector("   ") is None
    assert _decode_embedding_vector("not_b64!") is None
    assert _decode_embedding_vector(base64.b64encode(b"\x01\x02").decode("ascii")) is None
    assert _decode_embedding_vector([True, 1.0]) is None
    assert _decode_embedding_vector(123) is None

    assert _extract_input_texts(_mk_interaction(req_body="raw")) == []
    assert _extract_input_texts(
        _mk_interaction(req_body={"input": None, "texts": [{"a": 1}, 42]})
    ) == [
        '{"a": 1}',
        "42",
    ]
    assert _extract_input_texts(_mk_interaction(req_body={"content": {"part": "x"}})) == [
        '{"part": "x"}'
    ]
    assert _extract_input_texts(_mk_interaction(req_body={"other": 1})) == []

    # _extract_turn_vectors: non-dict, Cohere list/dict, Gemini, invalid vec
    assert _extract_turn_vectors(0, _mk_interaction(resp_body="text")) == []
    cohere_list_cas = _mk_interaction(
        req_body={"texts": ["a", "b"]},
        resp_body={"embeddings": [{"values": [1.0, 0.0]}, "bad_vec"]},
    )
    vecs_cl = _extract_turn_vectors(0, cohere_list_cas)
    assert vecs_cl[0].values == (1.0, 0.0)
    assert vecs_cl[1].values == ()

    cohere_dict_inter = _mk_interaction(
        req_body={"texts": ["a", "b"]},
        resp_body={"embeddings": {"float": [[0.6, 0.8], [0.8, 0.6]]}},
    )
    assert len(_extract_turn_vectors(0, cohere_dict_inter)) == 2

    gem_inter = _mk_interaction(
        req_body={"content": "hello"},
        resp_body={"embedding": {"values": [1.0, 0.0]}},
    )
    assert _extract_turn_vectors(0, gem_inter)[0].values == (1.0, 0.0)

    # audit_embeddings errors & collapse branches
    with pytest.raises(TapeNotFoundError):
        audit_embeddings(tmp_path / "missing.tape.json")
    empty_dir = tmp_path / "emb_empty"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        audit_embeddings(empty_dir)

    with pytest.raises(ValueError, match="norm_tolerance"):
        audit_embeddings(Cassette(path=tmp_path / "e.tape.json"), norm_tolerance=-1.0)
    with pytest.raises(ValueError, match="collapse_threshold"):
        audit_embeddings(Cassette(path=tmp_path / "e.tape.json"), collapse_threshold=2.0)

    # Collapse test covering empty input text, duplicate input text, and flagged skip
    b64_v = base64.b64encode(struct.pack("<2f", 1.0, 0.0)).decode("ascii")
    collapse_inter = _mk_interaction(
        req_body={"input": ["", "alpha", "alpha", "beta", "gamma"]},
        resp_body={
            "data": [
                {"index": 0, "embedding": b64_v},
                {"index": 1, "embedding": [1.0, 0.0]},
                {"index": 2, "embedding": [1.0, 0.0]},
                {"index": 3, "embedding": [1.0, 0.0]},
                {"index": 4, "embedding": [1.0, 0.0]},
            ]
        },
    )
    emb_dir = tmp_path / "emb_dir"
    emb_dir.mkdir()
    emb_file = emb_dir / "emb.tape.json"
    Cassette(path=emb_file, interactions=[collapse_inter]).save()

    rep = audit_embeddings(emb_dir, check_unit_norm=True)
    assert not rep.passed
    assert "EMB004" in render_embeddings_text(rep)

    # Compaction on Cohere list, Cohere dict, Gemini, and invalid decimals
    assert _compact_raw_vec([], decimals=2, to_base64_f32=False) is None
    mix_emb_cas = Cassette(
        path=tmp_path / "compact.tape.json",
        interactions=[cohere_list_cas, cohere_dict_inter, gem_inter],
    )
    with pytest.raises(ValueError, match="decimals"):
        compact_cassette_embeddings(mix_emb_cas, decimals=-1)
    comp_cas, cnt = compact_cassette_embeddings(mix_emb_cas, decimals=2)
    assert cnt == 4
    assert comp_cas.interactions[2].response.body["embedding"]["values"] == [1.0, 0.0]

    # CLI output options
    out_txt = tmp_path / "emb_report.txt"
    assert run_embeddings_cli(emb_file, as_markdown=True, output=out_txt, warn_only=True) == 0
    assert "Embedding Geometry Audit" in out_txt.read_text(encoding="utf-8")
    assert run_embeddings_cli(emb_file, as_markdown=False, warn_only=True) == 0
    assert "Embedding Geometry Audit" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 9. context_window.py
# ---------------------------------------------------------------------------


def test_context_window_extractors_renderers_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="default_limit"):
        resolve_context_window("gpt-4o", default_limit=0)
    with pytest.raises(ValueError, match="Custom context limit"):
        resolve_context_window("gpt-4o", custom_limits={"my-model": 0})
    assert resolve_context_window("completely-unknown-model-xyz", default_limit=64_000) == 64_000

    assert _text_char_len(None) == 0
    assert _text_char_len({"content": "abc"}) == 3
    assert _text_char_len({"parts": [{"text": "ab"}]}) == 2
    assert _text_char_len({"raw": 1}) > 0
    assert _text_char_len(1234) == 4

    assert _extract_segment_chars("plain") == (0, 0, 0, 5)
    assert (
        _extract_segment_chars(
            {
                "instructions": "inst",
                "systemInstruction": "sys_i",
                "messages": [
                    "skip",
                    {"role": "assistant", "content": None, "tool_calls": [{"name": "t"}]},
                    {"role": "assistant", "content": "after"},
                ],
                "chat_history": ["h1"],
            }
        )[0]
        > 0
    )
    assert (
        _extract_segment_chars(
            {
                "contents": [
                    "skip",
                    {"role": "system", "parts": [{"text": "s"}]},
                    {"role": "user", "parts": [{"text": "u"}]},
                ]
            }
        )[0]
        == 1
    )
    assert _extract_segment_chars(
        {"input": ["skip", {"role": "developer", "content": "d"}, {"role": "user", "content": "u"}]}
    ) == (1, 0, 0, 1)
    assert _extract_segment_chars({"prompt": "p"}) == (0, 0, 0, 1)
    assert _extract_segment_chars({"message": "m"}) == (0, 0, 0, 1)

    # _extract_finish_reason branches
    assert (
        _extract_finish_reason(_mk_interaction(resp_body={"stop_reason": "max_tokens"}))
        == "max_tokens"
    )
    assert (
        _extract_finish_reason(_mk_interaction(resp_body={"stopReason": "MAX_TOKENS"}))
        == "MAX_TOKENS"
    )
    assert (
        _extract_finish_reason(
            _mk_interaction(resp_body={"incomplete_details": {"reason": "max_output_tokens"}})
        )
        == "max_output_tokens"
    )
    assert (
        _extract_finish_reason(_mk_interaction(resp_body={"response": {"status": "incomplete"}}))
        == "incomplete"
    )
    assert (
        _extract_finish_reason(_mk_interaction(resp_body={"finish_reason": "length"})) == "length"
    )
    assert _extract_finish_reason(_mk_interaction(resp_body=None, stream_chunks=None)) is None
    assert (
        _extract_finish_reason(
            _mk_interaction(
                resp_body=None,
                stream_chunks=(
                    "data: {bad json\n\n",
                    'data: {"choices":[{"finish_reason":"length"}]}\n\n',
                ),
            )
        )
        == "length"
    )

    assert _allocate_segment_tokens(0, (1, 1, 1, 1)) == (0, 0, 0, 0)
    assert _allocate_segment_tokens(10, (0, 0, 0, 0)) == (0, 0, 0, 10)

    # inspect_context_window target errors & directory & sequence & estimation
    with pytest.raises(ValueError, match="warn_utilization"):
        inspect_context_window([], warn_utilization=1.5)
    with pytest.raises(TapeNotFoundError):
        inspect_context_window(tmp_path / "missing.tape.json")
    ctx_empty = tmp_path / "ctx_empty"
    ctx_empty.mkdir()
    with pytest.raises(TapeNotFoundError):
        inspect_context_window(ctx_empty)

    inter_est = _mk_interaction(
        req_body={"messages": [{"role": "user", "content": "hello world"}]},
        resp_body={"choices": [{"finish_reason": "length"}]},
        text="short reply",
        input_tokens=0,
        output_tokens=0,
    )
    inter_no_out = _mk_interaction(
        req_body={"messages": [{"role": "user", "content": "hi"}]},
        resp_body={},
        text="",
        input_tokens=10,
        output_tokens=0,
    )
    ctx_dir = tmp_path / "ctx_dir"
    ctx_dir.mkdir()
    ctx_file = ctx_dir / "c.tape.json"
    Cassette(path=ctx_file, interactions=[inter_est, inter_no_out]).save()

    rep_seq = inspect_context_window(
        [inter_est, inter_no_out], default_limit=100, warn_utilization=0.05
    )
    assert rep_seq.turns[0].tokens_estimated is True
    assert rep_seq.turns[1].output_tokens == 0
    assert rep_seq.has_truncation

    rep_dir = inspect_context_window(ctx_dir, warn_utilization=0.00001)
    text_out = render_context_text(rep_dir)
    assert "[TRUNCATED:length]" in text_out
    assert "Warnings:" in text_out

    assert run_context_cli(ctx_file, as_json=False, as_markdown=False) == 0
    assert "Context Window Inspection:" in capsys.readouterr().out
    assert run_context_cli(ctx_file, max_utilization=0.000001) == 1


# ---------------------------------------------------------------------------
# 10. trajectory.py
# ---------------------------------------------------------------------------


def test_trajectory_extractors_anomalies_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _extract_declared_tools("not_dict") == ()
    declared = _extract_declared_tools(
        {
            "tools": [
                "skip",
                {"name": "flat_tool"},
                {"functionDeclarations": [{"name": "gem_tool"}]},
            ],
            "functions": [{"name": "legacy_tool"}],
            "toolConfig": {"tools": [{"toolSpec": {"name": "bed_tool"}}]},
        }
    )
    assert declared == ("flat_tool", "gem_tool", "legacy_tool", "bed_tool")

    assert _extract_answered_tool_call_ids("not_dict") == (False, set())
    has_res, ans_ids = _extract_answered_tool_call_ids(
        {
            "messages": [
                "skip",
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "id_ant"}]},
                {"role": "user", "content": [{"toolResult": {"toolUseId": "id_bed"}}]},
            ],
            "input": [{"type": "function_call_output", "call_id": "id_resp"}],
        }
    )
    assert has_res is True
    assert ans_ids == {"id_ant", "id_bed", "id_resp"}

    with pytest.raises(ValueError, match="max_repeat_streak"):
        analyze_trajectory(Cassette(path=tmp_path / "t.tape.json"), max_repeat_streak=1)
    with pytest.raises(ValueError, match="bloat_ratio_threshold"):
        analyze_trajectory(Cassette(path=tmp_path / "t.tape.json"), bloat_ratio_threshold=1.0)

    # Error turn + empty final response anomalies
    err_turn = _mk_interaction(
        status_code=502, req_body={"messages": [{"role": "user", "content": "hi"}]}
    )
    empty_final = _mk_interaction(
        status_code=200, req_body={"messages": [{"role": "user", "content": "ok"}]}, text="   "
    )
    bad_cas = Cassette(path=tmp_path / "traj_bad.tape.json", interactions=[err_turn, empty_final])
    bad_cas.save()

    rep_bad = analyze_trajectory(bad_cas)
    assert {a.kind for a in rep_bad.anomalies} == {"error_turn", "empty_final_response"}
    assert "Anomalies:" in render_trajectory_text(rep_bad)
    assert "#### Anomalies" in render_trajectory_markdown(rep_bad)

    out_md = tmp_path / "traj.md"
    assert run_trajectory_cli(tmp_path / "traj_bad.tape.json", as_markdown=True, output=out_md) == 1
    assert out_md.exists()
    assert run_trajectory_cli(tmp_path / "traj_bad.tape.json", as_markdown=False) == 1
    assert "Trajectory Report [FAIL]" in capsys.readouterr().out

    clean_path = tmp_path / "traj_ok.tape.json"
    CassetteBuilder(clean_path).add_openai_chat("hello", reply="done", model="gpt-4o").save()
    assert run_trajectory_cli(clean_path) == 0
    assert "Trajectory Report [PASS]" in capsys.readouterr().out


def test_final_edge_branches(tmp_path: Path) -> None:
    # context_window: assistant message after last_user_idx
    seg = _extract_segment_chars(
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "trailing"},
            ]
        }
    )
    assert seg[2] == len("trailing")

    # dataset: custom suffix stem, non-str/non-dict json args, string PII redaction
    assert _strip_cassette_stem("dir/sample.custom") == "dir/sample"
    assert dataset_parse_json_args(123) == {}
    assert "[REDACTED" in _redact_dataset_value("me@example.com", resolve_pii_patterns(True))

    # embeddings: Cohere raw float list compaction
    cohere_raw_cas = Cassette(
        path=tmp_path / "coh_raw.tape.json",
        interactions=[_mk_interaction(resp_body={"embeddings": [[0.123456, 0.987654]]})],
    )
    comp_coh, cnt = compact_cassette_embeddings(cohere_raw_cas, decimals=2)
    assert cnt == 1
    assert comp_coh.interactions[0].response.body["embeddings"][0] == [0.12, 0.99]

    # eval_bridges: non-str/non-list _content_to_text, list-item dict starting with empty list
    assert _content_to_text(123) == ""
    assert "- k: []" in "\n".join(_emit_yaml_lines([{"k": []}], 0))

    # jsonschema_validator: non-str pattern error
    with pytest.raises(ValueError):
        _compile_schema_regex(123)  # type: ignore[arg-type]

    # synth: anyOf catches ValueError from first branch and falls back to second
    assert isinstance(
        synthesize_json_value({"anyOf": [{"oneOf": [False]}, {"type": "string"}]}), str
    )

    # tool_contracts: non-mapping parameter entry inside OpenAPI parameters
    ops = _extract_openapi_operations(
        {"paths": {"/x": {"get": {"operationId": "opx", "parameters": ["skip_non_map"]}}}}
    )
    assert "opx" in ops

    # trajectory: non-mapping block inside content list
    has_r, ids = _extract_answered_tool_call_ids(
        {
            "messages": [
                {
                    "role": "user",
                    "content": ["skip_blk", {"type": "tool_result", "tool_use_id": "x"}],
                }
            ]
        }
    )
    assert has_r and ids == {"x"}

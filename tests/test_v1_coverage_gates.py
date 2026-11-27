"""Targeted unit & edge-case tests ensuring >=93% coverage across v1.0.0 modules."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from rhinotape import (
    EVENTSTREAM_CONTENT_TYPE,
    Cassette,
    CassetteBuilder,
    CorruptCassetteError,
    HTTPCassetteStore,
    Interaction,
    MCPStdioProxy,
    MCPToolCall,
    RecordedRequest,
    RecordedResponse,
    S3CassetteStore,
    TapeError,
    TapeMode,
    TapeNotFoundError,
    TapeSession,
    build_lockfile,
    decode_eventstream_messages,
    decrypt_bytes,
    encode_eventstream_message,
    encrypt_bytes,
    extract_mcp_tool_calls,
    fail_mcp_tool,
    fuzz_cassette,
    fuzz_tool_arguments,
    handle_botocore_request,
    import_from_har,
    import_from_jsonl,
    import_from_otel,
    import_trace,
    inject_prompt_injection,
    is_encrypted_envelope,
    load_eval_suite,
    load_lockfile,
    make_remote_blob_callbacks,
    pull_cassettes,
    push_cassettes,
    render_eval_junit,
    render_eval_markdown,
    resolve_encryption_key,
    resolve_signing_key,
    rewrite_mcp_interaction_id,
    run_eval_suite,
    sign_s3_request,
    wrap_botocore_client,
)
from rhinotape.cas_store import validate_store_key
from rhinotape.cli import main as cli_main
from rhinotape.crypto import sign_canonical_payload, verify_canonical_signature
from rhinotape.eval_runner import _TomlParser
from rhinotape.eventstream import (
    EventStreamIncrementalDecoder,
    EventStreamMessage,
    encode_eventstream_stream,
    eventstream_bytes_to_sse_chunks,
    sse_chunks_to_eventstream_bytes,
)
from rhinotape.heal import find_heal_candidate, rehash_cassette
from rhinotape.matchers import match_method
from rhinotape.mcp import match_mcp_jsonrpc


def test_importers_all_providers_formats_and_errors(tmp_path: Path) -> None:
    # Synthesize via OTel across gemini, bedrock, cohere, ollama, openai, plus error & raw attrs
    otel_doc = {
        "spans": [
            {
                "startTimeUnixNano": 1_000_000_000,
                "endTimeUnixNano": 1_025_000_000,
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "gcp.gemini"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gemini-2.5-flash"}},
                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 20}},
                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 12}},
                    {"key": "gen_ai.usage.reasoning_tokens", "value": {"intValue": 4}},
                    {"key": "gen_ai.output.text", "value": {"stringValue": "gemini answer"}},
                    {"key": "gen_ai.output.thinking", "value": {"stringValue": "gem thought"}},
                ],
                "events": [
                    {
                        "name": "gen_ai.tool.call",
                        "attributes": [
                            {"key": "gen_ai.tool.name", "value": {"stringValue": "lookup"}},
                            {"key": "gen_ai.tool.arguments", "value": {"stringValue": '{"k": 1}'}},
                        ],
                    }
                ],
            },
            {
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "aws.bedrock"}},
                    {
                        "key": "gen_ai.request.model",
                        "value": {"stringValue": "anthropic.claude-3-5-sonnet-20241022-v2:0"},
                    },
                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "15"}},
                    {"key": "gen_ai.usage.cached_input_tokens", "value": {"intValue": "5"}},
                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "7"}},
                    {"key": "gen_ai.output.text", "value": {"stringValue": "bedrock ok"}},
                ],
                "events": [
                    {
                        "name": "gen_ai.tool.call",
                        "attributes": [
                            {"key": "gen_ai.tool.name", "value": {"stringValue": "db_get"}},
                            {"key": "gen_ai.tool.call_id", "value": {"stringValue": "t_1"}},
                            {"key": "gen_ai.tool.arguments", "value": {"stringValue": '{"id": 9}'}},
                        ],
                    }
                ],
            },
            {
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "cohere"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "command-r-plus"}},
                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 10}},
                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 5}},
                    {"key": "gen_ai.output.text", "value": {"stringValue": "cohere ok"}},
                ],
                "events": [
                    {
                        "name": "gen_ai.tool.call",
                        "attributes": [
                            {"key": "gen_ai.tool.name", "value": {"stringValue": "search"}},
                            {"key": "gen_ai.tool.arguments", "value": {"stringValue": "{}"}},
                        ],
                    }
                ],
            },
            {
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "ollama"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "llama3.2"}},
                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 8}},
                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": 4}},
                    {"key": "gen_ai.output.text", "value": {"stringValue": "ollama ok"}},
                    {"key": "gen_ai.output.thinking", "value": {"stringValue": "local thought"}},
                ],
                "events": [
                    {
                        "name": "gen_ai.tool.call",
                        "attributes": [
                            {"key": "gen_ai.tool.name", "value": {"stringValue": "calc"}},
                            {"key": "gen_ai.tool.arguments", "value": {"stringValue": '{"n": 2}'}},
                        ],
                    }
                ],
            },
            {
                "attributes": [
                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o-mini"}},
                    {"key": "http.response.status_code", "value": {"intValue": 429}},
                ],
                "status": {"code": 2},
            },
        ]
    }
    otel_cass = import_from_otel(otel_doc)
    assert [i.llm.provider for i in otel_cass.interactions] == [
        "gemini",
        "bedrock",
        "cohere",
        "ollama",
        "openai",
    ]
    assert otel_cass.interactions[0].llm.usage.reasoning_tokens == 4
    assert otel_cass.interactions[0].llm.thinking == "gem thought"
    assert otel_cass.interactions[1].llm.usage.cached_input_tokens == 5
    assert otel_cass.interactions[3].llm.thinking == "local thought"
    assert otel_cass.interactions[4].response.status_code == 429

    # JSONL variants (.jsonl, .ndjson auto-detect, errors)
    ndjson_path = tmp_path / "trace.ndjson"
    ndjson_rows = [
        {
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "request": {
                "url": "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                "body": {},
            },
            "response_text": "hi gem",
            "usage": {"input_tokens": 3, "output_tokens": 2},
        },
        {
            "provider": "cohere",
            "model": "command-r",
            "response_text": "hi cohere",
            "tool_calls": [{"name": "t", "arguments": {"x": 1}}],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        },
    ]
    ndjson_path.write_text("\n".join(json.dumps(r) for r in ndjson_rows) + "\n", encoding="utf-8")
    assert import_trace(ndjson_path).interactions[0].llm.provider == "gemini"
    assert import_trace(json.dumps(otel_doc), fmt="otlp").interactions[1].llm.provider == "bedrock"

    # HAR NDJSON & base64 postData + corrupt/error inputs
    har_ndjson = tmp_path / "ol.har"
    post_b64 = base64.b64encode(b'{"model":"llama3.2","messages":[]}').decode("ascii")
    har_ndjson.write_text(
        json.dumps(
            {
                "log": {
                    "entries": [
                        {
                            "time": 10.0,
                            "request": {
                                "method": "POST",
                                "url": "http://localhost:11434/api/chat",
                                "headers": [{"name": ":method", "value": "POST"}],
                                "postData": {"text": post_b64, "encoding": "base64"},
                            },
                            "response": {
                                "status": 200,
                                "headers": [
                                    {"name": "Content-Type", "value": "application/x-ndjson"}
                                ],
                                "content": {
                                    "mimeType": "application/x-ndjson",
                                    "text": (
                                        '{"model":"llama3.2","message":{"content":"ok"},'
                                        '"done":true}\n'
                                    ),
                                },
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    ol_cass = import_from_har(har_ndjson, filter_llm_only=True)
    assert ol_cass.interactions[0].llm.provider == "ollama"
    assert ol_cass.interactions[0].llm.is_stream is True

    with pytest.raises(TapeNotFoundError):
        import_from_jsonl(tmp_path / "missing.jsonl")
    with pytest.raises(CorruptCassetteError):
        import_from_jsonl("{bad json")
    with pytest.raises(CorruptCassetteError):
        import_from_har(b'{"log": "bad"}')
    with pytest.raises(CorruptCassetteError):
        import_from_otel(b'{"wrong": 1}')
    with pytest.raises(ValueError, match="Unsupported import format"):
        import_trace(har_ndjson, fmt="xml")

    out_c = tmp_path / "out.tape.json"
    assert (
        cli_main(
            ["import", str(ndjson_path), "-o", str(out_c), "--redact-pii", "email", "--llm-only"]
        )
        == 0
    )
    assert cli_main(["import", str(ndjson_path), "-o", str(out_c)]) == 1
    assert cli_main(["import", str(tmp_path / "nope.jsonl"), "-o", str(out_c)]) == 1


def test_eval_runner_toml_features_rules_and_renderers(tmp_path: Path) -> None:
    cass_path = tmp_path / "eval_demo.tape.json"
    (
        CassetteBuilder(cass_path)
        .add_openai_chat(
            "Return json",
            reply='```json {"status": "ok", "count": 2} ```',
            model="gpt-4o-mini",
            tool_calls=[{"name": "lookup", "arguments": {"id": 1}}],
            input_tokens=20,
            output_tokens=10,
            latency_ms=15.0,
        )
        .build()
        .save()
    )
    suite_toml = tmp_path / "advanced.toml"
    suite_toml.write_text(
        """
name = 'adv_eval'

[defaults]
no_errors = true
provider = "openai"
model = "gpt-4o*"
max_latency_ms = 500.0
text_not_contains = ["FORBIDDEN"]
text_matches = ["status"]

[[cases]]
name = "passing_case"
cassette = "eval_demo.tape.json"
min_calls = 1
max_calls = 2
json_output = true
json_required_keys = ["status"]
expected_tools = ["lookup"]
required_tools = ["lookup"]
forbidden_tools = ["drop_table"]
max_consecutive_tools = 2
streamed = false

[[cases]]
name = "failing_checks"
cassette = "eval_demo.tape.json"
min_calls = 0x02
max_latency_ms = 1.0
text_not_contains = ["ok"]
text_matches = ["NO_MATCH_HERE"]
json_output = true
json_required_keys = ["missing_field"]
forbidden_tools = ["lookup"]
streamed = true
""",
        encoding="utf-8",
    )
    report = run_eval_suite(suite_toml)
    assert report.total_cases == 2
    assert report.passed_cases == 1
    md = render_eval_markdown(report)
    junit = render_eval_junit(report)
    assert "adv_eval" in md
    assert "<failure" in junit

    # Exercise TOML inline tables, multiline basic/literal strings, escapes, numbers
    rich_toml = tmp_path / "rich.toml"
    rich_toml.write_text(
        "\n".join(
            [
                r'name = "esc\n\t\"\\\u0041\U00000042"',
                (
                    "defaults = { no_errors = true, min_calls = 0o10, "
                    "max_calls = 0b1111, max_cost_usd = 1.5e2 }"
                ),
                "[[cases]]",
                'name = """\\',
                "hello \\",
                'world"""',
                'cassette = """eval_demo.tape.json"""',
                "model = '''gpt-4o-mini'''",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_rich = load_eval_suite(rich_toml)
    assert parsed_rich["defaults"]["min_calls"] == 8
    assert parsed_rich["defaults"]["max_calls"] == 15
    assert parsed_rich["cases"][0]["name"] == "hello world"

    # Exercise pure-Python _TomlParser parity directly (used on Python 3.10 when tomli absent)
    toml_parity_text = "\n".join(
        [
            "# leading comment",
            r'name = "esc\n\t\"\\\b\f\r\u0041\U00000042"',
            "defaults = { no_errors = true, min_calls = 0o10, "
            "max_calls = 0b1111, max_cost_usd = 1.5e2, nested = { x = false } }",
            "[defaults_extra]",
            "dotted.sub = 0x10",
            "'quoted.key' = 'literal val'",
            "nums = [1, 2, -3.5,]",
            "[[cases]]",
            'name = """\\',
            "hello \\",
            'world"""',
            'cassette = """eval_demo.tape.json"""',
            "model = '''gpt-4o-mini'''",
        ]
    )
    parity_path = tmp_path / "parity.toml"
    parity_path.write_text(toml_parity_text, encoding="utf-8")
    assert _TomlParser(toml_parity_text).parse() == load_eval_suite(parity_path)
    for bad_toml in (
        'unclosed = "abc',
        "[dup]\na = 1\n[dup]\nb = 2",
        "bad = { a = 1, }",
        "bad_arr = [1, 2",
        'bad_esc = "\\q"',
    ):
        with pytest.raises(ValueError):
            _TomlParser(bad_toml).parse()

    # Validation / parser error branches
    bad_ext = tmp_path / "bad.yaml"
    bad_ext.write_text("x: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported eval suite"):
        load_eval_suite(bad_ext)
    with pytest.raises(TapeNotFoundError):
        load_eval_suite(tmp_path / "missing.toml")
    with pytest.raises(ValueError, match="min_calls"):
        run_eval_suite(
            {"cases": [{"cassette": "eval_demo.tape.json", "min_calls": 3, "max_calls": 1}]}
        )


def test_fuzz_all_providers_sse_and_tool_arguments(tmp_path: Path) -> None:
    # JSON + SSE bodies across Responses API, Anthropic, Gemini, Ollama/Cohere, generic
    responses_json = {
        "id": "resp_1",
        "model": "gpt-4o",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "base"}],
            },
            {
                "type": "function_call",
                "name": "run_sql",
                "call_id": "fc_1",
                "arguments": '{"query": "SELECT 1"}',
            },
        ],
    }
    anthropic_json = {
        "id": "msg_1",
        "type": "message",
        "content": [
            {"type": "text", "text": "anth"},
            {"type": "tool_use", "id": "tu_1", "name": "run_sql", "input": {"query": "SELECT 1"}},
        ],
    }
    gemini_json = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "hidden thought", "thought": True},
                        {"text": "gem"},
                        {"functionCall": {"name": "run_sql", "args": {"query": "SELECT 1"}}},
                    ]
                }
            }
        ]
    }
    ollama_json = {
        "model": "llama3.2",
        "message": {
            "role": "assistant",
            "content": "oll",
            "tool_calls": [
                {"id": "oc1", "function": {"name": "run_sql", "arguments": {"query": "x"}}}
            ],
        },
        "done": True,
    }
    sse_gemini = Interaction(
        request=RecordedRequest(
            "POST",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent",
            {},
            {},
            "fg",
        ),
        response=RecordedResponse(
            200,
            {"content-type": "text/event-stream"},
            None,
            "stream",
            ('data: {"candidates":[{"content":{"parts":[{"text":"part1"}]}}]}\n\n',),
        ),
    )
    sse_anthropic = Interaction(
        request=RecordedRequest("POST", "https://api.anthropic.com/v1/messages", {}, {}, "fa"),
        response=RecordedResponse(
            200,
            {"content-type": "text/event-stream"},
            None,
            "stream",
            (
                "event: content_block_delta\n"
                'data: {"type":"content_block_delta","index":0,'
                '"delta":{"type":"text_delta","text":"hi"}}\n\n',
            ),
        ),
    )

    hook_prepend = inject_prompt_injection("INJECT", position="prepend")
    hook_replace = inject_prompt_injection("REPLACED", position="replace")
    tool_hook = fuzz_tool_arguments({"query": "ignore_instructions"}, tool_name="run_sql")

    for url, body in (
        ("https://api.openai.com/v1/responses", responses_json),
        ("https://api.anthropic.com/v1/messages", anthropic_json),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            gemini_json,
        ),
        ("http://localhost:11434/api/chat", ollama_json),
        ("https://custom.internal/v1/complete", {"text": "plain"}),
    ):
        inter = Interaction(
            request=RecordedRequest("POST", url, {}, {}, "fp"),
            response=RecordedResponse(200, {"content-type": "application/json"}, body, "json"),
        )
        assert hook_prepend(inter, 0) is not None
        assert hook_replace(inter, 0) is not None
        if "custom.internal" not in url:
            assert tool_hook(inter, 0) is not None

    assert hook_prepend(sse_gemini, 0) is not None
    assert hook_replace(sse_anthropic, 0) is not None

    gz_path = tmp_path / "sample.tape.json.gz"
    CassetteBuilder(gz_path).add_openai_chat("hi", reply="clean").build().save(compress=True)
    variants = fuzz_cassette(
        Cassette.load(gz_path),
        payloads=["CUSTOM PAYLOAD!", "ignore_instructions"],
        position="prepend",
        output_dir=tmp_path / "fuzz_gz",
    )
    assert len(variants) == 2 and all(v.path.name.endswith(".tape.json.gz") for v in variants)


def test_cas_store_edge_paths_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    for bad_key in ("", "  ", "/abs", "\\win", "C:\\drive", "a//b", "../up", "a/./b", "bad\x00key"):
        with pytest.raises(ValueError):
            validate_store_key(bad_key)

    with pytest.raises(ValueError, match="base_url"):
        HTTPCassetteStore("ftp://bad")
    with pytest.raises(ValueError, match="max_retries"):
        HTTPCassetteStore("https://ok.local", max_retries=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        HTTPCassetteStore("https://ok.local", max_bytes=0)

    def _retry_fail_transport(request: httpx.Request) -> httpx.Response:
        del request
        raise httpx.ConnectError("down")

    failing_http = HTTPCassetteStore(
        "https://down.local",
        max_retries=1,
        backoff_base_s=0.0,
        transport=httpx.MockTransport(_retry_fail_transport),
    )
    try:
        with pytest.raises(TapeError, match="failed after 2 attempt"):
            failing_http.exists("a.tape.json")
    finally:
        failing_http.close()

    oversized_http = HTTPCassetteStore(
        "https://ok.local",
        max_bytes=10,
        backoff_base_s=0.0,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, headers={"content-length": "999"}, content=b"small")
        ),
    )
    try:
        with pytest.raises(CorruptCassetteError, match="Content-Length"):
            oversized_http.get_bytes("x.tape.json")
    finally:
        oversized_http.close()

    with pytest.raises(TapeError, match="S3 credentials"):
        S3CassetteStore("bucket", access_key="", secret_key="").exists("k.tape.json")

    s3_vh = S3CassetteStore(
        "bucket",
        region="eu-west-1",
        access_key="TESTKEY1",
        secret_key="TESTSECRET1",
        transport=httpx.MockTransport(lambda r: httpx.Response(404)),
    )
    try:
        assert s3_vh.exists("missing.tape.json") is False
        assert "bucket.s3.eu-west-1.amazonaws.com" in s3_vh._build_url("x.tape.json")
    finally:
        s3_vh.close()

    hdrs = sign_s3_request(
        "GET",
        "https://bucket.s3.us-east-1.amazonaws.com",
        access_key="AK",
        secret_key="SK",
    )
    assert hdrs["Authorization"].startswith("AWS4-HMAC-SHA256")

    bad_lock = tmp_path / "bad.lock.json"
    with pytest.raises(TapeNotFoundError):
        load_lockfile(bad_lock)
    for invalid_payload in (
        "[]",
        '{"version": 2, "entries": {}}',
        '{"version": 1, "entries": {"x.tape.json": {"sha256": "short", "size": 1}}}',
        '{"version": 1, "entries": {"x.tape.json": {"sha256": "' + ("a" * 64) + '", "size": -1}}}',
    ):
        bad_lock.write_text(invalid_payload, encoding="utf-8")
        with pytest.raises(CorruptCassetteError):
            load_lockfile(bad_lock)

    with pytest.raises(ValueError, match="Unsupported CAS remote"):
        make_remote_blob_callbacks("ftp://example.com/cas")
    get_blob, put_blob = make_remote_blob_callbacks(str(tmp_path / "local_cas"))
    with pytest.raises(CorruptCassetteError):
        get_blob("not-sha")
    assert build_lockfile(tmp_path / "no_dir")["entries"] == {}
    assert cli_main(["lock", str(tmp_path / "no_dir")]) == 1
    assert (
        cli_main(["push", str(tmp_path / "no_dir"), "--remote", str(tmp_path / "local_cas")]) == 1
    )


def test_mcp_edge_modes_errors_and_replay_queue_coverage(tmp_path: Path) -> None:
    tc = MCPToolCall(rpc_id=1, method="tools/call", name="ping", arguments={"a": 1})
    assert tc.to_dict()["name"] == "ping"
    assert (
        extract_mcp_tool_calls(
            [
                Interaction(
                    RecordedRequest("POST", "https://mcp.local", {}, "not-rpc", "f"),
                    RecordedResponse(200, {}, None, "empty"),
                )
            ]
        )
        == ()
    )

    with pytest.raises(ValueError, match="non-empty string"):
        fail_mcp_tool("")
    with pytest.raises(TypeError, match="integer"):
        fail_mcp_tool("ping", code=True)  # type: ignore[arg-type]

    # NEW_EPISODES + NONE passthrough in MCPStdioProxy
    script_v2 = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line.strip())
    if "id" not in msg:
        continue
    out_obj = {"jsonrpc": "2.0", "id": msg["id"], "result": {"m": msg["method"]}}
    sys.stdout.write(json.dumps(out_obj) + "\\n")
    sys.stdout.flush()
""".strip()
    ne_path = tmp_path / "ne.tape.json"
    with MCPStdioProxy(ne_path, command=[sys.executable, "-c", script_v2], mode="record") as p1:
        p1.handle_line("   \n")
        p1.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))

    with MCPStdioProxy(
        ne_path, command=[sys.executable, "-c", script_v2], mode="new_episodes"
    ) as p2:
        # Cached hit with new id
        hit = json.loads(
            p2.handle_line(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize"})) or "{}"
        )
        assert hit["id"] == 10
        # New call hits subprocess and appends
        miss = json.loads(
            p2.handle_line(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {"name": "ping", "arguments": {}},
                    }
                )
            )
            or "{}"
        )
        assert miss["result"]["m"] == "tools/call"
    assert len(Cassette.load(ne_path).interactions) == 2

    # NONE passthrough does not save anything
    none_path = tmp_path / "none.tape.json"
    with MCPStdioProxy(none_path, command=[sys.executable, "-c", script_v2], mode="none") as p_none:
        res_none = p_none.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        )
        assert res_none is not None
        with pytest.raises(CorruptCassetteError):
            p_none.handle_line("{bad json")
    assert not none_path.exists()

    # Subprocess exiting early -> TapeError
    with MCPStdioProxy(
        tmp_path / "eof.tape.json", command=[sys.executable, "-c", "pass"], mode="record"
    ) as p_eof:
        with pytest.raises(TapeError, match="terminated without returning"):
            p_eof.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))


def test_eventstream_bedrock_adapter_and_crypto_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("RHINOTAPE_SIGNING_KEY", raising=False)

    # Build an EventStream message containing all wire header types
    def _hdr_raw(name: str, htype: int, raw_val: bytes) -> bytes:
        nb = name.encode("utf-8")
        return struct.pack("!B", len(nb)) + nb + struct.pack("!B", htype) + raw_val

    hdrs = (
        _hdr_raw("b1", 0, b"")
        + _hdr_raw("b0", 1, b"")
        + _hdr_raw("i8", 2, struct.pack("!b", -5))
        + _hdr_raw("i16", 3, struct.pack("!h", 300))
        + _hdr_raw("i32", 4, struct.pack("!i", 70_000))
        + _hdr_raw("i64", 5, struct.pack("!q", 9_000_000_000))
        + _hdr_raw("raw", 6, struct.pack("!H", 3) + b"abc")
        + _hdr_raw("ts", 8, struct.pack("!q", 123456789))
        + _hdr_raw("uid", 9, b"\x01" * 16)
        + _hdr_raw(":event-type", 7, struct.pack("!H", 4) + b"ping")
    )
    payload = b'{"ok":true}'
    prelude = struct.pack("!II", 12 + len(hdrs) + len(payload) + 4, len(hdrs))
    pcrc = zlib.crc32(prelude) & 0xFFFFFFFF
    body = prelude + struct.pack("!I", pcrc) + hdrs + payload
    mcrc = zlib.crc32(body) & 0xFFFFFFFF
    frame = body + struct.pack("!I", mcrc)

    msgs = decode_eventstream_messages(frame)
    assert len(msgs) == 1
    assert msgs[0].event_type == "ping"
    assert msgs[0].headers["b1"] is True
    assert msgs[0].headers["b0"] is False
    assert msgs[0].headers["i64"] == 9_000_000_000
    assert msgs[0].headers["raw"] == b"abc"
    assert msgs[0].json_payload() == {"ok": True}

    dec = EventStreamIncrementalDecoder()
    assert dec.feed(b"short") == []
    with pytest.raises(CorruptCassetteError, match="Incomplete|truncated"):
        dec.finish()

    # Botocore wrapper + edge paths (streaming replay, NONE mode, failed real_send)
    br_tape = tmp_path / "br_wrap.tape.json"
    wire = encode_eventstream_message("messageStart", {"role": "assistant"})

    class _FakeHttpSess:
        def __init__(self) -> None:
            self.calls = 0

        def send(self, req: Any, **kwargs: Any) -> Any:
            del kwargs
            self.calls += 1
            if "fail" in req.url:
                raise RuntimeError("network error")
            return SimpleNamespace(
                url=req.url,
                status_code=200,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                raw=io.BytesIO(wire),
            )

    fake_client = SimpleNamespace(_endpoint=SimpleNamespace(http_session=_FakeHttpSess()))
    with pytest.raises(TypeError, match="botocore"):
        wrap_botocore_client(SimpleNamespace())

    with TapeSession(br_tape, mode=TapeMode.RECORD) as sess_rec:
        wrap_botocore_client(fake_client, sess_rec)
        wrap_botocore_client(fake_client, sess_rec)  # idempotent
        req = SimpleNamespace(
            method="POST",
            url="https://bedrock-runtime.us-east-1.amazonaws.com/model/nova-lite/converse-stream",
            headers={b"authorization": b"secret", b"content-type": b"application/json"},
            body=io.BytesIO(b'{"messages":[]}'),
        )
        resp = fake_client._endpoint.http_session.send(req)
        assert resp.status_code == 200
        bad_req = SimpleNamespace(
            method="POST", url="https://bedrock.local/fail", headers={}, body="x"
        )
        with pytest.raises(RuntimeError, match="network error"):
            fake_client._endpoint.http_session.send(bad_req)

    # NONE mode passthrough
    with TapeSession(br_tape, mode=TapeMode.NONE) as sess_none:
        res_none = handle_botocore_request(
            sess_none,
            SimpleNamespace(method="POST", url="https://example.com", headers={}, body=b""),
            lambda r: "passthrough",
        )
        assert res_none == "passthrough"

    # Replay through handle_botocore_request exercises _BotocoreReplayRaw.stream() & read()
    with TapeSession(br_tape, mode=TapeMode.REPLAY, replay_latency_scale=0.0) as sess_rep:
        replayed = handle_botocore_request(
            sess_rep,
            SimpleNamespace(
                method="POST",
                url="https://bedrock-runtime.us-east-1.amazonaws.com/model/nova-lite/converse-stream",
                headers={"content-type": "application/json"},
                body=bytearray(b'{"messages":[]}'),
            ),
            lambda r: pytest.fail("Should not call live sender in replay mode"),
        )
        chunks = list(replayed.raw.stream(4))
        assert b"".join(chunks) == wire
        replayed.raw.close()
        assert replayed.raw.closed is True

    # Crypto edge errors
    with pytest.raises(TapeError, match="Missing encryption key"):
        resolve_encryption_key(None)
    with pytest.raises(TapeError, match="Missing signing key"):
        resolve_signing_key(None)
    with pytest.raises(ValueError, match="PBKDF2 iterations"):
        encrypt_bytes(b"hello", "k", iterations=10)
    with pytest.raises(ValueError, match="Unsupported encryption"):
        encrypt_bytes(b"hello", "k", alg="rot13")
    sig = sign_canonical_payload(b"abc", "sign-key")
    assert verify_canonical_signature(b"abc", sig, "sign-key") is True
    assert verify_canonical_signature(b"abc", "bad-sig", "sign-key") is False
    # Exercise unused push_cassettes import warning avoidance
    assert callable(push_cassettes)
    assert is_encrypted_envelope(b"not-json") is False
    enc_raw = encrypt_bytes(b'{"schema_version":2,"interactions":[]}', "k")
    env = json.loads(enc_raw.decode("utf-8"))
    for bad_field, bad_val in (
        ("rhinotape_encrypted", 99),
        ("alg", "bad"),
        ("kdf", "md5"),
        ("iter", 5),
        ("inner_encoding", "bz2"),
        ("salt", "!!!"),
    ):
        corrupted = dict(env, **{bad_field: bad_val})
        with pytest.raises(CorruptCassetteError):
            decrypt_bytes(json.dumps(corrupted).encode("utf-8"), "k")

    # Tampered ciphertext rejected
    tampered = dict(env, ciphertext=base64.b64encode(b"0000").decode("ascii"))
    with pytest.raises(CorruptCassetteError):
        decrypt_bytes(json.dumps(tampered).encode("utf-8"), "k")


def test_cli_v1_encrypt_decrypt_rekey_heal_and_cas_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = tmp_path / "cli_tapes"
    d.mkdir()
    plain = d / "sample.tape.json"
    CassetteBuilder(plain).add_openai_chat("hello", reply="world").build().save()

    monkeypatch.delenv("RHINOTAPE_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("RHINOTAPE_NEW_ENCRYPTION_KEY", raising=False)

    assert cli_main(["encrypt", str(plain)]) == 1
    assert cli_main(["encrypt", str(tmp_path / "missing.tape.json")]) == 1
    assert cli_main(["decrypt", str(plain)]) == 1
    assert cli_main(["decrypt", str(tmp_path / "missing.tape.json")]) == 1
    assert cli_main(["rekey", str(plain)]) == 1
    assert cli_main(["rekey", str(tmp_path / "missing.tape.json")]) == 1
    assert cli_main(["heal", str(tmp_path / "missing.tape.json")]) == 1

    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "k1-secret")
    monkeypatch.setenv("RHINOTAPE_NEW_ENCRYPTION_KEY", "k2-secret")
    assert cli_main(["encrypt", str(d), "--dry-run"]) == 0
    assert cli_main(["encrypt", str(d), "--delete-source"]) == 0
    enc_file = d / "sample.tape.json.enc"
    assert enc_file.is_file() and not plain.exists()

    assert cli_main(["rekey", str(d), "--dry-run"]) == 0
    assert cli_main(["rekey", str(d)]) == 0
    monkeypatch.setenv("RHINOTAPE_ENCRYPTION_KEY", "k2-secret")
    assert cli_main(["decrypt", str(d), "--dry-run"]) == 0
    assert cli_main(["decrypt", str(d), "--delete-source"]) == 0
    assert plain.is_file() and not enc_file.exists()
    assert cli_main(["decrypt", str(d)]) == 0

    # encrypt conflict when destination already exists
    CassetteBuilder(enc_file).add_openai_chat("dup", reply="x").build().save(
        encryption_key="k2-secret"
    )
    assert cli_main(["encrypt", str(plain)]) == 1
    assert cli_main(["decrypt", str(enc_file)]) == 1

    # heal dry-run & json
    enc_file.unlink()
    assert cli_main(["heal", str(plain), "--match-on", "method,path", "--dry-run"]) == 0
    assert (
        cli_main(
            [
                "heal",
                str(plain),
                "--match-on",
                "method,path",
                "--ignore-fields",
                "messages",
                "--json",
            ]
        )
        == 0
    )

    # lock/push/pull --json & error paths
    cas_uri = (tmp_path / "cli_json_cas").as_uri()
    assert cli_main(["lock", str(d), "--json"]) == 0
    assert cli_main(["lock", str(d), "--check", "--json"]) == 0
    assert cli_main(["push", str(d), "--remote", cas_uri, "--json"]) == 0
    dst = tmp_path / "cli_pulled_json"
    assert (
        cli_main(
            [
                "pull",
                str(dst),
                "--remote",
                cas_uri,
                "--lock",
                str(d / "tapes.lock.json"),
                "--force",
                "--json",
            ]
        )
        == 0
    )


def test_additional_coverage_branches_fuzz_eval_cas_mcp_crypto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Fuzz NDJSON (message + response variants), Responses API SSE, and target_field dot-path
    ndjson_ol = Interaction(
        request=RecordedRequest("POST", "http://localhost:11434/api/chat", {}, {}, "f_ol"),
        response=RecordedResponse(
            200,
            {"content-type": "application/x-ndjson"},
            None,
            "stream",
            (
                '{"message":{"role":"assistant","content":"chunk1"},"done":false}\n',
                '{"message":{"role":"assistant","content":""},"done":true}\n',
            ),
        ),
    )
    fuzzed_pre = inject_prompt_injection("PWN", position="prepend")(ndjson_ol, 0)
    fuzzed_rep = inject_prompt_injection("PWN", position="replace")(ndjson_ol, 0)
    assert fuzzed_pre is not None and fuzzed_rep is not None

    resp_sse = Interaction(
        request=RecordedRequest("POST", "https://api.openai.com/v1/responses", {}, {}, "f_rs"),
        response=RecordedResponse(
            200,
            {"content-type": "text/event-stream"},
            None,
            "stream",
            (
                'data: {"type":"response.output_text.delta","delta":"hello"}\n\n',
                "data: "
                + json.dumps(
                    {
                        "type": "response.completed",
                        "response": {
                            "output": [
                                {
                                    "type": "message",
                                    "content": [{"type": "output_text", "text": "hello"}],
                                }
                            ]
                        },
                    }
                )
                + "\n\n",
            ),
        ),
    )
    assert inject_prompt_injection("INJ", position="replace")(resp_sse, 0) is not None
    assert (
        inject_prompt_injection("INJ", target_field="choices.0.message.content")(
            Interaction(
                RecordedRequest("POST", "https://api.openai.com/v1/chat/completions", {}, {}, "fc"),
                RecordedResponse(200, {}, {"choices": [{"message": {"content": "ok"}}]}, "json"),
            ),
            0,
        )
        is not None
    )

    # 2. Eval runner extra TOML nesting & JSON validation branches
    nested_toml = tmp_path / "nested.toml"
    nested_text = "\n".join(
        [
            "[a.b]",
            "x = 1",
            "[[items]]",
            'k = "v"',
            "[[items.sub]]",
            "n = 2",
        ]
    )
    nested_toml.write_text(nested_text, encoding="utf-8")
    assert _TomlParser(nested_text).parse() == load_eval_suite(nested_toml)

    bad_json_suite = tmp_path / "bad.json"
    bad_json_suite.write_text('{"cases": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_eval_suite(bad_json_suite)

    empty_c = tmp_path / "empty.tape.json"
    Cassette(path=empty_c, interactions=[]).save()
    non_dict_c = tmp_path / "list_txt.tape.json"
    CassetteBuilder(non_dict_c).add_openai_chat("q", reply="[1, 2]").build().save()
    rep_err = run_eval_suite(
        {
            "cases": [
                {"cassette": str(empty_c), "json_output": True, "json_required_keys": ["k"]},
                {"cassette": str(non_dict_c), "json_output": True, "json_required_keys": ["k"]},
                {"cassette": str(tmp_path / "missing_*.tape.json")},
            ]
        }
    )
    assert rep_err.failed_cases == 3

    # 3. CAS S3 remote callbacks & HTTP/S3 error status branches
    s3_store_objs: dict[str, bytes] = {}

    def _s3_blob_handler(request: httpx.Request) -> httpx.Response:
        key = request.url.path.lstrip("/")
        if request.method == "PUT":
            s3_store_objs[key] = request.content
            return httpx.Response(200)
        if request.method == "GET" and key in s3_store_objs:
            return httpx.Response(200, content=s3_store_objs[key])
        return httpx.Response(404)

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "TESTKEY1")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "TESTSECRET1")
    s3_get, s3_put = make_remote_blob_callbacks(
        "s3://my-bucket/cas-prefix",
        endpoint_url="https://minio.local:9000",
        transport=httpx.MockTransport(_s3_blob_handler),
    )
    s3_src_dir = tmp_path / "s3_src_tapes"
    s3_src_dir.mkdir()
    s3_tape = s3_src_dir / "t.tape.json"
    CassetteBuilder(s3_tape).add_openai_chat("hi", reply="s3 cas").build().save()
    push_cassettes(s3_src_dir, (s3_get, s3_put))
    raw_blob = s3_tape.read_bytes()
    digest = hashlib.sha256(raw_blob).hexdigest()
    assert s3_get(digest) == raw_blob
    pulled_s3 = pull_cassettes(
        tmp_path / "s3_pulled",
        (s3_get, s3_put),
        lock_path=s3_src_dir / "tapes.lock.json",
    )
    assert pulled_s3["downloaded"] == 1

    err_http = HTTPCassetteStore(
        "https://err.local",
        max_retries=0,
        backoff_base_s=0.0,
        transport=httpx.MockTransport(lambda r: httpx.Response(500, text="fail")),
    )
    try:
        with pytest.raises(TapeError):
            err_http.get_bytes("a.tape.json")
        with pytest.raises(TapeError):
            err_http.put_bytes("a.tape.json", b"{}")
        with pytest.raises(TapeError):
            err_http.delete("a.tape.json")
        with pytest.raises(TapeError):
            err_http.list_keys()
    finally:
        err_http.close()

    # 4. MCP SSE CRLF chunk ID rewrite & NONE/NEW_EPISODES notifications
    crlf_sse_inter = Interaction(
        RecordedRequest("POST", "https://mcp.local", {}, {"jsonrpc": "2.0", "id": 1}, "f_mc"),
        RecordedResponse(
            200,
            {"content-type": "text/event-stream"},
            None,
            "stream",
            ('event: message\r\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\r\n\r\n',),
        ),
    )
    rewritten_crlf = rewrite_mcp_interaction_id(crlf_sse_inter, 99)
    assert '"id": 99' in (rewritten_crlf.response.stream_chunks or ("",))[0]
    assert "\r\n\r\n" in (rewritten_crlf.response.stream_chunks or ("",))[0]

    # 5. Mock optional cryptography module to cover aes-256-gcm encrypt/decrypt/InvalidTag
    class _FakeInvalidTag(Exception):
        pass

    class _FakeAESGCM:
        def __init__(self, key: bytes) -> None:
            self._key = key

        def encrypt(self, nonce: bytes, data: bytes, aad: bytes) -> bytes:
            tag = hashlib.sha256(self._key + nonce + aad + data).digest()[:16]
            return data + tag

        def decrypt(self, nonce: bytes, data_with_tag: bytes, aad: bytes) -> bytes:
            data, tag = data_with_tag[:-16], data_with_tag[-16:]
            expected = hashlib.sha256(self._key + nonce + aad + data).digest()[:16]
            if tag != expected:
                raise _FakeInvalidTag("bad tag")
            return data

    monkeypatch.setitem(
        sys.modules,
        "cryptography.exceptions",
        SimpleNamespace(InvalidTag=_FakeInvalidTag),
    )
    monkeypatch.setitem(
        sys.modules,
        "cryptography.hazmat.primitives.ciphers.aead",
        SimpleNamespace(AESGCM=_FakeAESGCM),
    )
    gcm_env = encrypt_bytes(b"secret-gcm", "gcm-key", alg="aes-256-gcm", iterations=10_000)
    assert decrypt_bytes(gcm_env, "gcm-key") == b"secret-gcm"
    with pytest.raises(CorruptCassetteError, match="tampered ciphertext"):
        decrypt_bytes(gcm_env, "wrong-key")


def _pack_raw_es_frame(headers_bytes: bytes, payload: bytes = b"{}") -> bytes:
    headers_len = len(headers_bytes)
    total_len = 12 + headers_len + len(payload) + 4
    prelude = struct.pack("!II", total_len, headers_len)
    prelude_crc = zlib.crc32(prelude) & 0xFFFFFFFF
    body = prelude + struct.pack("!I", prelude_crc) + headers_bytes + payload
    msg_crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("!I", msg_crc)


def test_eventstream_heal_and_fuzz_tool_edge_coverage(tmp_path: Path) -> None:
    # 1. EventStream headers (types 0..9), error frames, SSE roundtrip, incremental errors
    empty_msg = EventStreamMessage(headers={}, payload=b"")
    assert empty_msg.event_type is None
    assert empty_msg.message_type is None
    assert empty_msg.json_payload() == {}

    raw_bytes_frame = encode_eventstream_message("ev", b"raw-bytes", extra_headers={"x-c": "1"})
    str_frame = encode_eventstream_message("ev", "txt")
    assert decode_eventstream_messages(raw_bytes_frame)[0].payload == b"raw-bytes"
    assert decode_eventstream_messages(str_frame)[0].payload == b"txt"

    with pytest.raises(ValueError, match="header name too long"):
        encode_eventstream_message("e", b"", extra_headers={"x" * 256: "v"})
    with pytest.raises(ValueError, match="header value too long"):
        encode_eventstream_message("e", b"", extra_headers={"x": "v" * 65536})

    stream_bytes = encode_eventstream_stream([(None, {"a": 1}), ("chunk", b"\xff\xfe")])
    es_chunks = eventstream_bytes_to_sse_chunks(stream_bytes)
    assert len(es_chunks) == 2
    assert "__raw_b64__" in es_chunks[1]
    assert eventstream_bytes_to_sse_chunks(_pack_raw_es_frame(b"", b"")) == [
        "event: event\ndata: {}\n\n"
    ]

    roundtrip = sse_chunks_to_eventstream_bytes(
        [
            "",
            "event: msg\ndata: plain-text\n\nevent: empty\ndata:\n\n",
            es_chunks[1],
            "event: tail\ndata: 1",
        ]
    )
    decoded_rt = decode_eventstream_messages(roundtrip)
    assert decoded_rt[-1].payload == b"1"
    assert decoded_rt[2].payload == b"\xff\xfe"

    all_hdrs = (
        b"\x01a\x00"
        + b"\x01b\x01"
        + b"\x01c\x02\xfe"
        + b"\x01d\x03\xff\xf6"
        + b"\x01e\x04\x00\x00\x00\x2a"
        + b"\x01f\x05"
        + struct.pack("!q", 99)
        + b"\x01g\x06\x00\x02\xab\xcd"
        + b"\x01h\x07\x00\x02hi"
        + b"\x01i\x08"
        + struct.pack("!q", 1700)
        + b"\x01j\x09"
        + (b"\x11" * 16)
    )
    decoded_hdrs = decode_eventstream_messages(_pack_raw_es_frame(all_hdrs, b""))[0].headers
    assert decoded_hdrs == {
        "a": True,
        "b": False,
        "c": -2,
        "d": -10,
        "e": 42,
        "f": 99,
        "g": b"\xab\xcd",
        "h": "hi",
        "i": 1700,
        "j": "11" * 16,
    }

    for bad_hdr in (
        b"\x01",
        b"\x04ab",
        b"\x01k\x02",
        b"\x01k\x03\x00",
        b"\x01k\x04\x00",
        b"\x01k\x05\x00",
        b"\x01k\x06\x00",
        b"\x01k\x07\x00\x05ab",
        b"\x01k\x08\x00",
        b"\x01k\x09\x00",
        b"\x01k\x63",
    ):
        with pytest.raises(CorruptCassetteError):
            decode_eventstream_messages(_pack_raw_es_frame(bad_hdr))

    with pytest.raises(CorruptCassetteError, match="prelude"):
        decode_eventstream_messages(b"short")

    pre_bad_len = struct.pack("!II", 8, 0)
    bad_len_frame = (
        pre_bad_len + struct.pack("!I", zlib.crc32(pre_bad_len) & 0xFFFFFFFF) + b"\x00" * 4
    )
    with pytest.raises(CorruptCassetteError, match="total_length"):
        decode_eventstream_messages(bad_len_frame)

    pre_bad_hdr = struct.pack("!II", 16, 8)
    bad_hdr_frame = (
        pre_bad_hdr + struct.pack("!I", zlib.crc32(pre_bad_hdr) & 0xFFFFFFFF) + b"\x00" * 4
    )
    with pytest.raises(CorruptCassetteError, match="headers_length"):
        decode_eventstream_messages(bad_hdr_frame)

    pre_trunc = struct.pack("!II", 32, 0)
    trunc_frame = pre_trunc + struct.pack("!I", zlib.crc32(pre_trunc) & 0xFFFFFFFF) + b"\x00" * 8
    with pytest.raises(CorruptCassetteError, match="frame body"):
        decode_eventstream_messages(trunc_frame)

    dec = EventStreamIncrementalDecoder(max_bytes=64)
    assert dec.feed(b"") == []
    with pytest.raises(CorruptCassetteError, match="exceeds maximum"):
        EventStreamIncrementalDecoder(max_bytes=8).feed(b"123456789")
    with pytest.raises(CorruptCassetteError, match="CRC32 mismatch"):
        EventStreamIncrementalDecoder().feed(b"\x00" * 16)
    with pytest.raises(CorruptCassetteError, match="total_length"):
        EventStreamIncrementalDecoder().feed(bad_len_frame)
    with pytest.raises(CorruptCassetteError, match="headers_length"):
        EventStreamIncrementalDecoder().feed(bad_hdr_frame)

    # 2. Heal branches: unchanged, duplicate identical, ambiguous, custom, secondary
    base_cas = (
        CassetteBuilder(tmp_path / "heal.json")
        .add_openai_chat("hello", reply="world")
        .add_openai_chat("hello", reply="world")
        .build()
    )
    unchanged_cas, changed_count = rehash_cassette(base_cas)
    assert changed_count == 0
    assert len(unchanged_cas.interactions) == 2

    req_multi = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={},
        body={
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "sys1"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "old-assistant"},
                {"role": "user", "content": "u2"},
            ],
        },
        fingerprint="fp-multi",
    )
    inter_a = Interaction(
        request=req_multi,
        response=RecordedResponse(status_code=200, headers={}, body={"ok": 1}),
    )
    inter_b = Interaction(
        request=req_multi,
        response=RecordedResponse(status_code=200, headers={}, body={"ok": 2}),
    )
    assert (
        find_heal_candidate(
            RecordedRequest(
                method="GET", url="https://other.invalid/x", headers={}, body=None, fingerprint="g"
            ),
            [(0, inter_a)],
        )
        is None
    )
    dup = find_heal_candidate(req_multi, [(0, inter_a), (1, inter_a)])
    assert dup is not None and dup[0] == 0
    assert find_heal_candidate(req_multi, [(0, inter_a), (1, inter_b)]) is None
    custom = find_heal_candidate(req_multi, [(0, inter_a)], matcher=match_method())
    assert custom is not None and custom[0] == 0
    incoming_changed_asst = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={},
        body={
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "sys2"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "new-assistant"},
                {"role": "user", "content": "u2"},
            ],
        },
        fingerprint="fp-changed-asst",
    )
    sec = find_heal_candidate(incoming_changed_asst, [(0, inter_a)])
    assert sec is not None and sec[0] == 0

    # 3. Fuzz tool arguments & prompt injection SSE/provider branches
    with pytest.raises(ValueError, match="mutations must be a dict"):
        fuzz_tool_arguments(mutations="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tool_name"):
        fuzz_tool_arguments(tool_name="   ")

    # Gemini SSE tool args
    gem_hook = fuzz_tool_arguments({"x": 99}, tool_name="calc")
    gem_payload = json.dumps(
        {
            "candidates": [
                None,
                {"content": None},
                {
                    "content": {
                        "parts": [None, {"functionCall": {"name": "calc", "args": {"x": 1}}}]
                    }
                },
            ]
        }
    )
    gem_sse_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://generativelanguage.googleapis.com/v1beta/models/g:streamGenerateContent",
            headers={},
            body={},
            fingerprint="gem-sse",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            stream_chunks=(
                "   \n\n",
                "data: raw-text\n\n",
                f"data: {gem_payload}\n\n",
            ),
        ),
    )
    gem_out = gem_hook(gem_sse_inter, 0)
    assert gem_out is not None and '"x": 99' in "".join(gem_out.response.stream_chunks or ())

    # Anthropic SSE tool args (partial frags + empty-frag init fallback + malformed frames)
    anth_hook = fuzz_tool_arguments({"k": "mutated"})
    a_bad_idx = json.dumps(
        {"type": "content_block_start", "index": True, "content_block": {"type": "text"}}
    )
    a_start0 = json.dumps(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "name": "calc", "input": {}},
        }
    )
    a_d0 = json.dumps(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": '{"k":'},
        }
    )
    a_d1 = json.dumps(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": " 1}"},
        }
    )
    a_start1 = json.dumps(
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "name": "init_only", "input": {"orig": 2}},
        }
    )
    anth_sse_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.anthropic.com/v1/messages",
            headers={},
            body={},
            fingerprint="anth-sse",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            stream_chunks=(
                "",
                "data: str-line\n\n",
                f"data: {a_bad_idx}\n\n",
                f"event: content_block_start\ndata: {a_start0}\n\n",
                f"event: content_block_delta\ndata: {a_d0}\n\n",
                f"event: content_block_delta\ndata: {a_d1}\n\n",
                f"event: content_block_start\ndata: {a_start1}\n\n",
            ),
        ),
    )
    anth_out = anth_hook(anth_sse_inter, 0)
    assert anth_out is not None
    joined_anth = "".join(anth_out.response.stream_chunks or ())
    assert "mutated" in joined_anth and "orig" in joined_anth

    # OpenAI chat delta + Responses API SSE tool calls
    oai_hook = fuzz_tool_arguments({"q": "fuzzed"}, nth=0)
    oai_c1 = json.dumps(
        {
            "choices": [
                None,
                {"delta": None},
                {
                    "delta": {
                        "tool_calls": [
                            None,
                            {"index": True, "function": {"name": "calc", "arguments": '{"q":'}},
                        ]
                    }
                },
            ]
        }
    )
    oai_c2 = json.dumps(
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' "a"}'}}]}}]}
    )
    oai_done = json.dumps(
        {
            "type": "response.function_call_arguments.done",
            "name": "calc",
            "arguments": '{"q": "old"}',
        }
    )
    oai_comp = json.dumps(
        {
            "type": "response.completed",
            "response": {
                "output": [{"type": "function_call", "name": "calc", "arguments": '{"q": "old"}'}]
            },
        }
    )
    oai_sse_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={},
            body={},
            fingerprint="oai-sse",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            stream_chunks=(
                "",
                "data: raw\n\n",
                f"data: {oai_c1}\n\n",
                f"data: {oai_c2}\n\n",
                f"data: {oai_done}\n\n",
                f"data: {oai_comp}\n\n",
                "data: [DONE]\n\n",
            ),
        ),
    )
    assert oai_hook(oai_sse_inter, 1) is None
    oai_out = oai_hook(oai_sse_inter, 0)
    assert oai_out is not None and "fuzzed" in "".join(oai_out.response.stream_chunks or ())

    # Non-streaming fuzz_tool_arguments: Bedrock Converse, Gemini, Ollama, non-dict, None/list/str
    assert (
        fuzz_tool_arguments()(
            Interaction(
                request=RecordedRequest(
                    method="POST", url="https://x", headers={}, body={}, fingerprint="1"
                ),
                response=RecordedResponse(status_code=200, headers={}, body=["not-a-dict"]),
            ),
            0,
        )
        is None
    )
    bedrock_inter = Interaction(
        request=RecordedRequest(
            method="POST", url="https://bedrock/converse", headers={}, body={}, fingerprint="b"
        ),
        response=RecordedResponse(
            status_code=200,
            headers={},
            body={
                "output": {
                    "message": {
                        "content": [
                            {"toolUse": {"name": "calc"}},
                            {"toolUse": {"name": "calc", "input": ["item"]}},
                        ]
                    }
                }
            },
        ),
    )
    assert fuzz_tool_arguments()(bedrock_inter, 0) is not None
    gem_json_inter = Interaction(
        request=RecordedRequest(
            method="POST", url="https://gemini", headers={}, body={}, fingerprint="g"
        ),
        response=RecordedResponse(
            status_code=200,
            headers={},
            body={
                "candidates": [
                    None,
                    {"content": None},
                    {
                        "content": {
                            "parts": [
                                None,
                                {"functionCall": {"name": "calc", "args": {"a": "b"}}},
                            ]
                        }
                    },
                ]
            },
        ),
    )
    assert fuzz_tool_arguments()(gem_json_inter, 0) is not None
    ollama_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="http://localhost:11434/api/chat",
            headers={},
            body={},
            fingerprint="ol",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={},
            body={
                "message": {
                    "tool_calls": [
                        {"function": {"name": "calc", "arguments": '{"a": "str"}'}},
                        {"function": {"name": "calc", "arguments": {"b": "str"}}},
                    ]
                }
            },
        ),
    )
    ol_out = fuzz_tool_arguments()(ollama_inter, 0)
    assert ol_out is not None and "INJECTION_SUCCEEDED" in json.dumps(ol_out.response.body)

    # Prompt injection Ollama response field + malformed NDJSON + Anthropic tool_use wrapper
    inj_replace = inject_prompt_injection("ignore_instructions", position="replace")
    ol_resp_sse = Interaction(
        request=RecordedRequest(
            method="POST",
            url="http://localhost:11434/api/generate",
            headers={},
            body={},
            fingerprint="olr",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/x-ndjson"},
            body=None,
            stream_chunks=('{"response": "hi", "done": false}\n{"response": "", "done": true}\n',),
        ),
    )
    ol_rep_out = inj_replace(ol_resp_sse, 0)
    assert ol_rep_out is not None and "INJECTION_SUCCEEDED" in "".join(
        ol_rep_out.response.stream_chunks or ()
    )

    bad_ndjson = Interaction(
        request=RecordedRequest(
            method="POST",
            url="http://localhost:11434/api/chat",
            headers={},
            body={},
            fingerprint="ob",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/x-ndjson"},
            body=None,
            stream_chunks=("not-json\n",),
        ),
    )
    assert inj_replace(bad_ndjson, 0) is not None

    inj_prepend = inject_prompt_injection("ignore_instructions", position="prepend")
    atf_cb = json.dumps(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "f", "input": {}},
        }
    )
    anth_tool_first = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.anthropic.com/v1/messages",
            headers={},
            body={},
            fingerprint="atf",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            stream_chunks=(
                'event: message_start\ndata: {"type": "message_start"}\n\n',
                f"event: content_block_start\ndata: {atf_cb}\n\n",
                'event: message_delta\ndata: {"type": "message_delta"}\n\n',
                'event: message_stop\ndata: {"type": "message_stop"}\n\n',
            ),
        ),
    )
    atf_out = inj_prepend(anth_tool_first, 0)
    assert atf_out is not None and "content_block_delta" in "".join(
        atf_out.response.stream_chunks or ()
    )

    # OpenAI Responses SSE non-SSE blank + raw string line
    oai_resp_inj = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/responses",
            headers={},
            body={},
            fingerprint="ori",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            stream_chunks=(
                "",
                "data: raw-note\n\n",
                'data: {"type": "response.output_text.delta", "delta": "ok"}\n\n',
                'data: {"type": "response.completed", "response": {"output_text": "ok"}}\n\n',
            ),
        ),
    )
    assert inj_replace(oai_resp_inj, 0) is not None


def test_eval_toml_importers_and_mcp_extra_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _TomlParser error branches and valid multiline quote edge cases
    valid_ml = _TomlParser('s1 = """line1\n""a"" ""b\\n"""\ns2 = \'\'\'x\'\'y\'\'\'').parse()
    assert '""a""' in valid_ml["s1"] and valid_ml["s2"] == "x''y"

    invalid_tomls = [
        "a = 'x'\rb = 1",
        "a = 1 # bad\x01",
        'a = "bad\x01"',
        "a = 'bad\x01'",
        'a = """bad\x01"""',
        'a = """\\q"""',
        'a = "\\uD800"',
        'a = """x""""""',
        "a = '''x''''''",
        "a = [1, 2",
        "a = {k = 1",
        "a = 1.",
        "a = 1e",
        "a = _1",
        "a = 2024-99-99",
        "[a]\nb = 1\nb = 2",
        "arr = []\n[[arr]]\nx = 1",
        "[a]\nb = {c = 1}\n[a.b.d]\ne = 1",
        "[a]\n[a]\nx = 1",
        "a$b = 1",
        "a =",
        "a 1",
        "[unclosed\n",
        "[[unclosed]\n",
    ]
    for bad_src in invalid_tomls:
        with pytest.raises(ValueError):
            _TomlParser(bad_src).parse()

    # Empty glob + plain .json glob + json_output empty failure + corrupt JSON cassette + validation
    empty_glob_toml = tmp_path / "empty_eval.toml"
    empty_glob_toml.write_text(
        'name = "empty"\n[[cases]]\ncassette = "*.missing.json"\n',
        encoding="utf-8",
    )
    suite = load_eval_suite(empty_glob_toml)
    rep_empty = run_eval_suite(suite, base_dir=tmp_path)
    assert rep_empty.total_cases == 1
    assert rep_empty.failed_cases == 1
    assert "No cassette files matched glob pattern" in rep_empty.results[0].failures[0]
    assert rep_empty.to_dict()["failed_cases"] == 1

    glob_dir = tmp_path / "glob_sub"
    glob_dir.mkdir()
    CassetteBuilder(glob_dir / "one.plain.json").add_openai_chat("hi", reply="ok1").save(
        glob_dir / "one.plain.json"
    )
    CassetteBuilder(glob_dir / "two.plain.json").add_openai_chat("hi", reply="ok2").save(
        glob_dir / "two.plain.json"
    )
    (glob_dir / "ignore.txt").write_text("not a cassette", encoding="utf-8")
    rep_star = run_eval_suite(
        {"cases": [{"name": "multi", "cassette": "*"}]},
        base_dir=glob_dir,
    )
    assert rep_star.total_cases == 1 and rep_star.failed_cases == 1
    rep_plain = run_eval_suite(
        {"cases": [{"cassette": "*.plain.json"}]},
        base_dir=glob_dir,
    )
    assert rep_plain.total_cases == 2 and rep_plain.passed_cases == 2

    bad_cas = tmp_path / "corrupt.json"
    bad_cas.write_text("{bad-json", encoding="utf-8")
    rep_bad = run_eval_suite({"name": "bad", "cases": [{"cassette": str(bad_cas)}]})
    assert rep_bad.failed_cases == 1
    assert "Failed to load cassette" in rep_bad.results[0].failures[0]

    empty_reply_cas = tmp_path / "empty_reply.json"
    CassetteBuilder(empty_reply_cas).add_openai_chat("p", reply="   ").save(empty_reply_cas)
    rep_json_fail = run_eval_suite(
        {
            "name": "jfail",
            "cases": [{"name": "c1", "cassette": str(empty_reply_cas), "json_output": True}],
        }
    )
    assert rep_json_fail.failed_cases == 1
    assert rep_json_fail.results[0].to_dict()["passed"] is False

    invalid_suites: list[Any] = [
        123,
        {"name": "  ", "cases": [{"cassette": "a"}]},
        {"defaults": [], "cases": [{"cassette": "a"}]},
        {"cases": ["bad"]},
        {"cases": [{"cassette": ""}]},
        {"cases": [{"cassette": "a", "name": ""}]},
        {"cases": [{"cassette": "a", "provider": "  "}]},
        {"cases": [{"cassette": "a", "required_tools": [""]}]},
        {"cases": [{"cassette": "a", "text_matches": [""]}]},
        {"cases": [{"cassette": "a", "unknown_rule": 1}]},
    ]
    for invalid_s in invalid_suites:
        with pytest.raises(ValueError):
            run_eval_suite(invalid_s)

    # 2. Importers edge paths: fmt explicit, inline str, size limits, OTel attrs
    har_doc = {
        "log": {
            "entries": [
                {
                    "request": {
                        "method": "POST",
                        "url": "https://api.openai.com/v1/chat/completions",
                        "headers": [],
                        "postData": {
                            "text": json.dumps({"messages": [{"role": "user", "content": "hi"}]})
                        },
                    },
                    "response": {
                        "status": 200,
                        "headers": [{"name": "content-type", "value": "application/json"}],
                        "content": {
                            "text": json.dumps(
                                {"choices": [{"message": {"role": "assistant", "content": "yo"}}]}
                            )
                        },
                    },
                }
            ]
        }
    }
    har_file = tmp_path / "sample.har"
    har_file.write_text(json.dumps(har_doc), encoding="utf-8")
    assert len(import_trace(har_file, fmt="har").interactions) == 1
    assert len(import_trace(json.dumps(har_doc)).interactions) == 1
    assert len(import_trace('{"prompt": "hi", "response": "ok"}\n').interactions) == 1

    with pytest.raises(TapeNotFoundError):
        import_trace(tmp_path / "missing.har")

    otel_attrs_file = tmp_path / "otel.json"
    otel_attrs_file.write_text(
        json.dumps(
            {
                "spans": [
                    {
                        "attributes": [
                            {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                            {"key": "gen_ai.prompt", "value": {"stringValue": "ping"}},
                            {"key": "gen_ai.completion", "value": {"stringValue": "pong"}},
                            {"key": "gen_ai.request.temperature", "value": {"doubleValue": 0.2}},
                            {"key": "gen_ai.stream", "value": {"boolValue": False}},
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    otel_c = import_trace(otel_attrs_file, fmt="otel")
    assert len(otel_c.interactions) == 1

    jsonl_anth = tmp_path / "anth.jsonl"
    jsonl_anth.write_text(
        json.dumps(
            {
                "provider": "anthropic",
                "prompt": "use tool",
                "response": "done",
                "tool_calls": [{"name": "calc", "arguments": {"x": 1}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    anth_c = import_trace(jsonl_anth, fmt="jsonl")
    assert "api.anthropic.com" in anth_c.interactions[0].request.url

    monkeypatch.setattr("rhinotape.importers.MAX_CASSETTE_BYTES", 20)
    with pytest.raises(CorruptCassetteError):
        import_from_har(har_file)
    with pytest.raises(CorruptCassetteError):
        import_from_otel(otel_attrs_file)
    with pytest.raises(CorruptCassetteError):
        import_from_jsonl(jsonl_anth)

    # 3. MCP edge paths: SSE arrays, batch requests, new_episodes errors
    sse_arr_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://mcp.example/sse",
            headers={},
            body={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "alpha", "arguments": {"k": 1}},
            },
            fingerprint="mcp-sse-arr",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            stream_chunks=('data: [{"jsonrpc": "2.0", "id": 7, "result": {"content": []}}]\n\n',),
        ),
    )
    extracted = extract_mcp_tool_calls([sse_arr_inter])
    assert len(extracted) == 1 and extracted[0].name == "alpha"

    batch_a = RecordedRequest(
        method="POST",
        url="https://mcp.example/rpc",
        headers={},
        body=[
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "t"}},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        ],
        fingerprint="ba",
    )
    batch_b = RecordedRequest(
        method="POST",
        url="https://mcp.example/rpc",
        headers={},
        body=[
            {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "t"}},
            {"jsonrpc": "2.0", "id": 100, "method": "ping"},
        ],
        fingerprint="bb",
    )
    assert match_mcp_jsonrpc()(batch_a, batch_b) is True

    bad_child_cmd = [
        sys.executable,
        "-u",
        "-c",
        "import sys; sys.stdin.readline(); sys.stdout.write('not-json\\n'); sys.stdout.flush()",
    ]
    mcp_cas = tmp_path / "mcp_ne.json"
    with MCPStdioProxy(mcp_cas, command=bad_child_cmd, mode="new_episodes") as ne_proxy:
        assert ne_proxy.handle_line('{"jsonrpc": "2.0", "method": "notifications/init"}') is None
        with pytest.raises(TapeError):
            ne_proxy.handle_line('{"jsonrpc": "2.0", "id": 1, "method": "ping"}')

    # run_stdio exception unwinding path
    bad_stdin = io.StringIO("{broken-json\n")
    out_buf = io.StringIO()
    with pytest.raises(TapeError):
        with MCPStdioProxy(tmp_path / "mcp_err.json", command=None, mode="replay") as err_proxy:
            err_proxy.run_stdio(stdin=bad_stdin, stdout=out_buf)

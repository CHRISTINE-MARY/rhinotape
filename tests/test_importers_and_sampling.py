"""Tests for HAR 1.2 / OTel OTLP / JSONL importers and TapeASGIMiddleware sampling."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeASGIMiddleware,
    TapeConfig,
    TapeMode,
    import_from_har,
    import_from_jsonl,
    import_from_otel,
    import_trace,
    tape,
)
from rhinotape.cli import main as cli_main


def test_import_har_streaming_llm_only_and_pii_scrubbing(tmp_path: Path) -> None:
    sse_payload = (
        'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"Hel"}}]}\n\n'
        'data: {"id":"1","model":"gpt-4o-mini",'
        '"choices":[{"delta":{"content":"lo bob@example.com"}}],'
        '"usage":{"prompt_tokens":12,"completion_tokens":4}}\n\n'
        "data: [DONE]\n\n"
    )
    har_doc = {
        "log": {
            "version": "1.2",
            "entries": [
                {
                    "time": 12.5,
                    "request": {
                        "method": "GET",
                        "url": "https://cdn.example.com/logo.png",
                        "headers": [],
                    },
                    "response": {
                        "status": 200,
                        "headers": [{"name": "content-type", "value": "image/png"}],
                        "content": {
                            "mimeType": "image/png",
                            "text": "aGVsbG8=",
                            "encoding": "base64",
                        },
                    },
                },
                {
                    "time": 85.4,
                    "request": {
                        "method": "POST",
                        "url": "https://api.openai.com/v1/chat/completions?api_key=sk-secret-qp",
                        "headers": [
                            {"name": "Authorization", "value": "Bearer super-secret-token-123456"}
                        ],
                        "postData": {
                            "mimeType": "application/json",
                            "text": json.dumps(
                                {
                                    "model": "gpt-4o-mini",
                                    "stream": True,
                                    "messages": [
                                        {"role": "user", "content": "Email alice@example.com"}
                                    ],
                                }
                            ),
                        },
                    },
                    "response": {
                        "status": 200,
                        "headers": [{"name": "Content-Type", "value": "text/event-stream"}],
                        "content": {"mimeType": "text/event-stream", "text": sse_payload},
                    },
                },
            ],
        }
    }
    har_path = tmp_path / "capture.har"
    har_path.write_text(json.dumps(har_doc), encoding="utf-8")

    full_cass = import_from_har(har_path, redact_pii=["email"])
    assert len(full_cass.interactions) == 2

    llm_cass = import_trace(
        har_path,
        output_path=tmp_path / "filtered.tape.json",
        filter_llm_only=True,
        redact_pii=["email"],
    )
    assert len(llm_cass.interactions) == 1
    inter = llm_cass.interactions[0]
    assert inter.llm.provider == "openai"
    assert inter.llm.model == "gpt-4o-mini"
    assert inter.llm.is_stream is True
    assert "alice@example.com" not in json.dumps(inter.request.body)
    assert "bob@example.com" not in inter.llm.text
    assert inter.request.headers["Authorization"] == "[REDACTED]"
    assert "[REDACTED]" in inter.request.url or "REDACTED" in inter.request.url
    assert inter.response.stream_chunks is not None

    llm_cass.save()
    with tape(tmp_path / "filtered.tape.json", mode="replay"):
        with httpx.Client() as client:
            with client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions?api_key=anything",
                json={
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Email [REDACTED]"}],
                },
            ) as stream_resp:
                body = "".join(stream_resp.iter_text())
                assert "Hel" in body
                assert "[REDACTED]" in body


def test_import_otel_and_jsonl_roundtrip_and_batch_and_cli(tmp_path: Path) -> None:
    src_tape = tmp_path / "source.tape.json"
    (
        CassetteBuilder(src_tape)
        .add_openai_chat(
            "Check weather in Tokyo",
            reply="Sunny, 24C",
            model="gpt-4o-mini",
            tool_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}, "call_id": "c1"}],
            input_tokens=40,
            output_tokens=15,
            cached_input_tokens=10,
            reasoning_tokens=3,
        )
        .add_anthropic_message(
            "Summarize",
            reply="Short summary",
            thinking="Let me think",
            model="claude-sonnet-4-20250514",
            input_tokens=30,
            output_tokens=20,
            cached_input_tokens=5,
        )
        .build()
        .save()
    )

    otel_path = tmp_path / "traces.otel.json"
    jsonl_path = tmp_path / "rows.jsonl"
    assert cli_main(["export", str(src_tape), "--format", "otel", "-o", str(otel_path)]) == 0
    assert cli_main(["export", str(src_tape), "--format", "jsonl", "-o", str(jsonl_path)]) == 0

    from_otel = import_from_otel(otel_path, output_path=tmp_path / "from_otel.tape.json")
    assert len(from_otel.interactions) == 2
    assert from_otel.interactions[0].llm.provider == "openai"
    assert from_otel.interactions[0].llm.model == "gpt-4o-mini"
    assert from_otel.interactions[0].llm.usage.input_tokens == 40
    assert from_otel.interactions[0].llm.usage.output_tokens == 15
    assert from_otel.interactions[0].llm.usage.cached_input_tokens == 10
    assert from_otel.interactions[0].llm.usage.reasoning_tokens == 3
    assert from_otel.interactions[0].llm.tool_calls[0].name == "get_weather"
    assert from_otel.interactions[1].llm.provider == "anthropic"
    assert from_otel.interactions[1].llm.usage.input_tokens == 30
    assert from_otel.interactions[1].llm.usage.cached_input_tokens == 5

    from_jsonl = import_from_jsonl(jsonl_path, output_path=tmp_path / "from_jsonl.tape.json")
    assert len(from_jsonl.interactions) == 2
    assert from_jsonl.interactions[0].llm.text == "Sunny, 24C"
    assert from_jsonl.interactions[1].llm.thinking == "Let me think"

    # OpenAI Batch API JSONL format
    batch_file = tmp_path / "batch_output.jsonl"
    batch_file.write_text(
        json.dumps(
            {
                "id": "batch_req_1",
                "custom_id": "req-1",
                "response": {
                    "status_code": 200,
                    "body": {
                        "id": "chatcmpl-batch",
                        "object": "chat.completion",
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "batch ok"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    batch_cass = import_trace(batch_file)
    assert batch_cass.interactions[0].llm.text == "batch ok"

    # CLI `rhinotape import ... --gen-test ...`
    cli_tape = tmp_path / "cli_imported.tape.json"
    cli_test = tmp_path / "test_imported_generated.py"
    assert (
        cli_main(
            [
                "import",
                str(otel_path),
                "-o",
                str(cli_tape),
                "--gen-test",
                str(cli_test),
            ]
        )
        == 0
    )
    assert cli_tape.is_file()
    assert Cassette.load(cli_tape).interactions[0].llm.model == "gpt-4o-mini"
    gen_code = cli_test.read_text(encoding="utf-8")
    assert "assert_call_count(2)" in gen_code
    assert str(cli_tape.as_posix()) in gen_code


@pytest.mark.asyncio
async def test_asgi_middleware_sampling_and_record_only_on_error(tmp_path: Path) -> None:
    tape_dir = tmp_path / "asgi_sampling"

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        del receive
        path = scope["path"]
        assert scope.get("state", {}).get("rhinotape") is not None
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    200,
                    json={
                        "id": "cmpl-1",
                        "object": "chat.completion",
                        "model": "gpt-4o-mini",
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                    },
                )
            )
        ) as client:
            await client.post("https://api.openai.com/v1/chat/completions", json={"path": path})

        if path == "/boom":
            raise RuntimeError("unhandled boom")
        status = 502 if path == "/upstream-fail" else 200
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"done"})

    # 1) sample_rate=0.25 with deterministic sampler: >= 0.25 skips TapeSession creation
    draws = iter([0.80, 0.10])
    sampled_app = TapeASGIMiddleware(
        app,
        config=TapeConfig(tape_dir=tape_dir / "sampled", mode=TapeMode.RECORD),
        sample_rate=0.25,
        sampler=lambda: next(draws),
        expose_headers=True,
    )

    async def _call(mw: TapeASGIMiddleware, path: str) -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        scope: dict[str, Any] = {"type": "http", "method": "POST", "path": path, "headers": []}

        async def _recv() -> dict[str, Any]:
            return {"type": "http.request", "body": b""}

        async def _send(msg: dict[str, Any]) -> None:
            sent.append(msg)

        await mw(scope, _recv, _send)
        return sent

    # Draw 0.80 >= 0.25: app gets NO rhinotape session in scope['state']
    with pytest.raises(AssertionError):
        await _call(sampled_app, "/miss")
    assert not (tape_dir / "sampled" / "POST__miss.tape.json").exists()

    # Draw 0.10 < 0.25: recorded normally
    ev = await _call(sampled_app, "/hit")
    assert dict(ev[0]["headers"])[b"x-tape-calls"] == b"1"
    assert (tape_dir / "sampled" / "POST__hit.tape.json").is_file()

    with pytest.raises(ValueError, match="sample_rate"):
        TapeASGIMiddleware(app, sample_rate=1.5)

    # 2) record_only_on_error=True: 200 discarded, 502 & exception persisted!
    err_app = TapeASGIMiddleware(
        app,
        config=TapeConfig(tape_dir=tape_dir / "errors", mode=TapeMode.RECORD),
        record_only_on_error=True,
    )
    await _call(err_app, "/ok")
    assert not (tape_dir / "errors" / "POST__ok.tape.json").exists()

    await _call(err_app, "/upstream-fail")
    assert (tape_dir / "errors" / "POST__upstream-fail.tape.json").is_file()

    with pytest.raises(RuntimeError, match="unhandled boom"):
        await _call(err_app, "/boom")
    assert (tape_dir / "errors" / "POST__boom.tape.json").is_file()


@pytest.mark.parametrize("content", ["", "   "])
def test_import_trace_auto_on_empty_file_returns_empty_cassette(
    tmp_path: Path, content: str
) -> None:
    # Regression test for #43: an empty (or whitespace-only) trace file used to be
    # read as the path "." and raised CorruptCassetteError ("Is a directory").
    trace = tmp_path / "empty.txt"
    trace.write_text(content, encoding="utf-8")

    cassette = import_trace(trace, fmt="auto", output_path=tmp_path / "out.tape.json")

    assert isinstance(cassette, Cassette)
    assert cassette.interactions == []


@pytest.mark.parametrize("content", ["", "   "])
def test_import_from_jsonl_treats_empty_string_as_content(tmp_path: Path, content: str) -> None:
    cassette = import_from_jsonl(content, output_path=tmp_path / "out.tape.json")

    assert cassette.interactions == []


def test_import_from_har_parses_base64_sse_and_ndjson_streams() -> None:
    sse_raw = (
        'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"hi"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    ndjson_raw = '{"model":"llama3.2","message":{"content":"ok"},"done":true}\n'
    har = {
        "log": {
            "entries": [
                {
                    "request": {
                        "method": "POST",
                        "url": "https://api.openai.com/v1/chat/completions",
                        "headers": [],
                    },
                    "response": {
                        "status": 200,
                        "headers": [],
                        "content": {
                            "mimeType": "text/event-stream",
                            "text": base64.b64encode(sse_raw.encode("utf-8")).decode("ascii"),
                            "encoding": "base64",
                        },
                    },
                },
                {
                    "request": {
                        "method": "POST",
                        "url": "https://ollama.local/api/chat",
                        "headers": [],
                    },
                    "response": {
                        "status": 200,
                        "headers": [],
                        "content": {
                            "mimeType": "application/x-ndjson",
                            "text": base64.b64encode(ndjson_raw.encode("utf-8")).decode("ascii"),
                            "encoding": "base64",
                        },
                    },
                },
                {
                    "request": {
                        "method": "POST",
                        "url": "https://api.openai.com/v1/chat/completions",
                        "headers": [],
                    },
                    "response": {
                        "status": 200,
                        "headers": [],
                        "content": {
                            "mimeType": "text/event-stream",
                            "text": base64.b64encode(b"\xff\xfe").decode("ascii"),
                            "encoding": "base64",
                        },
                    },
                },
            ]
        }
    }

    cassette = import_from_har(json.dumps(har))

    sse_resp = cassette.interactions[0].response
    assert sse_resp.body_encoding == "stream"
    assert sse_resp.body is None
    assert sse_resp.stream_chunks == (
        'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"hi"}}]}\n\n',
        "data: [DONE]\n\n",
    )

    ndjson_resp = cassette.interactions[1].response
    assert ndjson_resp.body_encoding == "stream"
    assert ndjson_resp.body is None
    assert ndjson_resp.stream_chunks == (ndjson_raw,)

    invalid_utf8_resp = cassette.interactions[2].response
    assert invalid_utf8_resp.body_encoding == "base64"
    assert invalid_utf8_resp.stream_chunks is None

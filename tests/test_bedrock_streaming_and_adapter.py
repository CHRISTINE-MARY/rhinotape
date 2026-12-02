"""Tests for Wave 6: AWS Bedrock EventStream binary codec, parser, pricing, and botocore."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import pytest

from rhinotape import (
    BEDROCK_VOLATILE_HEADERS,
    EVENTSTREAM_CONTENT_TYPE,
    Cassette,
    CorruptCassetteError,
    TapeSession,
    decode_eventstream_messages,
    encode_eventstream_message,
    encode_eventstream_stream,
    estimate_cost_usd,
    eventstream_bytes_to_sse_chunks,
    sse_chunks_to_eventstream_bytes,
    wrap_botocore_client,
)
from rhinotape.eventstream import EventStreamIncrementalDecoder
from rhinotape.parsers import parse_llm_interaction


def test_eventstream_binary_roundtrip_and_crc_checks() -> None:
    single = encode_eventstream_message(
        "contentBlockDelta",
        {"contentBlockIndex": 0, "delta": {"text": "Hi "}},
        extra_headers={":x-custom": "ok"},
    )
    assert decode_eventstream_messages(single)[0].headers[":x-custom"] == "ok"

    payload_bytes = encode_eventstream_stream(
        [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hi "}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Bedrock"}}),
            ("metadata", {"usage": {"inputTokens": 12, "outputTokens": 5}}),
        ]
    )
    msgs = decode_eventstream_messages(payload_bytes)
    assert [m.event_type for m in msgs] == [
        "messageStart",
        "contentBlockDelta",
        "contentBlockDelta",
        "metadata",
    ]
    assert msgs[1].json_payload() == {"contentBlockIndex": 0, "delta": {"text": "Hi "}}

    # SSE roundtrip preserves valid EventStream frames with intact CRC32 checksums
    sse_chunks = eventstream_bytes_to_sse_chunks(payload_bytes)
    rebuilt = sse_chunks_to_eventstream_bytes(sse_chunks)
    redecoded = decode_eventstream_messages(rebuilt)
    assert [m.json_payload() for m in redecoded] == [m.json_payload() for m in msgs]

    # Prelude CRC corruption raises CorruptCassetteError
    bad_prelude = bytearray(payload_bytes)
    bad_prelude[8] ^= 0xFF
    with pytest.raises(CorruptCassetteError, match="prelude CRC32"):
        decode_eventstream_messages(bytes(bad_prelude))

    # Trailer message CRC corruption raises CorruptCassetteError
    first_len = struct.unpack_from("!I", payload_bytes, 0)[0]
    bad_msg = bytearray(payload_bytes)
    bad_msg[first_len - 1] ^= 0xFF
    with pytest.raises(CorruptCassetteError, match="message CRC32"):
        decode_eventstream_messages(bytes(bad_msg))

    # Payload exceeding max_bytes fails loudly
    with pytest.raises(CorruptCassetteError, match="exceeds maximum allowed size"):
        decode_eventstream_messages(payload_bytes, max_bytes=16)


def test_eventstream_incremental_decoder_split_chunks() -> None:
    wire = encode_eventstream_stream(
        [
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "chunked"}}),
            ("messageStop", {"stopReason": "end_turn"}),
        ]
    )
    dec = EventStreamIncrementalDecoder()
    emitted: list[str] = []
    # Split across awkward byte boundaries (inside prelude, headers, payload, CRC)
    for i in range(0, len(wire), 7):
        emitted.extend(dec.feed(wire[i : i + 7]))
    dec.finish()
    assert len(emitted) == 2
    assert '"text":"chunked"' in emitted[0]
    assert "messageStop" in emitted[1]

    partial = EventStreamIncrementalDecoder()
    partial.feed(wire[:5])
    with pytest.raises(CorruptCassetteError, match="Incomplete trailing"):
        partial.finish()


def test_bedrock_converse_json_parser_preserves_reasoning_text() -> None:
    model = "anthropic.claude-3-7-sonnet-20250219-v1:0"
    summary = parse_llm_interaction(
        url=f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/converse",
        request_body={"modelId": model},
        response_body={
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "Check the input."}}},
                        {"reasoningContent": {"redactedContent": "b3BhcXVl"}},
                        {"reasoningContent": {"reasoningText": {"text": "Then respond."}}},
                        {"text": "Done."},
                    ],
                }
            },
            "usage": {"inputTokens": 10, "outputTokens": 5},
        },
    )

    assert summary.thinking == "Check the input.\nThen respond."
    assert summary.text == "Done."


def test_bedrock_converse_stream_parser_thinking_tools_and_cache() -> None:
    url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com"
        "/model/us.anthropic.claude-sonnet-4-5-20250929-v1%3A0/converse-stream"
    )
    wire = encode_eventstream_stream(
        [
            ("messageStart", {"role": "assistant"}),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "Thinking..."}}},
            ),
            (
                "contentBlockStart",
                {
                    "contentBlockIndex": 1,
                    "start": {"toolUse": {"toolUseId": "tu_1", "name": "lookup_weather"}},
                },
            ),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"city":'}}},
            ),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '"Hanoi"}'}}},
            ),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 2, "delta": {"text": "Sunny in Hanoi."}},
            ),
            ("messageStop", {"stopReason": "tool_use"}),
            (
                "metadata",
                {
                    "usage": {
                        "inputTokens": 200,
                        "outputTokens": 50,
                        "cacheReadInputTokens": 120,
                        "cacheWriteInputTokens": 40,
                    }
                },
            ),
        ]
    )
    summary = parse_llm_interaction(
        url=url,
        request_body={"messages": [{"role": "user", "content": [{"text": "Weather?"}]}]},
        response_body=wire,
        content_type=EVENTSTREAM_CONTENT_TYPE,
    )
    assert summary.provider == "bedrock"
    assert summary.model == "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert summary.thinking == "Thinking..."
    assert summary.text == "Sunny in Hanoi."
    assert summary.is_stream is True
    assert len(summary.tool_calls) == 1
    assert summary.tool_calls[0].call_id == "tu_1"
    assert summary.tool_calls[0].name == "lookup_weather"
    assert summary.tool_calls[0].arguments == {"city": "Hanoi"}
    assert summary.usage.input_tokens == 200
    assert summary.usage.output_tokens == 50
    assert summary.usage.cached_input_tokens == 120
    assert summary.usage.cache_creation_tokens == 40
    assert summary.estimated_cost_usd > 0.0


def test_bedrock_invoke_with_response_stream_anthropic_and_nova_pricing() -> None:
    nova_cost = estimate_cost_usd("us.amazon.nova-pro-v1:0", 1_000_000, 1_000_000)
    assert nova_cost == pytest.approx(0.80 + 3.20)
    sonnet_cost = estimate_cost_usd("eu.anthropic.claude-sonnet-4-5-20250929-v1:0", 1_000_000, 0)
    assert sonnet_cost > 0.0

    anthropic_events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 30}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Yo!"}},
        {"type": "message_delta", "usage": {"output_tokens": 12}},
    ]
    wire = encode_eventstream_stream(
        [
            ("chunk", {"bytes": base64.b64encode(json.dumps(ev).encode("utf-8")).decode("ascii")})
            for ev in anthropic_events
        ]
    )
    url = (
        "https://bedrock-runtime.us-west-2.amazonaws.com"
        "/model/anthropic.claude-sonnet-4-5-20250929-v1:0/invoke-with-response-stream"
    )
    summary = parse_llm_interaction(
        url=url,
        request_body={},
        response_body=wire,
        content_type=EVENTSTREAM_CONTENT_TYPE,
    )
    assert summary.provider == "bedrock"
    assert summary.text == "Yo!"
    assert summary.usage.input_tokens == 30
    assert summary.usage.output_tokens == 12


def test_session_httpx_sync_and_async_bedrock_eventstream_record_replay(
    tmp_path: Path,
) -> None:
    wire = encode_eventstream_stream(
        [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello "}}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "world"}}),
            ("metadata", {"usage": {"inputTokens": 10, "outputTokens": 4}}),
        ]
    )
    url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com"
        "/model/us.amazon.nova-pro-v1:0/converse-stream"
    )

    class _SyncUpstream(httpx.BaseTransport):
        calls = 0

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            self.calls += 1

            class _ByteGen(httpx.SyncByteStream):
                def __iter__(self) -> Any:
                    yield wire[:11]
                    yield wire[11:]

            return httpx.Response(
                200,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                stream=_ByteGen(),
                request=request,
            )

    upstream = _SyncUpstream()
    tape_path = tmp_path / "bedrock_sync.tape.json"
    with TapeSession(tape_path, mode="once"):
        with httpx.Client(transport=upstream) as client:
            with client.stream(
                "POST", url, json={"messages": [{"role": "user", "content": []}]}
            ) as r:
                recorded_wire = r.read()
                assert len(decode_eventstream_messages(recorded_wire)) == 4
    assert upstream.calls == 1

    # Replay streaming and verify byte-valid EventStream frames & LLM summary
    with TapeSession(tape_path, mode="replay") as replay_sess:
        with httpx.Client(transport=upstream) as client:
            with client.stream(
                "POST", url, json={"messages": [{"role": "user", "content": []}]}
            ) as r:
                replayed_wire = b"".join(r.iter_raw())
                msgs = decode_eventstream_messages(replayed_wire)
                assert [m.event_type for m in msgs] == [
                    "messageStart",
                    "contentBlockDelta",
                    "contentBlockDelta",
                    "metadata",
                ]
        assert replay_sess.interactions[-1].llm.provider == "bedrock"
        assert replay_sess.interactions[-1].llm.text == "Hello world"
    assert upstream.calls == 1

    # Async EventStream record + non-stream & stream replay
    class _AsyncUpstream(httpx.AsyncBaseTransport):
        calls = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            self.calls += 1

            class _AsyncGen(httpx.AsyncByteStream):
                async def __aiter__(self) -> Any:
                    yield wire[:15]
                    yield wire[15:]

            return httpx.Response(
                200,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                stream=_AsyncGen(),
                request=request,
            )

    async_upstream = _AsyncUpstream()
    async_tape = tmp_path / "bedrock_async.tape.json"

    async def _run_async() -> None:
        with TapeSession(async_tape, mode="once"):
            async with httpx.AsyncClient(transport=async_upstream) as client:
                async with client.stream("POST", url, json={"messages": []}) as r:
                    async for _ in r.aiter_raw():
                        pass
        with TapeSession(async_tape, mode="replay"):
            async with httpx.AsyncClient(transport=async_upstream) as client:
                async with client.stream("POST", url, json={"messages": []}) as r:
                    chunks = [part async for part in r.aiter_raw()]
                    assert len(decode_eventstream_messages(b"".join(chunks))) == 4

    asyncio.run(_run_async())
    assert async_upstream.calls == 1


def test_botocore_wrap_client_and_global_patch_with_fake_botocore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wire = encode_eventstream_stream(
        [
            ("messageStart", {"role": "assistant"}),
            ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "via botocore"}}),
            ("metadata", {"usage": {"inputTokens": 5, "outputTokens": 3}}),
        ]
    )
    url = (
        "https://bedrock-runtime.us-east-1.amazonaws.com"
        "/model/amazon.nova-lite-v1:0/converse-stream"
    )
    live_calls = 0

    class _FakeRaw:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

    class _FakeHttpSession:
        def send(self, request: Any, **kwargs: Any) -> Any:
            nonlocal live_calls
            del kwargs
            live_calls += 1
            return SimpleNamespace(
                url=request.url,
                status_code=200,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                raw=_FakeRaw(wire),
            )

    fake_client = SimpleNamespace(_endpoint=SimpleNamespace(http_session=_FakeHttpSession()))
    cassette_path = tmp_path / "boto_wrap.tape.json"
    req_obj = SimpleNamespace(
        method="POST",
        url=url,
        headers={
            "Authorization": "AWS4-HMAC-SHA256 Credential=SECRET",
            "X-Amz-Date": "20261127T000000Z",
            "amz-sdk-invocation-id": "uuid-1",
            "Content-Type": "application/json",
        },
        body=b'{"messages":[{"role":"user","content":[{"text":"hi"}]}]}',
    )

    with TapeSession(cassette_path, mode="once") as rec_sess:
        wrap_botocore_client(fake_client, session=rec_sess)
        wrap_botocore_client(fake_client, session=rec_sess)  # idempotent
        resp = fake_client._endpoint.http_session.send(req_obj)
        assert len(decode_eventstream_messages(resp.raw.read())) == 3
    assert live_calls == 1

    with TapeSession(cassette_path, mode="replay") as rep_sess:
        # SigV4 volatile headers differ completely during replay, yet match succeeds
        replay_req = SimpleNamespace(
            method="POST",
            url=url,
            headers={
                "Authorization": "AWS4-HMAC-SHA256 Credential=DIFFERENT",
                "X-Amz-Date": "20990101T000000Z",
                "amz-sdk-invocation-id": "uuid-999",
                "Content-Type": "application/json",
            },
            body=b'{"messages":[{"role":"user","content":[{"text":"hi"}]}]}',
        )
        # Volatile headers stripped when recorded
        recorded_hdrs = {
            k.lower() for k in Cassette.load(cassette_path).interactions[0].request.headers
        }
        assert not (recorded_hdrs & BEDROCK_VOLATILE_HEADERS)

        fake_client2 = SimpleNamespace(_endpoint=SimpleNamespace(http_session=_FakeHttpSession()))
        wrap_botocore_client(fake_client2, session=rep_sess)
        replayed = fake_client2._endpoint.http_session.send(replay_req)
        assert replayed.status_code == 200
        assert len(decode_eventstream_messages(replayed.raw.read())) == 3
        assert rep_sess.interactions[-1].llm.text == "via botocore"
    assert live_calls == 1

    # Also exercise patch_botocore=True against synthetic botocore.httpsession module
    fake_botocore = ModuleType("botocore")
    fake_httpsession = ModuleType("botocore.httpsession")

    class _FakeURLLib3Session:
        def send(self, request: Any, **kwargs: Any) -> Any:
            nonlocal live_calls
            del kwargs
            live_calls += 1
            return SimpleNamespace(
                url=request.url,
                status_code=200,
                headers={"content-type": EVENTSTREAM_CONTENT_TYPE},
                raw=_FakeRaw(wire),
            )

    fake_httpsession.URLLib3Session = _FakeURLLib3Session  # type: ignore[attr-defined]
    fake_botocore.httpsession = fake_httpsession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.httpsession", fake_httpsession)

    orig_method = _FakeURLLib3Session.send
    patch_tape = tmp_path / "boto_patch.tape.json"
    with TapeSession(patch_tape, mode="once", patch_botocore=True):
        sess = _FakeURLLib3Session()
        sess.send(req_obj)
    # Refcount drops to zero on exit -> method restored
    assert _FakeURLLib3Session.send is orig_method
    assert live_calls == 2

    with TapeSession(patch_tape, mode="replay", patch_botocore=True):
        sess = _FakeURLLib3Session()
        out = sess.send(req_obj)
        assert len(decode_eventstream_messages(out.raw.read())) == 3
    assert live_calls == 2

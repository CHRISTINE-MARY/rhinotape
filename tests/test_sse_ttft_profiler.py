"""Tests for Streaming Performance Profiler (TTFT, chunk ITL delays, tok/s, paced replay, SLAs)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import aiohttp
import httpx
import pytest
import requests
from aiohttp import web

from rhinotape import (
    Cassette,
    CorruptCassetteError,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    TapeSession,
    Usage,
    compare_cassettes,
    fail_nth,
    inject_latency,
    render_compare_markdown,
    render_compare_text,
    render_html_report,
    replace_response,
    tape,
    truncate_stream,
)
from rhinotape.cassette import cassette_json_schema
from rhinotape.cli import main as cli_main
from rhinotape.models import compute_ttft_from_chunks, is_meaningful_stream_chunk
from rhinotape.requests_adapter import _ReplayRequestsRaw


class _DelayedSyncSSEStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Any:
        for delay_s, data in self._chunks:
            if delay_s > 0.0:
                time.sleep(delay_s)
            yield data


class _DelayedAsyncSSEStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[tuple[float, bytes]]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> Any:
        for delay_s, data in self._chunks:
            if delay_s > 0.0:
                await asyncio.sleep(delay_s)
            yield data


@pytest.mark.parametrize(
    ("chunks", "has_content"),
    [
        pytest.param(
            [
                {"type": "response.created"},
                {"type": "response.in_progress"},
                {"type": "response.output_item.added", "item": {"type": "message"}},
                {"type": "response.output_text.delta", "delta": ""},
                {"type": "response.output_text.delta", "delta": "Hi"},
            ],
            True,
            id="openai-responses",
        ),
        pytest.param(
            [
                {"type": "content_block_start", "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
            ],
            True,
            id="anthropic",
        ),
        pytest.param(
            [
                {"type": "message-start"},
                {"type": "content-start", "delta": {"message": {"content": {"text": ""}}}},
                {"type": "content-delta", "delta": {"message": {"content": {"text": "Hi"}}}},
            ],
            True,
            id="cohere",
        ),
        pytest.param(
            [{"type": "response.created"}, {"type": "response.completed"}],
            False,
            id="responses-no-content",
        ),
        pytest.param(
            [
                {"type": "content_block_start", "content_block": {"type": "thinking"}},
                {
                    "type": "content_block_delta",
                    "delta": {"type": "thinking_delta", "thinking": ""},
                },
                {
                    "type": "content_block_delta",
                    "delta": {"type": "signature_delta", "signature": "test-signature"},
                },
                {"type": "message_delta", "usage": {"output_tokens": 1}},
            ],
            False,
            id="anthropic-omitted-thinking",
        ),
        pytest.param(
            ['event: message-start\ndata: {"id":"m1"}\n\n', {"type": "message-end"}],
            False,
            id="cohere-no-content",
        ),
        pytest.param(
            [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": "Hi"}}]},
            ],
            True,
            id="openai-chat",
        ),
        pytest.param([": keepalive\n\n", "data: [DONE]\n\n"], False, id="keepalive-and-done"),
    ],
)
def test_ttft_waits_for_generated_content(
    chunks: list[dict[str, Any] | str], has_content: bool
) -> None:
    sse_chunks = [
        chunk if isinstance(chunk, str) else f"data: {json.dumps(chunk)}\n\n" for chunk in chunks
    ]
    delays = [5.0] * (len(sse_chunks) - 1)
    delays.append(60.0 - sum(delays))
    assert compute_ttft_from_chunks(sse_chunks, delays) == (60.0 if has_content else None)


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.reasoning_summary_text.delta", "delta": " "},
        {"type": "response.function_call_arguments.delta", "delta": "{"},
        {"type": "response.output_item.added", "item": {"type": "function_call", "name": "lookup"}},
        {"type": "response.image_generation_call.partial_image", "partial_image_b64": "dGVzdA=="},
        {"type": "content_block_start", "content_block": {"type": "text", "text": "Hi"}},
        {"type": "content_block_start", "content_block": {"type": "tool_use", "name": "lookup"}},
        {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Check"}},
        {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{"}},
        {"type": "tool-plan-delta", "delta": {"message": {"tool_plan": "Look up"}}},
        {
            "type": "tool-call-start",
            "delta": {"message": {"tool_calls": {"function": {"name": "lookup", "arguments": ""}}}},
        },
        {
            "type": "tool-call-delta",
            "delta": {"message": {"tool_calls": {"function": {"arguments": "{"}}}},
        },
    ],
)
def test_generated_stream_events_count_as_content(event: dict[str, Any]) -> None:
    assert is_meaningful_stream_chunk(f"data: {json.dumps(event)}\n\n")


# ---------------------------------------------------------------------------
# 1. Models, Schema, Validation, Stats & Legacy Backward Compatibility
# ---------------------------------------------------------------------------


def test_models_schema_validation_stats_and_legacy_compat(tmp_path: Path) -> None:
    # Omit new fields in to_dict() when None
    plain_resp = RecordedResponse(status_code=200, headers={}, body={"ok": True})
    assert "chunk_delays_ms" not in plain_resp.to_dict()

    plain_llm = LLMCallSummary(provider="openai", model="gpt-4o-mini")
    assert "ttft_ms" not in plain_llm.to_dict()
    assert "tokens_per_second" not in plain_llm.to_dict()

    # Round-trip when populated (.tape.json and .tape.json.gz)
    stream_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body={"model": "gpt-4o-mini", "stream": True},
            fingerprint="fp-stream-1",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n',
                "data: [DONE]\n\n",
            ),
            chunk_delays_ms=(42.5, 8.25),
        ),
        latency_ms=50.75,
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o-mini",
            usage=Usage(input_tokens=12, output_tokens=8),
            estimated_cost_usd=0.00001,
            text="Hi",
            is_stream=True,
            ttft_ms=42.5,
            tokens_per_second=969.7,
        ),
    )

    for ext in (".tape.json", ".tape.json.gz"):
        cpath = tmp_path / f"prof{ext}"
        cass = Cassette(path=cpath, interactions=[stream_inter])
        assert cass.validate() == []
        cass.save()
        reloaded = Cassette.load(cpath)
        assert reloaded.validate() == []
        r0 = reloaded.interactions[0]
        assert r0.response.chunk_delays_ms == (42.5, 8.25)
        assert r0.llm.ttft_ms == pytest.approx(42.5)
        assert r0.llm.tokens_per_second == pytest.approx(969.7)
        st = reloaded.stats()
        assert st["avg_ttft_ms"] == pytest.approx(42.5)
        assert st["avg_tokens_per_second"] == pytest.approx(969.7)

    # Cassette.stats() returns None for avg_ttft_ms / avg_tokens_per_second when absent
    legacy_raw = json.dumps(
        {
            "schema_version": 2,
            "recorded_at": "2026-01-01T00:00:00Z",
            "interactions": [
                {
                    "request": {
                        "method": "POST",
                        "url": "https://api.openai.com/v1/chat/completions",
                        "headers": {},
                        "body": {"q": 1},
                        "fingerprint": "legacy-fp",
                    },
                    "response": {
                        "status_code": 200,
                        "headers": {},
                        "body": {"ok": True},
                    },
                    "latency_ms": 15.0,
                    "llm": {
                        "provider": "openai",
                        "model": "gpt-4o-mini",
                        "usage": {"input_tokens": 5, "output_tokens": 3},
                        "estimated_cost_usd": 0.0001,
                        "tool_calls": [],
                        "text": "ok",
                        "is_stream": False,
                    },
                }
            ],
        }
    )
    legacy_cass = Cassette.from_json(legacy_raw)
    assert legacy_cass.interactions[0].response.chunk_delays_ms is None
    assert legacy_cass.interactions[0].llm.ttft_ms is None
    assert legacy_cass.interactions[0].llm.tokens_per_second is None
    legacy_stats = legacy_cass.stats()
    assert legacy_stats["avg_ttft_ms"] is None
    assert legacy_stats["avg_tokens_per_second"] is None

    # JSON schema includes new properties
    schema = cassette_json_schema()
    item_props = schema["properties"]["interactions"]["items"]["properties"]
    assert "chunk_delays_ms" in item_props["response"]["properties"]
    assert "ttft_ms" in item_props["llm"]["properties"]
    assert "tokens_per_second" in item_props["llm"]["properties"]

    # from_dict() rejects bool, NaN, Inf, negative, and non-list values
    for bad_delays in ([True], [-0.1], [float("nan")], [float("inf")], "not-a-list"):
        with pytest.raises((TypeError, ValueError)):
            RecordedResponse.from_dict(
                {
                    "status_code": 200,
                    "body": None,
                    "body_encoding": "stream",
                    "stream_chunks": ["a"],
                    "chunk_delays_ms": bad_delays,
                }
            )
    for bad_metric in (True, False, -1.0, float("nan"), float("inf"), "bad"):
        with pytest.raises((TypeError, ValueError)):
            LLMCallSummary.from_dict({"provider": "openai", "ttft_ms": bad_metric})
        with pytest.raises((TypeError, ValueError)):
            LLMCallSummary.from_dict({"provider": "openai", "tokens_per_second": bad_metric})

    # Corrupt JSON with negative ttft_ms raises CorruptCassetteError via Cassette.from_json
    with pytest.raises(CorruptCassetteError):
        Cassette.from_json(
            json.dumps(
                {
                    "schema_version": 2,
                    "interactions": [
                        {
                            "request": {
                                "method": "POST",
                                "url": "https://x.test",
                                "fingerprint": "f",
                            },
                            "response": {"status_code": 200},
                            "llm": {"ttft_ms": -5.0},
                        }
                    ],
                }
            )
        )

    # Cassette.validate() detects mismatched chunk_delays_ms length vs stream_chunks
    mismatched_cass = Cassette(
        path=tmp_path / "mismatch.tape.json",
        interactions=[
            Interaction(
                request=stream_inter.request,
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=("chunk1\n\n", "chunk2\n\n"),
                    chunk_delays_ms=(10.0,),
                ),
                latency_ms=20.0,
                llm=stream_inter.llm,
            )
        ],
    )
    issues = mismatched_cass.validate()
    assert any("chunk_delays_ms" in issue for issue in issues)


# ---------------------------------------------------------------------------
# 2. Live SSE Recording (sync & async httpx, requests, aiohttp) + TPS math
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_sse_recording_captures_ttft_itl_and_tps_across_adapters(
    tmp_path: Path,
) -> None:
    sse_chunks_bytes = [
        (
            0.015,
            b'data: {"id":"1","model":"gpt-4o-mini",'
            b'"choices":[{"delta":{"content":"Hello "}}]}\n\n',
        ),
        (
            0.010,
            b'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"world!"}}],'
            b'"usage":{"prompt_tokens":10,"completion_tokens":20}}\n\n',
        ),
        (0.005, b"data: [DONE]\n\n"),
    ]

    # 1. Sync httpx SSE + JSON recording
    sync_path = tmp_path / "sync_prof.tape.json"

    def _sync_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_DelayedSyncSSEStream(sse_chunks_bytes),
            )
        time.sleep(0.01)
        return httpx.Response(
            200,
            json={
                "id": "j1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "done"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 16},
            },
        )

    with tape(sync_path, mode=TapeMode.RECORD) as sync_sess:
        with httpx.Client(transport=httpx.MockTransport(_sync_handler)) as client:
            with client.stream(
                "POST", "https://api.openai.com/v1/chat/sse", json={"stream": True}
            ) as s_resp:
                _ = s_resp.read()
            client.post("https://api.openai.com/v1/chat/completions", json={"stream": False})

        assert sync_sess.avg_ttft_ms is not None and sync_sess.avg_ttft_ms >= 10.0
        assert sync_sess.avg_tokens_per_second is not None and sync_sess.avg_tokens_per_second > 0.0
        assert sync_sess.p95_latency_ms is not None and sync_sess.p95_latency_ms > 0.0

    saved_sync = Cassette.load(sync_path)
    assert saved_sync.validate() == []
    sse_i, json_i = saved_sync.interactions
    assert sse_i.response.stream_chunks is not None
    assert sse_i.response.chunk_delays_ms is not None
    assert len(sse_i.response.chunk_delays_ms) == len(sse_i.response.stream_chunks) == 3
    assert sse_i.response.chunk_delays_ms[0] >= 10.0
    assert sse_i.llm.ttft_ms is not None and sse_i.llm.ttft_ms >= 10.0
    assert sse_i.llm.tokens_per_second is not None and sse_i.llm.tokens_per_second > 0.0
    # Non-streamed JSON call has ttft_ms=None and positive tokens_per_second
    assert json_i.llm.ttft_ms is None
    assert json_i.llm.tokens_per_second is not None and json_i.llm.tokens_per_second > 0.0

    # 2. Async httpx SSE recording
    async_path = tmp_path / "async_prof.tape.json.gz"

    async def _async_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_DelayedAsyncSSEStream(sse_chunks_bytes),
        )

    async with tape(async_path, mode=TapeMode.RECORD) as async_sess:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_async_handler)) as aclient:
            async with aclient.stream(
                "POST", "https://api.openai.com/v1/chat/sse", json={"stream": True}
            ) as aresp:
                await aresp.aread()
        assert async_sess.avg_ttft_ms is not None and async_sess.avg_ttft_ms >= 10.0
        assert (
            async_sess.avg_tokens_per_second is not None and async_sess.avg_tokens_per_second > 0.0
        )

    saved_async = Cassette.load(async_path)
    assert saved_async.validate() == []
    a0 = saved_async.interactions[0]
    assert a0.response.chunk_delays_ms is not None and len(a0.response.chunk_delays_ms) == 3
    assert a0.llm.ttft_ms is not None and a0.llm.ttft_ms >= 10.0
    assert a0.llm.tokens_per_second is not None and a0.llm.tokens_per_second > 0.0

    # 3. requests adapter streaming SSE recording
    class _ReqSSEAdapter(requests.adapters.BaseAdapter):
        def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
            del kwargs
            resp = requests.Response()
            resp.status_code = 200
            resp.reason = "OK"
            resp.url = str(request.url)
            resp.request = request
            resp.encoding = "utf-8"
            resp.headers = requests.structures.CaseInsensitiveDict(
                {"Content-Type": "text/event-stream"}
            )
            resp.raw = _ReplayRequestsRaw(
                tuple(b for _, b in sse_chunks_bytes), chunk_delay_s=0.005
            )
            resp._content = False
            resp._content_consumed = False
            return resp

        def close(self) -> None:
            pass

    req_path = tmp_path / "req_prof.tape.json"
    rs = requests.Session()
    rs.mount("https://", _ReqSSEAdapter())
    with tape(req_path, mode=TapeMode.RECORD):
        with rs.post("https://api.openai.com/v1/chat/sse", json={"s": 1}, stream=True) as r:
            for _ in r.iter_content(chunk_size=None):
                pass
    req_cass = Cassette.load(req_path)
    assert req_cass.validate() == []
    assert req_cass.interactions[0].response.chunk_delays_ms is not None
    assert req_cass.interactions[0].llm.ttft_ms is not None

    # 4. aiohttp adapter streaming SSE recording
    async def _aio_sse(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for delay_s, chunk_b in sse_chunks_bytes:
            await asyncio.sleep(delay_s)
            await resp.write(chunk_b)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/sse", _aio_sse)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        aio_path = tmp_path / "aio_prof.tape.json"
        async with tape(aio_path, mode=TapeMode.RECORD):
            async with aiohttp.ClientSession(base_url=f"http://127.0.0.1:{port}") as aio_client:
                async with aio_client.post("/v1/chat/sse", json={"s": 1}) as aio_resp:
                    await aio_resp.read()
        aio_cass = Cassette.load(aio_path)
        assert aio_cass.validate() == []
        assert aio_cass.interactions[0].response.chunk_delays_ms is not None
        assert aio_cass.interactions[0].llm.ttft_ms is not None
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------
# 3. Paced SSE Replay (monkeypatched sleep for deterministic fast tests)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_paced_sse_replay_sync_and_async_with_monkeypatched_sleep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cassette_path = tmp_path / "paced.tape.json"
    url = "https://api.openai.com/v1/chat/completions"
    Cassette(
        path=cassette_path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=url,
                    headers={"content-type": "application/json"},
                    body={"model": "gpt-4o-mini", "stream": True},
                    fingerprint="",  # recomputed on replay load
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=(
                        'data: {"choices":[{"delta":{"content":"A"}}]}\n\n',
                        'data: {"choices":[{"delta":{"content":"B"}}]}\n\n',
                        "data: [DONE]\n\n",
                    ),
                    chunk_delays_ms=(120.0, 40.0, 10.0),
                ),
                latency_ms=170.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    usage=Usage(input_tokens=5, output_tokens=2),
                    text="AB",
                    is_stream=True,
                    ttft_ms=120.0,
                    tokens_per_second=40.0,
                ),
            )
        ],
    ).save()

    sync_sleeps: list[float] = []
    monkeypatch.setattr("rhinotape.session.time.sleep", lambda s: sync_sleeps.append(s))

    # latency_scale = 0.5 -> per-chunk sleeps [0.06, 0.02, 0.005], NOT a single upfront sleep!
    with TapeSession(
        cassette_path, mode=TapeMode.REPLAY, replay_latency_scale=0.5, allow_playback_repeats=True
    ):
        with httpx.Client() as client:
            with client.stream("POST", url, json={"model": "gpt-4o-mini", "stream": True}) as resp:
                # Before iterating chunks, zero upfront sleep must have occurred!
                assert sync_sleeps == []
                seen_chunks = list(resp.iter_text())
                assert len(seen_chunks) == 3
    assert sync_sleeps == pytest.approx([0.06, 0.02, 0.005])

    # latency_scale = 0.0 -> zero sleep
    sync_sleeps.clear()
    with TapeSession(cassette_path, mode=TapeMode.REPLAY, replay_latency_scale=0.0):
        with httpx.Client() as client:
            with client.stream("POST", url, json={"model": "gpt-4o-mini", "stream": True}) as resp:
                _ = list(resp.iter_text())
    assert sync_sleeps == []

    # Async paced replay with monkeypatched asyncio.sleep
    async_sleeps: list[float] = []

    async def _fake_async_sleep(delay: float) -> None:
        async_sleeps.append(delay)

    monkeypatch.setattr("rhinotape.session.asyncio.sleep", _fake_async_sleep)
    async with TapeSession(cassette_path, mode=TapeMode.REPLAY, replay_latency_scale=0.25):
        async with httpx.AsyncClient() as aclient:
            async with aclient.stream(
                "POST", url, json={"model": "gpt-4o-mini", "stream": True}
            ) as aresp:
                assert async_sleeps == []
                chunks_async = [c async for c in aresp.aiter_text()]
                assert len(chunks_async) == 3
    assert async_sleeps == pytest.approx([0.03, 0.01, 0.0025])


# ---------------------------------------------------------------------------
# 4. SLA Assertions (assert_ttft_under, assert_tps_at_least, assert_p95_latency_under)
# ---------------------------------------------------------------------------


def test_session_sla_assertions_and_properties(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"

    def _mk_call(
        idx: int, *, latency_ms: float, ttft_ms: float | None, tps: float | None
    ) -> Interaction:
        return Interaction(
            request=RecordedRequest(
                method="POST",
                url=url,
                headers={"content-type": "application/json"},
                body={"idx": idx},
                fingerprint=f"fp-{idx}",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={"idx": idx}),
            latency_ms=latency_ms,
            llm=LLMCallSummary(
                provider="openai",
                model="gpt-4o-mini",
                usage=Usage(input_tokens=10, output_tokens=20),
                ttft_ms=ttft_ms,
                tokens_per_second=tps,
            ),
        )

    # Empty session: properties are None and SLA assertions fail with TapeAssertionError
    empty_cass_path = tmp_path / "empty.tape.json"
    Cassette(path=empty_cass_path, interactions=[]).save()
    with TapeSession(empty_cass_path, mode=TapeMode.REPLAY) as empty_sess:
        assert empty_sess.avg_ttft_ms is None
        assert empty_sess.avg_tokens_per_second is None
        assert empty_sess.p95_latency_ms is None
        with pytest.raises(TapeAssertionError, match="ttft_ms"):
            empty_sess.assert_ttft_under(500.0)
        with pytest.raises(TapeAssertionError, match="tokens_per_second"):
            empty_sess.assert_tps_at_least(10.0)
        with pytest.raises(TapeAssertionError, match="p95"):
            empty_sess.assert_p95_latency_under(500.0)

        # Parameter validation rejects bool, negative, NaN, Inf
        for bad in (True, False, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                empty_sess.assert_ttft_under(bad)
            with pytest.raises(ValueError):
                empty_sess.assert_tps_at_least(bad)
            with pytest.raises(ValueError):
                empty_sess.assert_p95_latency_under(bad)

    # Session with interactions lacking ttft_ms / tokens_per_second fails those assertions
    no_metric_path = tmp_path / "no_metrics.tape.json"
    Cassette(
        path=no_metric_path,
        interactions=[_mk_call(0, latency_ms=50.0, ttft_ms=None, tps=None)],
    ).save()
    with TapeSession(no_metric_path, mode=TapeMode.REPLAY) as nm_sess:
        with httpx.Client() as client:
            client.post(url, json={"idx": 0})
        with pytest.raises(TapeAssertionError, match="ttft_ms"):
            nm_sess.assert_ttft_under(100.0)
        with pytest.raises(TapeAssertionError, match="tokens_per_second"):
            nm_sess.assert_tps_at_least(10.0)
        nm_sess.assert_p95_latency_under(50.0)

    # 21 interactions: 20 fast (latency=100ms, ttft=30ms, tps=80) + 1 slow tail
    # p95 across 21 items = sorted[ceil(0.95*21)-1] = sorted[19] = 100.0ms!
    sla_path = tmp_path / "sla.tape.json"
    calls = [_mk_call(i, latency_ms=100.0, ttft_ms=30.0, tps=80.0) for i in range(20)] + [
        _mk_call(20, latency_ms=900.0, ttft_ms=120.0, tps=40.0)
    ]
    Cassette(path=sla_path, interactions=calls).save()

    with TapeSession(sla_path, mode=TapeMode.REPLAY) as sla_sess:
        with httpx.Client() as client:
            for i in range(21):
                client.post(url, json={"idx": i})

        assert sla_sess.p95_latency_ms == pytest.approx(100.0)
        assert sla_sess.avg_ttft_ms == pytest.approx(round((20 * 30.0 + 120.0) / 21, 2))
        assert sla_sess.avg_tokens_per_second == pytest.approx(round((20 * 80.0 + 40.0) / 21, 2))

        # Passing SLAs
        sla_sess.assert_ttft_under(120.0)
        sla_sess.assert_tps_at_least(40.0)
        sla_sess.assert_p95_latency_under(100.0)

        # Failing SLAs
        with pytest.raises(TapeAssertionError, match="TTFT"):
            sla_sess.assert_ttft_under(100.0)
        with pytest.raises(TapeAssertionError, match="tok/s"):
            sla_sess.assert_tps_at_least(50.0)
        with pytest.raises(TapeAssertionError, match="p95"):
            sla_sess.assert_p95_latency_under(99.0)


# ---------------------------------------------------------------------------
# 5. CLI inspect, stats, compare & HTML report with TTFT and tok/s
# ---------------------------------------------------------------------------


def test_cli_inspect_stats_compare_and_html_report_streaming_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_path = tmp_path / "base" / "chat.tape.json"
    cand_path = tmp_path / "cand" / "chat.tape.json"

    def _build_stream_cassette(
        path: Path, *, model: str, ttft: float, tps: float, latency: float
    ) -> Cassette:
        cass = Cassette(
            path=path,
            interactions=[
                Interaction(
                    request=RecordedRequest(
                        method="POST",
                        url="https://api.openai.com/v1/chat/completions",
                        headers={"content-type": "application/json"},
                        body={"model": model, "stream": True},
                        fingerprint="fp-chat",
                    ),
                    response=RecordedResponse(
                        status_code=200,
                        headers={"content-type": "text/event-stream"},
                        body=None,
                        body_encoding="stream",
                        stream_chunks=('data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',),
                        chunk_delays_ms=(ttft,),
                    ),
                    latency_ms=latency,
                    llm=LLMCallSummary(
                        provider="openai",
                        model=model,
                        usage=Usage(input_tokens=20, output_tokens=40),
                        estimated_cost_usd=0.0005,
                        text="ok",
                        is_stream=True,
                        ttft_ms=ttft,
                        tokens_per_second=tps,
                    ),
                )
            ],
        )
        cass.save()
        return cass

    base_cass = _build_stream_cassette(
        base_path, model="gpt-4o", ttft=180.0, tps=55.5, latency=900.0
    )
    cand_cass = _build_stream_cassette(
        cand_path, model="gpt-4o-mini", ttft=65.0, tps=140.0, latency=350.0
    )

    # 1. CLI inspect (text & JSON)
    assert cli_main(["inspect", str(base_path)]) == 0
    inspect_txt = capsys.readouterr().out
    assert "180.0" in inspect_txt
    assert "55.5" in inspect_txt

    assert cli_main(["inspect", str(base_path), "--json"]) == 0
    inspect_json = json.loads(capsys.readouterr().out)
    assert inspect_json["avg_ttft_ms"] == pytest.approx(180.0)
    assert inspect_json["avg_tokens_per_second"] == pytest.approx(55.5)
    assert inspect_json["interactions"][0]["ttft_ms"] == pytest.approx(180.0)
    assert inspect_json["interactions"][0]["tokens_per_second"] == pytest.approx(55.5)

    # 2. CLI stats (text & JSON)
    assert cli_main(["stats", str(base_path), "--json"]) == 0
    stats_json = json.loads(capsys.readouterr().out)
    assert stats_json["models"][0]["avg_ttft_ms"] == pytest.approx(180.0)
    assert stats_json["models"][0]["avg_tokens_per_second"] == pytest.approx(55.5)
    assert stats_json["totals"]["avg_ttft_ms"] == pytest.approx(180.0)
    assert stats_json["totals"]["avg_tokens_per_second"] == pytest.approx(55.5)

    assert cli_main(["stats", str(base_path)]) == 0
    stats_txt = capsys.readouterr().out
    assert "180.0" in stats_txt
    assert "55.5" in stats_txt

    # 3. MigrationReport & CLI compare (to_dict, text, markdown)
    report = compare_cassettes(base_path, cand_path)
    assert report.baseline_avg_ttft_ms == pytest.approx(180.0)
    assert report.candidate_avg_ttft_ms == pytest.approx(65.0)
    assert report.baseline_avg_tokens_per_second == pytest.approx(55.5)
    assert report.candidate_avg_tokens_per_second == pytest.approx(140.0)

    rep_dict = report.to_dict()
    assert rep_dict["baseline_avg_ttft_ms"] == pytest.approx(180.0)
    assert rep_dict["candidate_avg_ttft_ms"] == pytest.approx(65.0)
    assert rep_dict["baseline_avg_tokens_per_second"] == pytest.approx(55.5)
    assert rep_dict["candidate_avg_tokens_per_second"] == pytest.approx(140.0)

    cmp_txt = render_compare_text(report)
    assert "TTFT" in cmp_txt and "180.0" in cmp_txt and "65.0" in cmp_txt
    assert "55.5" in cmp_txt and "140.0" in cmp_txt

    cmp_md = render_compare_markdown(report)
    assert "TTFT" in cmp_md and "180.0ms" in cmp_md and "65.0ms" in cmp_md
    assert "55.5" in cmp_md and "140.0" in cmp_md

    # 4. render_html_report badges
    html_out = render_html_report([base_cass, cand_cass])
    assert "TTFT 180.0ms" in html_out
    assert "55.5 tok/s" in html_out
    assert "TTFT 65.0ms" in html_out
    assert "140.0 tok/s" in html_out


# ---------------------------------------------------------------------------
# 6. Adversarial Regression Tests: Validation, Chaos, Noise TTFT, Adapters & XSS
# ---------------------------------------------------------------------------


def test_adversarial_models_validation_chaos_redact_and_reparse(tmp_path: Path) -> None:
    # RecordedResponse.from_dict rejects chunk_delays_ms without stream_chunks or length mismatch
    with pytest.raises(ValueError, match="stream_chunks"):
        RecordedResponse.from_dict({"status_code": 200, "body": {"ok": 1}, "chunk_delays_ms": [5]})
    with pytest.raises(ValueError, match="length"):
        RecordedResponse.from_dict(
            {
                "status_code": 200,
                "body": None,
                "body_encoding": "stream",
                "stream_chunks": ["a\n\n", "b\n\n"],
                "chunk_delays_ms": [5.0],
            }
        )

    for bad_resp in (
        {"status_code": 200, "body": {"ok": 1}, "chunk_delays_ms": [5.0]},
        {
            "status_code": 200,
            "body_encoding": "stream",
            "stream_chunks": ["a\n\n", "b\n\n"],
            "chunk_delays_ms": [5.0],
        },
    ):
        with pytest.raises(CorruptCassetteError):
            Cassette.from_json(
                json.dumps(
                    {
                        "schema_version": 2,
                        "interactions": [
                            {
                                "request": {
                                    "method": "POST",
                                    "url": "https://api.openai.com/v1/chat/completions",
                                    "fingerprint": "fp1",
                                },
                                "response": bad_resp,
                            }
                        ],
                    }
                )
            )

    # Cassette.validate() catches non-stream chunk_delays_ms and non-finite/negative metrics
    bad_cass = Cassette(
        path=tmp_path / "bad_in_mem.tape.json",
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://api.openai.com/v1/chat/completions",
                    headers={},
                    body={},
                    fingerprint="fp-bad",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={},
                    body={"ok": True},
                    stream_chunks=None,
                    chunk_delays_ms=(-1.0, float("nan")),
                ),
                latency_ms=float("inf"),
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    ttft_ms=-2.0,
                    tokens_per_second=float("nan"),
                ),
            )
        ],
    )
    issues = bad_cass.validate()
    assert any("without stream_chunks" in msg for msg in issues)
    assert any("chunk_delays_ms[0] is invalid" in msg for msg in issues)
    assert any("chunk_delays_ms[1] is invalid" in msg for msg in issues)
    assert any("latency_ms is invalid" in msg for msg in issues)
    assert any("ttft_ms is invalid" in msg for msg in issues)
    assert any("tokens_per_second is invalid" in msg for msg in issues)

    # chaos.truncate_stream & replace_response preserve chunk_delays_ms invariant and recompute TTFT
    stream_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={"content-type": "application/json"},
            body={"model": "gpt-4o-mini", "stream": True},
            fingerprint="fp-chaos",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=(
                ": keepalive\n\n",
                'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"Hi "}}],'
                '"usage":{"prompt_tokens":4,"completion_tokens":4}}\n\n',
                'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"there"}}],'
                '"usage":{"prompt_tokens":4,"completion_tokens":10}}\n\n',
                "data: [DONE]\n\n",
            ),
            chunk_delays_ms=(5.0, 80.0, 25.0, 5.0),
        ),
        latency_ms=115.0,
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o-mini",
            usage=Usage(input_tokens=4, output_tokens=10),
            text="Hi there",
            is_stream=True,
            ttft_ms=85.0,
            tokens_per_second=333.33,
        ),
    )

    t2 = truncate_stream(2)(stream_inter, 0)
    assert t2 is not None
    assert t2.response.stream_chunks is not None and len(t2.response.stream_chunks) == 2
    assert t2.response.chunk_delays_ms == (5.0, 80.0)
    assert Cassette(path=tmp_path / "t2.tape.json", interactions=[t2]).validate() == []
    assert t2.llm.ttft_ms == pytest.approx(85.0)
    assert t2.llm.tokens_per_second == pytest.approx(round(4 / 0.03, 2))

    t1 = truncate_stream(1)(stream_inter, 0)
    assert t1 is not None
    assert t1.response.chunk_delays_ms == (5.0,)
    assert Cassette(path=tmp_path / "t1.tape.json", interactions=[t1]).validate() == []
    assert t1.llm.ttft_ms is None
    assert t1.llm.tokens_per_second is None

    t0 = truncate_stream(0)(stream_inter, 0)
    assert t0 is not None
    assert t0.response.stream_chunks == ()
    assert t0.response.chunk_delays_ms == ()
    assert Cassette(path=tmp_path / "t0.tape.json", interactions=[t0]).validate() == []
    assert t0.llm.ttft_ms is None

    failed = fail_nth(0, status_code=503)(stream_inter, 0)
    assert failed is not None
    assert failed.response.stream_chunks is None
    assert failed.response.chunk_delays_ms is None
    assert failed.llm.ttft_ms is None
    assert Cassette(path=tmp_path / "failed.tape.json", interactions=[failed]).validate() == []

    replaced = replace_response(stream_inter, status_code=500, body={"error": "boom"})
    assert replaced.response.stream_chunks is None
    assert replaced.response.chunk_delays_ms is None
    assert replaced.llm.ttft_ms is None

    zero_lat_inter = Interaction(
        request=stream_inter.request,
        response=RecordedResponse(status_code=200, headers={}, body={"ok": True}),
        latency_ms=0.0,
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o-mini",
            usage=Usage(input_tokens=5, output_tokens=20),
            ttft_ms=None,
            tokens_per_second=None,
        ),
    )
    delayed = inject_latency(200.0)(zero_lat_inter, 0)
    assert delayed is not None
    assert delayed.latency_ms == pytest.approx(200.0)
    assert delayed.llm.tokens_per_second == pytest.approx(100.0)

    # CLI redact preserves chunk_delays_ms, ttft_ms, and tokens_per_second
    redact_path = tmp_path / "redact_prof.tape.json"
    Cassette(
        path=redact_path,
        interactions=[
            Interaction(
                request=stream_inter.request,
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=(
                        'data: {"id":"1","model":"gpt-4o-mini",'
                        '"choices":[{"delta":{"content":"Email alice@example.com"}}]}\n\n',
                        "data: [DONE]\n\n",
                    ),
                    chunk_delays_ms=(30.0, 10.0),
                ),
                latency_ms=40.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    usage=Usage(input_tokens=4, output_tokens=5),
                    text="Email alice@example.com",
                    is_stream=True,
                    ttft_ms=30.0,
                    tokens_per_second=500.0,
                ),
            )
        ],
    ).save()
    assert cli_main(["redact", str(redact_path), "--pii"]) == 0
    redacted_cass = Cassette.load(redact_path)
    assert redacted_cass.validate() == []
    r_inter = redacted_cass.interactions[0]
    assert r_inter.response.stream_chunks is not None
    assert "alice@example.com" not in "".join(r_inter.response.stream_chunks)
    assert "alice@example.com" not in r_inter.llm.text
    assert r_inter.response.chunk_delays_ms == (30.0, 10.0)
    assert r_inter.llm.ttft_ms == pytest.approx(30.0)
    assert r_inter.llm.tokens_per_second == pytest.approx(500.0)

    # CLI reparse computes missing ttft_ms and tokens_per_second when usage/delays exist
    reparse_path = tmp_path / "reparse_prof.tape.json"
    Cassette(
        path=reparse_path,
        interactions=[
            Interaction(
                request=stream_inter.request,
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=(
                        ": keepalive\n\n",
                        'data: {"id":"1","model":"gpt-4o-mini",'
                        '"choices":[{"delta":{"content":"Done"}}],'
                        '"usage":{"prompt_tokens":10,"completion_tokens":50}}\n\n',
                        "data: [DONE]\n\n",
                    ),
                    chunk_delays_ms=(10.0, 40.0, 200.0),
                ),
                latency_ms=250.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    usage=Usage(input_tokens=10, output_tokens=50),
                    text="Done",
                    is_stream=True,
                    ttft_ms=None,
                    tokens_per_second=None,
                ),
            )
        ],
    ).save()
    assert cli_main(["reparse", str(reparse_path)]) == 0
    reparsed_cass = Cassette.load(reparse_path)
    assert reparsed_cass.validate() == []
    rp = reparsed_cass.interactions[0]
    assert rp.llm.ttft_ms == pytest.approx(50.0)
    assert rp.llm.tokens_per_second == pytest.approx(250.0)


@pytest.mark.asyncio
async def test_adversarial_sse_noise_keepalive_empty_and_burst_recording(
    tmp_path: Path,
) -> None:
    noisy_sse = [
        (0.001, b": keepalive\n\n"),
        (0.001, b'event: ping\ndata: {"type":"ping"}\n\n'),
        (
            0.001,
            b'data: {"id":"1","model":"gpt-4o-mini",'
            b'"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n',
        ),
        (
            0.035,
            b'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"real"}}],'
            b'"usage":{"prompt_tokens":5,"completion_tokens":10}}\n\n',
        ),
        (0.002, b"data: [DONE]\n\n"),
    ]
    keepalive_only_sse = [
        (0.005, b": keepalive\n\n"),
        (0.005, b"data: [DONE]\n\n"),
    ]
    burst_one_chunk_sse = [
        (
            0.025,
            b'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"burst"}}],'
            b'"usage":{"prompt_tokens":4,"completion_tokens":10}}\n\n',
        )
    ]

    # 1. Sync httpx: noisy, keepalive-only, empty 0-chunk, and 1-chunk burst
    def _sync_edge_handler(req: httpx.Request) -> httpx.Response:
        kind = req.url.path.rsplit("/", 1)[-1]
        mapping: dict[str, list[tuple[float, bytes]]] = {
            "noisy": noisy_sse,
            "keepalive": keepalive_only_sse,
            "empty": [],
            "burst": burst_one_chunk_sse,
        }
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_DelayedSyncSSEStream(mapping[kind]),
        )

    edge_sync_path = tmp_path / "edge_sync.tape.json"
    with tape(edge_sync_path, mode=TapeMode.RECORD):
        with httpx.Client(transport=httpx.MockTransport(_sync_edge_handler)) as client:
            for kind in ("noisy", "keepalive", "empty", "burst"):
                with client.stream("POST", f"https://api.openai.com/v1/{kind}", json={}) as resp:
                    _ = resp.read()

    edge_cass = Cassette.load(edge_sync_path)
    assert edge_cass.validate() == []
    i_noisy, i_keep, i_empty, i_burst = edge_cass.interactions

    # Leading keepalive/ping/role-only chunks must NOT trigger TTFT early
    assert i_noisy.response.chunk_delays_ms is not None
    assert len(i_noisy.response.chunk_delays_ms) == 5
    assert i_noisy.response.chunk_delays_ms[0] < 30.0
    assert i_noisy.llm.ttft_ms is not None and i_noisy.llm.ttft_ms >= 30.0

    # Keepalive-only & 0-chunk streams have ttft_ms=None and tokens_per_second=None
    assert i_keep.response.chunk_delays_ms is not None and len(i_keep.response.chunk_delays_ms) == 2
    assert i_keep.llm.ttft_ms is None
    assert i_keep.llm.tokens_per_second is None

    assert i_empty.response.stream_chunks == ()
    assert i_empty.response.chunk_delays_ms == ()
    assert i_empty.llm.ttft_ms is None
    assert i_empty.llm.tokens_per_second is None

    # 1-chunk burst (latency_ms ~= ttft_ms) avoids ZeroDivisionError and million-tok/s spikes
    assert i_burst.llm.ttft_ms is not None and i_burst.llm.ttft_ms >= 15.0
    assert i_burst.llm.tokens_per_second is not None
    assert 10.0 <= i_burst.llm.tokens_per_second <= 2000.0

    # 2. Async httpx noisy + keepalive-only
    async def _async_edge_handler(req: httpx.Request) -> httpx.Response:
        chunks = noisy_sse if req.url.path.endswith("/noisy") else keepalive_only_sse
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            stream=_DelayedAsyncSSEStream(chunks),
        )

    edge_async_path = tmp_path / "edge_async.tape.json"
    async with tape(edge_async_path, mode=TapeMode.RECORD):
        async with httpx.AsyncClient(transport=httpx.MockTransport(_async_edge_handler)) as aclient:
            for kind in ("noisy", "keepalive"):
                async with aclient.stream(
                    "POST", f"https://api.openai.com/v1/{kind}", json={}
                ) as aresp:
                    await aresp.aread()

    edge_async_cass = Cassette.load(edge_async_path)
    assert edge_async_cass.validate() == []
    assert (
        edge_async_cass.interactions[0].llm.ttft_ms is not None
        and edge_async_cass.interactions[0].llm.ttft_ms >= 30.0
    )
    assert edge_async_cass.interactions[1].llm.ttft_ms is None

    # 3. requests adapter noisy + keepalive-only
    class _DelayedReqRaw:
        def __init__(self, items: list[tuple[float, bytes]]) -> None:
            self._items = items

        def stream(self, amt: int | None = None, decode_content: bool | None = None) -> Any:
            del amt, decode_content
            for delay_s, payload in self._items:
                if delay_s > 0.0:
                    time.sleep(delay_s)
                yield payload

        def close(self) -> None:
            pass

    class _EdgeReqAdapter(requests.adapters.BaseAdapter):
        def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:
            del kwargs
            resp = requests.Response()
            resp.status_code = 200
            resp.reason = "OK"
            resp.url = str(request.url)
            resp.request = request
            resp.encoding = "utf-8"
            resp.headers = requests.structures.CaseInsensitiveDict(
                {"Content-Type": "text/event-stream"}
            )
            items = noisy_sse if str(request.url).endswith("/noisy") else keepalive_only_sse
            resp.raw = _DelayedReqRaw(items)  # type: ignore[assignment]
            resp._content = False
            resp._content_consumed = False
            return resp

        def close(self) -> None:
            pass

    edge_req_path = tmp_path / "edge_req.tape.json"
    rs = requests.Session()
    rs.mount("https://", _EdgeReqAdapter())
    with tape(edge_req_path, mode=TapeMode.RECORD):
        for kind in ("noisy", "keepalive"):
            with rs.post(f"https://api.openai.com/v1/{kind}", json={}, stream=True) as r:
                for _ in r.iter_content(chunk_size=None):
                    pass

    edge_req_cass = Cassette.load(edge_req_path)
    assert edge_req_cass.validate() == []
    assert (
        edge_req_cass.interactions[0].llm.ttft_ms is not None
        and edge_req_cass.interactions[0].llm.ttft_ms >= 30.0
    )
    assert edge_req_cass.interactions[1].llm.ttft_ms is None

    # 4. aiohttp adapter noisy + keepalive-only
    async def _aio_edge(request: web.Request) -> web.StreamResponse:
        items = noisy_sse if request.path.endswith("/noisy") else keepalive_only_sse
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for delay_s, chunk_b in items:
            await asyncio.sleep(delay_s)
            await resp.write(chunk_b)
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/{kind}", _aio_edge)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        edge_aio_path = tmp_path / "edge_aio.tape.json"
        async with tape(edge_aio_path, mode=TapeMode.RECORD):
            async with aiohttp.ClientSession(base_url=f"http://127.0.0.1:{port}") as aio_client:
                for kind in ("noisy", "keepalive"):
                    async with aio_client.post(f"/v1/{kind}", json={}) as aio_resp:
                        await aio_resp.read()
        edge_aio_cass = Cassette.load(edge_aio_path)
        assert edge_aio_cass.validate() == []
        assert (
            edge_aio_cass.interactions[0].llm.ttft_ms is not None
            and edge_aio_cass.interactions[0].llm.ttft_ms >= 30.0
        )
        assert edge_aio_cass.interactions[1].llm.ttft_ms is None
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_adversarial_paced_replay_requests_aiohttp_and_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    replay_path = tmp_path / "adapter_paced.tape.json"
    Cassette(
        path=replay_path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=url,
                    headers={"content-type": "application/json"},
                    body={"case": "paced"},
                    fingerprint="",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=("data: one\n\n", "data: [DONE]\n\n"),
                    chunk_delays_ms=(100.0, 40.0),
                ),
                latency_ms=140.0,
            ),
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=url,
                    headers={"content-type": "application/json"},
                    body={"case": "legacy"},
                    fingerprint="",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=("data: one\n\n", "data: [DONE]\n\n"),
                    chunk_delays_ms=None,
                ),
                latency_ms=100.0,
            ),
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=url,
                    headers={"content-type": "application/json"},
                    body={"case": "empty_stream"},
                    fingerprint="",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=(),
                    chunk_delays_ms=(),
                ),
                latency_ms=80.0,
            ),
        ],
    ).save()

    # 1. requests paced SSE replay, legacy uniform fallback, 0-chunk fallback, and stream=False
    req_sleeps: list[float] = []
    monkeypatch.setattr("rhinotape.requests_adapter.time.sleep", lambda s: req_sleeps.append(s))

    with TapeSession(
        replay_path, mode=TapeMode.REPLAY, replay_latency_scale=0.5, allow_playback_repeats=True
    ):
        rs = requests.Session()
        with rs.post(url, json={"case": "paced"}, stream=True) as r1:
            assert req_sleeps == []
            chunks_1 = list(r1.iter_content(chunk_size=None))
            assert len(chunks_1) == 2
        assert req_sleeps == pytest.approx([0.05, 0.02])

        req_sleeps.clear()
        r_nonstream = rs.post(url, json={"case": "paced"}, stream=False)
        assert r_nonstream.text == "data: one\n\ndata: [DONE]\n\n"
        assert req_sleeps == pytest.approx([0.07])

        req_sleeps.clear()
        with rs.post(url, json={"case": "legacy"}, stream=True) as r2:
            assert req_sleeps == []
            _ = list(r2.iter_content(chunk_size=None))
        assert req_sleeps == pytest.approx([0.025, 0.025])

        req_sleeps.clear()
        with rs.post(url, json={"case": "empty_stream"}, stream=True) as r3:
            _ = list(r3.iter_content(chunk_size=None))
        assert req_sleeps == pytest.approx([0.04])

    # 2. httpx non-streaming post() on streamed cassette sleeps once upfront (no double sleep)
    httpx_sleeps: list[float] = []
    monkeypatch.setattr("rhinotape.session.time.sleep", lambda s: httpx_sleeps.append(s))
    with TapeSession(
        replay_path, mode=TapeMode.REPLAY, replay_latency_scale=0.5, allow_playback_repeats=True
    ):
        with httpx.Client() as client:
            res = client.post(url, json={"case": "paced"})
            assert res.text == "data: one\n\ndata: [DONE]\n\n"
            assert httpx_sleeps == pytest.approx([0.07])
            httpx_sleeps.clear()
            with client.stream("POST", url, json={"case": "empty_stream"}) as eresp:
                _ = list(eresp.iter_text())
            assert httpx_sleeps == pytest.approx([0.04])

    # 3. aiohttp paced SSE replay, legacy uniform fallback, and 0-chunk fallback
    aio_sleeps: list[float] = []

    async def _fake_aio_sleep(delay: float) -> None:
        aio_sleeps.append(delay)

    monkeypatch.setattr("rhinotape.aiohttp_adapter.asyncio.sleep", _fake_aio_sleep)
    async with TapeSession(
        replay_path, mode=TapeMode.REPLAY, replay_latency_scale=0.5, allow_playback_repeats=True
    ):
        async with aiohttp.ClientSession() as aclient:
            async with aclient.post(url, json={"case": "paced"}) as ar1:
                assert aio_sleeps == []
                seen_aio = [c async for c in ar1.content.iter_any()]
                assert len(seen_aio) == 2
            assert aio_sleeps == pytest.approx([0.05, 0.02])

            aio_sleeps.clear()
            async with aclient.post(url, json={"case": "legacy"}) as ar2:
                assert aio_sleeps == []
                _ = [c async for c in ar2.content.iter_any()]
            assert aio_sleeps == pytest.approx([0.025, 0.025])

            aio_sleeps.clear()
            async with aclient.post(url, json={"case": "empty_stream"}) as ar3:
                _ = await ar3.read()
            assert aio_sleeps == pytest.approx([0.04])


def test_adversarial_mixed_session_single_p95_compare_and_xss(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    url = "https://api.openai.com/v1/chat/completions"

    # 1. Mixed session (streamed + non-streamed) & export_summary()
    mixed_path = tmp_path / "mixed.tape.json"
    Cassette(
        path=mixed_path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST", url=url, headers={}, body={"k": 1}, fingerprint=""
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=("data: [DONE]\n\n",),
                    chunk_delays_ms=(40.0,),
                ),
                latency_ms=120.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    usage=Usage(input_tokens=5, output_tokens=18),
                    is_stream=True,
                    ttft_ms=40.0,
                    tokens_per_second=90.0,
                ),
            ),
            Interaction(
                request=RecordedRequest(
                    method="POST", url=url, headers={}, body={"k": 2}, fingerprint=""
                ),
                response=RecordedResponse(status_code=200, headers={}, body={"ok": True}),
                latency_ms=80.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    usage=Usage(input_tokens=5, output_tokens=12),
                    is_stream=False,
                    ttft_ms=None,
                    tokens_per_second=120.0,
                ),
            ),
        ],
    ).save()

    with TapeSession(mixed_path, mode=TapeMode.REPLAY) as mixed_sess:
        with httpx.Client() as client:
            client.post(url, json={"k": 1})
            client.post(url, json={"k": 2})
        assert mixed_sess.avg_ttft_ms == pytest.approx(40.0)
        assert mixed_sess.avg_tokens_per_second == pytest.approx(105.0)
        mixed_sess.assert_ttft_under(45.0)
        mixed_sess.assert_tps_at_least(85.0)
        with pytest.raises(TapeAssertionError, match="tok/s"):
            mixed_sess.assert_tps_at_least(95.0)
        exported = mixed_sess.export_summary()
        assert exported["avg_ttft_ms"] == pytest.approx(40.0)
        assert exported["avg_tokens_per_second"] == pytest.approx(105.0)
        assert exported["p95_latency_ms"] == pytest.approx(120.0)

    # 2. Single-call p95 consistency between TapeSession and CLI stats --json
    single_path = tmp_path / "single.tape.json"
    Cassette(
        path=single_path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST", url=url, headers={}, body={"k": 0}, fingerprint=""
                ),
                response=RecordedResponse(status_code=200, headers={}, body={"ok": True}),
                latency_ms=77.5,
                llm=LLMCallSummary(provider="openai", model="gpt-4o-mini"),
            )
        ],
    ).save()
    with TapeSession(single_path, mode=TapeMode.REPLAY) as single_sess:
        with httpx.Client() as client:
            client.post(url, json={"k": 0})
        assert single_sess.p95_latency_ms == pytest.approx(77.5)

    assert cli_main(["stats", str(single_path), "--json"]) == 0
    single_stats = json.loads(capsys.readouterr().out)
    assert single_stats["models"][0]["p95_latency_ms"] == pytest.approx(77.5)

    # 3. Compare non-streaming (ttft=None) vs streaming (ttft=55.0) + Markdown escaping + XSS
    base_dir = tmp_path / "cmp_base"
    cand_dir = tmp_path / "cmp_cand"
    cmp_stem = "case`1" if os.name == "nt" else "pipe|case`1"
    base_file = base_dir / f"{cmp_stem}.tape.json"
    cand_file = cand_dir / f"{cmp_stem}.tape.json"

    base_c = Cassette(
        path=base_file,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST", url=url, headers={}, body={"q": 1}, fingerprint="fp"
                ),
                response=RecordedResponse(status_code=200, headers={}, body={"ok": True}),
                latency_ms=200.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4|base`x",
                    usage=Usage(input_tokens=10, output_tokens=16),
                    text="hello",
                    is_stream=False,
                    ttft_ms=None,
                    tokens_per_second=80.0,
                ),
            )
        ],
    )
    cand_c = Cassette(
        path=cand_file,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST", url=url, headers={}, body={"q": 1}, fingerprint="fp"
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "text/event-stream"},
                    body=None,
                    body_encoding="stream",
                    stream_chunks=('data: {"choices":[{"delta":{"content":"hello"}}]}\n\n',),
                    chunk_delays_ms=(55.0,),
                ),
                latency_ms=150.0,
                llm=LLMCallSummary(
                    provider="openai",
                    model="<script>alert(1)</script>",
                    usage=Usage(input_tokens=10, output_tokens=20),
                    text="hello <img src=x onerror=alert(2)>",
                    is_stream=True,
                    ttft_ms=55.0,
                    tokens_per_second=150.0,
                ),
            )
        ],
    )
    base_c.save()
    cand_c.save()

    rep = compare_cassettes(base_dir, cand_dir)
    assert rep.baseline_avg_ttft_ms is None
    assert rep.candidate_avg_ttft_ms == pytest.approx(55.0)
    strict_json = json.dumps(rep.to_dict(), allow_nan=False)
    assert json.loads(strict_json)["baseline_avg_ttft_ms"] is None

    txt = render_compare_text(rep)
    assert "n/a -> 55.0ms" in txt

    md = render_compare_markdown(rep)
    assert "| Avg TTFT | — | 55.0ms | — |" in md
    # Verify every GFM table block has consistent unescaped column pipe counts
    table_blocks = [block for block in md.split("\n\n") if block.lstrip().startswith("|")]
    assert len(table_blocks) == 2
    for block in table_blocks:
        pipe_counts = {
            line.count("|") - line.count("\\|")
            for line in block.strip().splitlines()
            if line.startswith("|")
        }
        assert len(pipe_counts) == 1

    html_doc = render_html_report([cand_c], title="Report </title><script>evil()</script>")
    assert "<script>evil()</script>" not in html_doc
    assert "<script>alert(1)</script>" not in html_doc
    assert "onerror=alert(2)>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "TTFT 55.0ms" in html_doc
    assert "150.0 tok/s" in html_doc


def test_single_chunk_burst_stream_ignores_post_chunk_teardown_jitter() -> None:
    """1-chunk burst streams must not divide output_tokens by 1-2ms of stream-close overhead."""
    from rhinotape.session import _with_perf_metrics, replace_response

    burst_chunks = (
        'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"burst"}}],'
        '"usage":{"prompt_tokens":4,"completion_tokens":10}}\n\n',
    )
    base_summary = LLMCallSummary(
        provider="openai",
        model="gpt-4o-mini",
        usage=Usage(input_tokens=4, output_tokens=10),
        text="burst",
        is_stream=True,
    )
    # Exact timing observed on loaded macOS runners: ttft_ms=28.91ms, stream close at 30.72ms
    with_metrics = _with_perf_metrics(
        base_summary,
        latency_ms=30.72,
        ttft_ms=28.91,
        stream_chunks=burst_chunks,
    )
    assert with_metrics.ttft_ms == pytest.approx(28.91)
    assert with_metrics.tokens_per_second == pytest.approx(round(10 / 0.03072, 2))
    assert with_metrics.tokens_per_second < 1000.0

    # Multi-chunk streams still measure post-TTFT decode window (latency_ms - ttft_ms)
    multi_chunks = (
        'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"hel"}}]}\n\n',
        'data: {"id":"1","model":"gpt-4o-mini","choices":[{"delta":{"content":"lo"}}],'
        '"usage":{"prompt_tokens":4,"completion_tokens":10}}\n\n',
        "data: [DONE]\n\n",
    )
    multi_metrics = _with_perf_metrics(
        base_summary,
        latency_ms=128.91,
        ttft_ms=28.91,
        stream_chunks=multi_chunks,
    )
    assert multi_metrics.tokens_per_second == pytest.approx(100.0)

    # replace_response(latency_ms=...) preserves single-chunk burst semantics too
    inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={},
            body={"model": "gpt-4o-mini"},
            fingerprint="fp-burst",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=None,
            body_encoding="stream",
            stream_chunks=burst_chunks,
            chunk_delays_ms=(28.91,),
        ),
        latency_ms=29.11,
        llm=with_metrics,
    )
    updated = replace_response(inter, latency_ms=30.72)
    assert updated.llm.tokens_per_second == pytest.approx(round(10 / 0.03072, 2))

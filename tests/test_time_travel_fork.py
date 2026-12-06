"""Comprehensive tests for Time-Travel & Branching Replay (fork_at / fork_output)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import gzip
import http.server
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import aiohttp
import httpx
import pytest
import requests
from aiohttp import web

from rhinotape import (
    Cassette,
    CassetteBuilder,
    FileCassetteStore,
    Interaction,
    MemoryCassetteStore,
    ModelPrice,
    TapeAssertionError,
    TapeMode,
    TapeNotFoundError,
    TapeReplayServer,
    TapeSession,
    UnmatchedRequestError,
    replace_response,
    tape,
    use_tape,
)
from rhinotape.cli import build_parser
from rhinotape.cli import main as cli_main
from rhinotape.requests_adapter import _ReplayRequestsRaw


def _openai_json(
    content: str,
    *,
    model: str = "gpt-4o-mini",
    prompt_tokens: int = 20,
    completion_tokens: int = 10,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-fork",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class _SyncSSEStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    def __iter__(self) -> Any:
        yield from self._chunks


class _AsyncSSEStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> Any:
        for chunk in self._chunks:
            yield chunk


class _FakeRequestsAdapter(requests.adapters.BaseAdapter):
    def __init__(self, handler: Any) -> None:
        super().__init__()
        self._handler = handler
        self.call_count = 0

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: Any = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> requests.Response:
        del stream, timeout, verify, cert, proxies
        self.call_count += 1
        payload = self._handler(request)
        raw = json.dumps(payload).encode("utf-8")
        resp = requests.Response()
        resp.status_code = 200
        resp.reason = "OK"
        resp.url = str(request.url)
        resp.request = request
        resp.encoding = "utf-8"
        resp.headers = requests.structures.CaseInsensitiveDict({"Content-Type": "application/json"})
        resp.raw = _ReplayRequestsRaw((raw,))
        resp._content = raw
        resp._content_consumed = True
        return resp

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# 1. Cassette.fork unit & validation tests
# ---------------------------------------------------------------------------


def test_cassette_fork_deep_copies_and_validates_bounds(tmp_path: Path) -> None:
    src_path = tmp_path / "source.tape.json"
    source = (
        CassetteBuilder(src_path, metadata={"suite": "core", "tags": ["v1"]})
        .add_openai_chat("turn-1", reply="ans-1")
        .add_openai_chat("turn-2", reply="ans-2")
        .add_openai_chat("turn-3", reply="ans-3")
        .build()
    )
    source.save()

    # Fork at 0, mid (2), and end (3)
    f0 = source.fork(0, output_path=tmp_path / "fork0.tape.json")
    assert f0.path == tmp_path / "fork0.tape.json"
    assert len(f0.interactions) == 0
    assert f0.metadata["suite"] == "core"
    assert f0.metadata["forked_from"] == {"source": str(src_path), "fork_at": 0}

    f2 = source.fork(2, output_path=tmp_path / "fork2.tape.json")
    assert len(f2.interactions) == 2
    assert [i.llm.text for i in f2.interactions] == ["ans-1", "ans-2"]
    assert f2.metadata["forked_from"] == {"source": str(src_path), "fork_at": 2}

    f3 = source.fork(3, output_path=tmp_path / "fork3.tape.json")
    assert len(f3.interactions) == 3

    # Deep copy check: mutating nested dict/list in forked cassette never mutates source
    f2.metadata["tags"].append("mutated")
    f2.interactions[0].request.body["messages"].append({"role": "user", "content": "mutated"})
    assert source.metadata["tags"] == ["v1"]
    assert "forked_from" not in source.metadata
    assert len(source.interactions[0].request.body["messages"]) == 1

    # Validation errors
    for bad in (-1, 4, True, False, 1.5, "1"):
        with pytest.raises(ValueError):
            source.fork(bad, output_path=tmp_path / "bad.tape.json")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. TapeSession validation error cases
# ---------------------------------------------------------------------------


def test_tape_session_fork_validation_errors(tmp_path: Path) -> None:
    src_path = tmp_path / "src.tape.json"
    CassetteBuilder(src_path).add_openai_chat("p1", reply="r1").save()

    # fork_output without fork_at
    with pytest.raises(ValueError, match="fork_at"):
        TapeSession(src_path, mode=TapeMode.NEW_EPISODES, fork_output=tmp_path / "out.tape.json")

    # Non-int / bool / negative fork_at
    for bad in (True, False, -1, 1.2, "0"):
        with pytest.raises(ValueError):
            TapeSession(src_path, mode=TapeMode.RECORD, fork_at=bad)  # type: ignore[arg-type]

    # Disallowed modes: REPLAY and NONE
    for bad_mode in (TapeMode.REPLAY, "replay", TapeMode.NONE, "none"):
        with pytest.raises(ValueError, match="mode"):
            TapeSession(src_path, mode=bad_mode, fork_at=0)

    # Missing source cassette on __enter__ (filesystem and store)
    missing_sess = TapeSession(tmp_path / "missing.tape.json", mode=TapeMode.RECORD, fork_at=0)
    with pytest.raises(TapeNotFoundError):
        with missing_sess:
            pass

    empty_store = MemoryCassetteStore()
    with pytest.raises(TapeNotFoundError):
        with TapeSession("missing.tape.json", mode=TapeMode.ONCE, store=empty_store, fork_at=0):
            pass

    # fork_at > len(source.interactions) on __enter__
    out_of_range = TapeSession(src_path, mode=TapeMode.ONCE, fork_at=2)
    with pytest.raises(ValueError, match="fork_at"):
        with out_of_range:
            pass
    # Session cleanly reset to inactive so it is not stuck locked
    assert out_of_range._active is False


# ---------------------------------------------------------------------------
# 3. Sync httpx JSON + SSE streaming across fork_at = 0, mid, and end
# ---------------------------------------------------------------------------


def test_sync_httpx_fork_zero_mid_and_end_json_and_sse(tmp_path: Path) -> None:
    source_path = tmp_path / "agent_base.tape.json"
    url_json = "https://api.openai.com/v1/chat/completions"
    url_sse = "https://api.openai.com/v1/chat/sse"

    rec_calls = 0

    def _initial_upstream(req: httpx.Request) -> httpx.Response:
        nonlocal rec_calls
        rec_calls += 1
        body = json.loads(req.content.decode("utf-8"))
        turn = body["turn"]
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_SyncSSEStream(
                    [
                        b'data: {"id":"1","model":"gpt-4o-mini","choices":'
                        b'[{"delta":{"content":"stream-"}}]}\n\n',
                        f'data: {{"id":"1","model":"gpt-4o-mini","choices":'
                        f'[{{"delta":{{"content":"turn-{turn}"}}}}],'
                        f'"usage":{{"prompt_tokens":10,"completion_tokens":5}}}}\n\n'.encode(),
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        return httpx.Response(200, json=_openai_json(f"orig-turn-{turn}"))

    with tape(source_path, mode=TapeMode.RECORD, metadata={"origin": "v1"}):
        with httpx.Client(transport=httpx.MockTransport(_initial_upstream)) as client:
            client.post(url_json, json={"turn": 1})
            with client.stream("POST", url_sse, json={"turn": 2, "stream": True}) as s_resp:
                _ = s_resp.read()
            client.post(url_json, json={"turn": 3})

    assert rec_calls == 3
    orig_bytes = source_path.read_bytes()

    # --- Mid-stream fork (fork_at=2) to fork_output ---
    live_calls = 0

    def _branch_upstream(req: httpx.Request) -> httpx.Response:
        nonlocal live_calls
        live_calls += 1
        body = json.loads(req.content.decode("utf-8"))
        turn = body["turn"]
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_SyncSSEStream(
                    [
                        b'data: {"id":"b","model":"gpt-4o-mini","choices":'
                        b'[{"delta":{"content":"branched-sse-"}}]}\n\n',
                        f'data: {{"id":"b","model":"gpt-4o-mini","choices":'
                        f'[{{"delta":{{"content":"{turn} bob@example.com"}}}}],'
                        f'"usage":{{"prompt_tokens":12,"completion_tokens":6}}}}\n\n'.encode(),
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        return httpx.Response(200, json=_openai_json(f"branched-turn-{turn} alice@example.com"))

    branch_mid = tmp_path / "branch_mid.tape.json"
    with tape(
        source_path,
        mode=TapeMode.ONCE,
        fork_at=2,
        fork_output=branch_mid,
        redact_pii=True,
        metadata={"experiment": "alt-prompt"},
    ) as sess:
        assert sess.is_forked is True
        assert sess.fork_reached is False
        assert sess.fork_prefix_count == 0
        assert sess.fork_live_count == 0

        with httpx.Client(transport=httpx.MockTransport(_branch_upstream)) as client:
            # Call 1 (JSON): offline prefix
            r1 = client.post(url_json, json={"turn": 1})
            assert r1.json()["choices"][0]["message"]["content"] == "orig-turn-1"
            assert live_calls == 0
            assert sess.fork_prefix_count == 1
            assert sess.fork_reached is False

            # Call 2 (SSE): offline prefix -> reaches fork_at=2!
            with client.stream("POST", url_sse, json={"turn": 2, "stream": True}) as r2:
                streamed_text = r2.read().decode("utf-8")
            assert "turn-2" in streamed_text
            assert live_calls == 0
            assert sess.fork_prefix_count == 2
            assert sess.fork_reached is True
            assert sess.fork_live_count == 0

            # Call 3 (divergent JSON): hits live upstream & scrubs PII!
            r3 = client.post(
                url_json,
                headers={"Authorization": "Bearer sk-secret-live-key-12345"},
                json={"turn": "3-new"},
            )
            assert "branched-turn-3-new" in r3.json()["choices"][0]["message"]["content"]
            assert live_calls == 1
            assert sess.fork_live_count == 1

            # Call 4 (live SSE stream): hits live upstream & scrubs PII in stream!
            with client.stream("POST", url_sse, json={"turn": "4-sse", "stream": True}) as r4:
                _ = r4.read()
            assert live_calls == 2
            assert sess.fork_live_count == 2

        sess.assert_call_count(4)

    # Source cassette MUST remain byte-for-byte untouched
    assert source_path.read_bytes() == orig_bytes

    # Inspect saved branch cassette and replay all 4 calls completely offline
    loaded_mid = Cassette.load(branch_mid)
    assert len(loaded_mid.interactions) == 4
    assert loaded_mid.metadata["origin"] == "v1"
    assert loaded_mid.metadata["experiment"] == "alt-prompt"
    assert loaded_mid.metadata["forked_from"] == {"source": str(source_path), "fork_at": 2}
    assert loaded_mid.interactions[2].request.headers["authorization"] == "[REDACTED]"
    assert "alice@example.com" not in loaded_mid.interactions[2].llm.text
    assert "bob@example.com" not in "".join(loaded_mid.interactions[3].response.stream_chunks or ())

    with TapeSession(branch_mid, mode=TapeMode.REPLAY) as replay_sess:
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda r: (_ for _ in ()).throw(AssertionError("unexpected network"))
            )
        ) as client:
            assert (
                client.post(url_json, json={"turn": 1}).json()["choices"][0]["message"]["content"]
                == "orig-turn-1"
            )
            with client.stream("POST", url_sse, json={"turn": 2, "stream": True}) as s2:
                assert "turn-2" in s2.read().decode("utf-8")
            assert (
                "[REDACTED]"
                in (
                    client.post(url_json, json={"turn": "3-new"}).json()["choices"][0]["message"][
                        "content"
                    ]
                )
            )
            with client.stream("POST", url_sse, json={"turn": "4-sse", "stream": True}) as s4:
                assert "[REDACTED]" in s4.read().decode("utf-8")
        replay_sess.assert_call_count(4)
        replay_sess.assert_no_unused_interactions()

    # --- fork_at = 0 (immediate live recording) ---
    branch_zero = tmp_path / "branch_zero.tape.json"
    live_calls = 0
    with TapeSession(
        source_path, mode=TapeMode.RECORD, fork_at=0, fork_output=branch_zero
    ) as sess0:
        assert sess0.is_forked is True
        assert sess0.fork_reached is True
        assert sess0.fork_prefix_count == 0
        with httpx.Client(transport=httpx.MockTransport(_branch_upstream)) as client:
            client.post(url_json, json={"turn": "fresh-1"})
        assert live_calls == 1
        assert sess0.fork_live_count == 1

    loaded_zero = Cassette.load(branch_zero)
    assert len(loaded_zero.interactions) == 1
    assert loaded_zero.metadata["origin"] == "v1"
    assert loaded_zero.metadata["forked_from"] == {"source": str(source_path), "fork_at": 0}
    assert source_path.read_bytes() == orig_bytes

    # --- fork_at = 3 (end of cassette) via @use_tape decorator + MemoryCassetteStore ---
    branch_end = tmp_path / "branch_end.tape.json"
    live_calls = 0

    @use_tape(source_path, mode=TapeMode.NEW_EPISODES, fork_at=3, fork_output=branch_end)
    def _run_end_fork() -> None:
        with httpx.Client(transport=httpx.MockTransport(_branch_upstream)) as client:
            client.post(url_json, json={"turn": 1})
            client.post(url_sse, json={"turn": 2, "stream": True})
            client.post(url_json, json={"turn": 3})
            assert live_calls == 0
            client.post(url_json, json={"turn": 4})
            assert live_calls == 1

    _run_end_fork()
    loaded_end = Cassette.load(branch_end)
    assert len(loaded_end.interactions) == 4
    assert loaded_end.metadata["forked_from"] == {"source": str(source_path), "fork_at": 3}

    # MemoryCassetteStore with fork_output key
    mem_store = MemoryCassetteStore()
    mem_store.save("base.tape.json", Cassette.load(source_path))
    with TapeSession(
        "base.tape.json",
        mode=TapeMode.ONCE,
        store=mem_store,
        fork_at=1,
        fork_output="forked.tape.json",
    ) as store_sess:
        with httpx.Client(transport=httpx.MockTransport(_branch_upstream)) as client:
            client.post(url_json, json={"turn": 1})
            client.post(url_json, json={"turn": "2-store"})
        assert store_sess.fork_prefix_count == 1
        assert store_sess.fork_live_count == 1
    assert len(mem_store.load("base.tape.json").interactions) == 3
    forked_from_store = mem_store.load("forked.tape.json")
    assert len(forked_from_store.interactions) == 2
    assert forked_from_store.metadata["forked_from"] == {
        "source": "base.tape.json",
        "fork_at": 1,
    }


# ---------------------------------------------------------------------------
# 4. Async httpx (JSON + SSE) and aiohttp adapter fork tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_httpx_and_aiohttp_fork(tmp_path: Path) -> None:
    src_httpx = tmp_path / "async_src.tape.json"
    branch_httpx = tmp_path / "async_branch.tape.json"
    url_sse = "https://api.openai.com/v1/chat/sse"
    url_json = "https://api.openai.com/v1/chat/completions"

    async def _seed_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_AsyncSSEStream(
                    [
                        b'data: {"id":"a1","model":"gpt-4o-mini","choices":'
                        b'[{"delta":{"content":"async-prefix"}}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        return httpx.Response(200, json=_openai_json("old-second"))

    async with tape(src_httpx, mode=TapeMode.RECORD):
        async with httpx.AsyncClient(transport=httpx.MockTransport(_seed_handler)) as client:
            async with client.stream("POST", url_sse, json={"step": 1}) as s1:
                await s1.aread()
            await client.post(url_json, json={"step": 2})

    live_async_hits = 0

    async def _live_async_handler(req: httpx.Request) -> httpx.Response:
        nonlocal live_async_hits
        live_async_hits += 1
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_AsyncSSEStream(
                    [
                        b'data: {"id":"a2","model":"gpt-4o-mini","choices":'
                        b'[{"delta":{"content":"async-live-sse"}}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        return httpx.Response(200, json=_openai_json("async-live-json"))

    async with tape(
        src_httpx, mode=TapeMode.NEW_EPISODES, fork_at=1, fork_output=branch_httpx
    ) as asess:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_live_async_handler)) as client:
            # Step 1 SSE replayed offline
            async with client.stream("POST", url_sse, json={"step": 1}) as r1:
                txt1 = (await r1.aread()).decode("utf-8")
            assert "async-prefix" in txt1
            assert live_async_hits == 0
            assert asess.fork_reached is True

            # Step 2 SSE + Step 3 JSON hit live async upstream
            async with client.stream("POST", url_sse, json={"step": "2-live"}) as r2:
                txt2 = (await r2.aread()).decode("utf-8")
            assert "async-live-sse" in txt2
            r3 = await client.post(url_json, json={"step": "3-live"})
            assert r3.json()["choices"][0]["message"]["content"] == "async-live-json"
            assert live_async_hits == 2

    reloaded_async = Cassette.load(branch_httpx)
    assert len(reloaded_async.interactions) == 3

    # --- aiohttp adapter fork test ---
    aio_hits = 0

    async def _aio_chat(request: web.Request) -> web.Response:
        nonlocal aio_hits
        aio_hits += 1
        payload = await request.json()
        return web.json_response(_openai_json(f"aio-live:{payload['step']}"))

    app = web.Application()
    app.router.add_post("/v1/chat/completions", _aio_chat)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    base_url = f"http://127.0.0.1:{port}"

    try:
        aio_src = tmp_path / "aio_src.tape.json"
        aio_branch = tmp_path / "aio_branch.tape.json"
        async with tape(aio_src, mode=TapeMode.RECORD):
            async with aiohttp.ClientSession(base_url=base_url) as client:
                async with client.post("/v1/chat/completions", json={"step": 1}) as r:
                    await r.json()
                async with client.post("/v1/chat/completions", json={"step": 2}) as r:
                    await r.json()
        assert aio_hits == 2

        aio_hits = 0
        async with tape(aio_src, mode=TapeMode.ONCE, fork_at=1, fork_output=aio_branch) as aio_sess:
            async with aiohttp.ClientSession(base_url=base_url) as client:
                async with client.post("/v1/chat/completions", json={"step": 1}) as r1:
                    d1 = await r1.json()
                assert d1["choices"][0]["message"]["content"] == "aio-live:1"
                assert aio_hits == 0
                assert aio_sess.fork_reached is True

                async with client.post("/v1/chat/completions", json={"step": "2-alt"}) as r2:
                    d2 = await r2.json()
                assert d2["choices"][0]["message"]["content"] == "aio-live:2-alt"
                assert aio_hits == 1

        # Verify offline replay of aio_branch
        aio_hits = 0
        async with tape(aio_branch, mode=TapeMode.REPLAY):
            async with aiohttp.ClientSession(base_url=base_url) as client:
                async with client.post("/v1/chat/completions", json={"step": 1}) as r1:
                    assert (await r1.json())["choices"][0]["message"]["content"] == "aio-live:1"
                async with client.post("/v1/chat/completions", json={"step": "2-alt"}) as r2:
                    assert (await r2.json())["choices"][0]["message"]["content"] == "aio-live:2-alt"
        assert aio_hits == 0
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------
# 5. requests adapter & urllib adapter fork tests
# ---------------------------------------------------------------------------


def test_requests_and_urllib_adapters_fork(tmp_path: Path) -> None:
    # --- requests adapter ---
    req_src = tmp_path / "req_src.tape.json"
    req_branch = tmp_path / "req_branch.tape.json"
    url = "https://api.openai.com/v1/chat/completions"

    adapter = _FakeRequestsAdapter(
        lambda r: _openai_json(f"req-reply:{json.loads(r.body.decode())['step']}")
    )
    rs = requests.Session()
    rs.mount("https://", adapter)

    with tape(req_src, mode=TapeMode.RECORD):
        rs.post(url, json={"step": 1})
        rs.post(url, json={"step": 2})
    assert adapter.call_count == 2

    adapter.call_count = 0
    with tape(req_src, mode=TapeMode.NEW_EPISODES, fork_at=1, fork_output=req_branch) as req_sess:
        resp1 = rs.post(url, json={"step": 1})
        assert resp1.json()["choices"][0]["message"]["content"] == "req-reply:1"
        assert adapter.call_count == 0
        assert req_sess.fork_reached is True

        resp2 = rs.post(url, json={"step": "2-branched"})
        assert resp2.json()["choices"][0]["message"]["content"] == "req-reply:2-branched"
        assert adapter.call_count == 1
        assert req_sess.fork_live_count == 1

    adapter.call_count = 0
    with tape(req_branch, mode=TapeMode.REPLAY):
        assert rs.post(url, json={"step": 1}).status_code == 200
        assert rs.post(url, json={"step": "2-branched"}).status_code == 200
    assert adapter.call_count == 0

    # --- urllib adapter ---
    urllib_hits = 0

    class _UrllibHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            nonlocal urllib_hits
            urllib_hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            req_data = json.loads(self.rfile.read(length).decode("utf-8"))
            out = json.dumps(_openai_json(f"urllib:{req_data['step']}")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UrllibHandler)
    u_port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()

    try:
        u_url = f"http://127.0.0.1:{u_port}/v1/chat/completions"
        u_src = tmp_path / "urllib_src.tape.json"
        u_branch = tmp_path / "urllib_branch.tape.json"

        def _post_urllib(step: Any) -> str:
            req = urllib.request.Request(
                u_url,
                data=json.dumps({"step": step}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return str(
                    json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
                )

        with tape(u_src, mode=TapeMode.RECORD, patch_urllib=True):
            assert _post_urllib(1) == "urllib:1"
            assert _post_urllib(2) == "urllib:2"
        assert urllib_hits == 2

        urllib_hits = 0
        with tape(
            u_src, mode=TapeMode.ONCE, fork_at=1, fork_output=u_branch, patch_urllib=True
        ) as u_sess:
            assert _post_urllib(1) == "urllib:1"
            assert urllib_hits == 0
            assert u_sess.fork_reached is True

            assert _post_urllib("2-new") == "urllib:2-new"
            assert urllib_hits == 1

        urllib_hits = 0
        with tape(u_branch, mode=TapeMode.REPLAY, patch_urllib=True):
            assert _post_urllib(1) == "urllib:1"
            assert _post_urllib("2-new") == "urllib:2-new"
        assert urllib_hits == 0
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 6. Prefix UnmatchedRequestError, save_on_error, guardrails, and hooks
# ---------------------------------------------------------------------------


def test_unmatched_before_fork_save_on_error_guardrails_and_hooks(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    src_path = tmp_path / "strict_prefix.tape.json"
    (
        CassetteBuilder(src_path)
        .add_openai_chat(
            "step-1", reply="r1", model="gpt-4o", input_tokens=5000, output_tokens=5000
        )
        .add_openai_chat(
            "step-2", reply="r2", model="gpt-4o", input_tokens=5000, output_tokens=5000
        )
        .save()
    )

    live_hits = 0

    def _upstream(req: httpx.Request) -> httpx.Response:
        nonlocal live_hits
        live_hits += 1
        return httpx.Response(
            200,
            json=_openai_json(
                "live-reply", model="custom-exp", prompt_tokens=100, completion_tokens=100
            ),
        )

    # 1. Unmatched request BEFORE fork_at MUST raise UnmatchedRequestError and NEVER hit live!
    aborted_branch = tmp_path / "should_not_exist.tape.json"
    with pytest.raises(UnmatchedRequestError):
        with TapeSession(
            src_path,
            mode=TapeMode.NEW_EPISODES,
            fork_at=2,
            fork_output=aborted_branch,
            allow_playback_repeats=True,
            save_on_error=False,
        ):
            with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
                client.post(
                    url,
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "wrong-turn-1"}],
                    },
                )
    assert live_hits == 0
    assert not aborted_branch.exists()

    # Repeating turn 1 twice when fork_at=2 also fails on call #2 instead of faking prefix progress
    with pytest.raises(UnmatchedRequestError):
        with TapeSession(
            src_path,
            mode=TapeMode.NEW_EPISODES,
            fork_at=2,
            fork_output=aborted_branch,
            allow_playback_repeats=True,
        ):
            with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "step-1"}]},
                )
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "step-1"}]},
                )
    assert live_hits == 0
    assert not aborted_branch.exists()

    # 2. Guardrails (max_interactions & max_cost_usd) apply ONLY to live post-fork calls,
    #    while save_on_error=False prevents saving on guardrail error!
    pricing = {"custom-exp": ModelPrice(input_per_million=1000.0, output_per_million=1000.0)}
    cost_err_branch = tmp_path / "cost_err.tape.json"
    with pytest.raises(TapeAssertionError, match="max_cost_usd"):
        with TapeSession(
            src_path,
            mode=TapeMode.ONCE,
            fork_at=2,
            fork_output=cost_err_branch,
            custom_pricing=pricing,
            max_interactions=1,
            max_cost_usd=0.05,  # 200 tokens * $1000/1M = $0.20 > $0.05
            save_on_error=False,
        ) as sess_guard:
            with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
                # Expensive prefix calls replay fine despite max_interactions=1 & max_cost_usd=0.05
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "step-1"}]},
                )
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "step-2"}]},
                )
                assert sess_guard.fork_reached is True
                # Live call #1 trips max_cost_usd ($0.20 > $0.05)
                client.post(
                    url,
                    json={"model": "custom-exp", "messages": [{"role": "user", "content": "go"}]},
                )
    assert live_hits == 1
    assert not cost_err_branch.exists()

    # max_interactions guardrail trips on 2nd live call; save_on_error=True persists partial branch!
    max_int_branch = tmp_path / "max_int_saved.tape.json"
    with pytest.raises(TapeAssertionError, match="max_interactions"):
        with TapeSession(
            src_path,
            mode=TapeMode.ONCE,
            fork_at=1,
            fork_output=max_int_branch,
            max_interactions=1,
            save_on_error=True,
        ):
            with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "step-1"}]},
                )
                client.post(url, json={"live": 1})
                client.post(url, json={"live": 2})
    assert max_int_branch.is_file()
    assert len(Cassette.load(max_int_branch).interactions) == 2

    # 3. on_replay (prefix) + on_record (post-fork live) hooks + explicit sess.save()
    replayed_indices: list[int] = []
    recorded_urls: list[str] = []

    def _on_replay(inter: Interaction, idx: int) -> Interaction:
        replayed_indices.append(idx)
        return replace_response(inter, headers={**inter.response.headers, "X-Replayed": str(idx)})

    def _on_record(inter: Interaction) -> Interaction:
        recorded_urls.append(inter.request.url)
        return replace_response(inter, headers={**inter.response.headers, "X-Recorded": "true"})

    hooks_branch = tmp_path / "hooks_branch.tape.json"
    with TapeSession(
        src_path,
        mode=TapeMode.RECORD,
        fork_at=1,
        fork_output=hooks_branch,
        on_replay=_on_replay,
        on_record=_on_record,
    ) as h_sess:
        with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
            r_pre = client.post(
                url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "step-1"}]},
            )
            assert r_pre.headers["X-Replayed"] == "0"
            _ = client.post(url, json={"live": "after-fork"})
        explicit_saved = h_sess.save()
        assert explicit_saved == hooks_branch

    assert replayed_indices == [0]
    assert recorded_urls == [url]
    hooks_cass = Cassette.load(hooks_branch)
    assert len(hooks_cass.interactions) == 2
    assert hooks_cass.interactions[1].response.headers["X-Recorded"] == "true"


# ---------------------------------------------------------------------------
# 7. TapeReplayServer fork_at / fork_output + /__tape__/stats + validation
# ---------------------------------------------------------------------------


def test_tape_replay_server_fork_and_control_plane_stats(tmp_path: Path) -> None:
    src_path = tmp_path / "srv_src.tape.json"
    branch_path = tmp_path / "srv_branch.tape.json"
    (
        CassetteBuilder(src_path, metadata={"env": "staging"})
        .add_openai_chat("turn-1", reply="srv-pre-1")
        .add_openai_chat("turn-2", reply="srv-pre-2")
        .add_openai_chat("turn-3", reply="srv-pre-3")
        .save()
    )
    orig_src_bytes = src_path.read_bytes()

    # Validation errors on TapeReplayServer
    with pytest.raises(ValueError, match="fork_at"):
        TapeReplayServer(
            src_path,
            mode="new_episodes",
            upstream_url="https://api.openai.com",
            fork_output=branch_path,
        )
    with pytest.raises(ValueError, match="upstream"):
        TapeReplayServer(src_path, mode="once", fork_at=1)
    with pytest.raises(ValueError, match="mode"):
        TapeReplayServer(
            src_path,
            mode="replay",
            upstream_url="https://api.openai.com",
            fork_at=1,
        )
    for bad_at in (True, -1, 4):
        with pytest.raises(ValueError):
            TapeReplayServer(
                src_path,
                mode="once",
                upstream_url="https://api.openai.com",
                fork_at=bad_at,
            )
    with pytest.raises(FileNotFoundError):
        TapeReplayServer(
            tmp_path / "missing_srv.tape.json",
            mode="once",
            upstream_url="https://api.openai.com",
            fork_at=0,
        )

    upstream_hits = 0

    def _srv_upstream(req: httpx.Request) -> httpx.Response:
        nonlocal upstream_hits
        upstream_hits += 1
        body = json.loads(req.content.decode("utf-8"))
        msg = body["messages"][0]["content"]
        return httpx.Response(200, json=_openai_json(f"srv-live:{msg}"))

    with TapeReplayServer(
        src_path,
        mode="once",
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(_srv_upstream),
        fork_at=2,
        fork_output=branch_path,
    ) as srv:
        with httpx.Client() as client:
            st0 = client.get(f"{srv.url}/__tape__/stats").json()
            assert st0["fork_at"] == 2
            assert st0["fork_reached"] is False
            assert st0["fork_prefix_count"] == 0
            assert st0["fork_live_count"] == 0

            # Unmatched request BEFORE fork_at returns 404 and does NOT proxy to upstream!
            r404 = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "wrong"}]},
            )
            assert r404.status_code == 404
            assert upstream_hits == 0

            # Replay first 2 prefix calls offline
            r1 = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "turn-1"}]},
            )
            assert r1.status_code == 200
            assert r1.json()["choices"][0]["message"]["content"] == "srv-pre-1"
            assert upstream_hits == 0

            r2 = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "turn-2"}]},
            )
            assert r2.status_code == 200
            assert r2.json()["choices"][0]["message"]["content"] == "srv-pre-2"
            assert upstream_hits == 0

            st_mid = client.get(f"{srv.url}/__tape__/stats").json()
            assert st_mid["fork_reached"] is True
            assert st_mid["fork_prefix_count"] == 2
            assert st_mid["fork_live_count"] == 0

            # 3rd call >= fork_at proxies live to upstream!
            r3 = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "turn-3-alt"}]},
            )
            assert r3.status_code == 200
            assert r3.json()["choices"][0]["message"]["content"] == "srv-live:turn-3-alt"
            assert upstream_hits == 1

            st_end = client.get(f"{srv.url}/__tape__/stats").json()
            assert st_end["fork_at"] == 2
            assert st_end["fork_reached"] is True
            assert st_end["fork_prefix_count"] == 2
            assert st_end["fork_live_count"] == 1

    assert src_path.read_bytes() == orig_src_bytes
    saved_srv_branch = Cassette.load(branch_path)
    assert len(saved_srv_branch.interactions) == 3
    assert saved_srv_branch.metadata["env"] == "staging"
    assert saved_srv_branch.metadata["forked_from"] == {"source": str(src_path), "fork_at": 2}

    # Replay newly created branch_path in pure REPLAY mode
    with TapeReplayServer(branch_path, mode="replay") as replay_srv:
        for prompt, expected in (
            ("turn-1", "srv-pre-1"),
            ("turn-2", "srv-pre-2"),
            ("turn-3-alt", "srv-live:turn-3-alt"),
        ):
            rr = httpx.post(
                f"{replay_srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]},
            )
            assert rr.status_code == 200
            assert rr.json()["choices"][0]["message"]["content"] == expected


# ---------------------------------------------------------------------------
# 8. CLI 'rhinotape fork', 'rhinotape serve --fork-at', and 'rhinotape run --fork-at'
# ---------------------------------------------------------------------------


def test_cli_fork_serve_and_run_with_fork_at(tmp_path: Path) -> None:
    src_path = tmp_path / "cli_src.tape.json"
    (
        CassetteBuilder(src_path, metadata={"cli": True})
        .add_openai_chat("q1", reply="a1")
        .add_openai_chat("q2", reply="a2")
        .save()
    )
    orig_bytes = src_path.read_bytes()

    # 1. 'rhinotape fork' happy path + overwrite protection + --force + validation errors
    fork_out = tmp_path / "cli_forked.tape.json"
    assert cli_main(["fork", str(src_path), "--at", "1", "-o", str(fork_out)]) == 0
    forked_cass = Cassette.load(fork_out)
    assert len(forked_cass.interactions) == 1
    assert forked_cass.metadata["cli"] is True
    assert forked_cass.metadata["forked_from"] == {"source": str(src_path), "fork_at": 1}

    # Refuses to overwrite without --force
    assert cli_main(["fork", str(src_path), "--at", "2", "-o", str(fork_out)]) == 1
    assert len(Cassette.load(fork_out).interactions) == 1

    # Overwrites cleanly with --force
    assert cli_main(["fork", str(src_path), "--at", "2", "-o", str(fork_out), "--force"]) == 0
    assert len(Cassette.load(fork_out).interactions) == 2

    # Error cases for 'rhinotape fork'
    assert (
        cli_main(
            [
                "fork",
                str(tmp_path / "missing.tape.json"),
                "--at",
                "0",
                "-o",
                str(tmp_path / "x.tape.json"),
            ]
        )
        == 1
    )
    assert cli_main(["fork", str(src_path), "--at", "-1", "-o", str(tmp_path / "x.tape.json")]) == 1
    assert cli_main(["fork", str(src_path), "--at", "99", "-o", str(tmp_path / "x.tape.json")]) == 1

    # 2. Parser flags & validation for 'serve' and 'run'
    parser = build_parser()
    s_args = parser.parse_args(
        [
            "serve",
            str(src_path),
            "--mode",
            "once",
            "--upstream",
            "https://api.openai.com",
            "--fork-at",
            "1",
            "--fork-output",
            str(fork_out),
        ]
    )
    assert s_args.fork_at == 1
    assert s_args.fork_output == fork_out

    # Missing upstream or mode=replay with --fork-at fails cleanly with exit code 1
    assert cli_main(["serve", str(src_path), "--mode", "once", "--fork-at", "1"]) == 1
    assert (
        cli_main(
            [
                "serve",
                str(src_path),
                "--mode",
                "replay",
                "--upstream",
                "https://api.openai.com",
                "--fork-at",
                "1",
            ]
        )
        == 1
    )

    # 3. End-to-end 'rhinotape run --fork-at' against a local upstream HTTP server
    upstream_hits = 0

    class _RunUpstreamHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            nonlocal upstream_hits
            upstream_hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msg = body["messages"][0]["content"]
            resp = json.dumps(_openai_json(f"run-live:{msg}")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    up_httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RunUpstreamHandler)
    up_port = up_httpd.server_address[1]
    up_thread = threading.Thread(
        target=up_httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    up_thread.start()

    try:
        run_branch = tmp_path / "run_branch.tape.json"
        child_script = (
            "import json, os, urllib.request\n"
            "base = os.environ['RHINOTAPE_URL']\n"
            "for p in ('q1', 'q2-branched'):\n"
            "    payload = {'model': 'gpt-4o', 'messages': [{'role': 'user', 'content': p}]}\n"
            "    req = urllib.request.Request(\n"
            "        f'{base}/v1/chat/completions',\n"
            "        data=json.dumps(payload).encode(),\n"
            "        headers={'Content-Type': 'application/json'},\n"
            "        method='POST',\n"
            "    )\n"
            "    with urllib.request.urlopen(req) as r:\n"
            "        assert r.status == 200\n"
        )
        rc = cli_main(
            [
                "run",
                str(src_path),
                "--mode",
                "new_episodes",
                "--upstream",
                f"http://127.0.0.1:{up_port}",
                "--fork-at",
                "1",
                "--fork-output",
                str(run_branch),
                "--quiet",
                "--",
                sys.executable,
                "-c",
                child_script,
            ]
        )
        assert rc == 0
        assert upstream_hits == 1
        assert src_path.read_bytes() == orig_bytes
        saved_run = Cassette.load(run_branch)
        assert len(saved_run.interactions) == 2
        assert [i.llm.text for i in saved_run.interactions] == ["a1", "run-live:q2-branched"]
        assert saved_run.metadata["forked_from"] == {"source": str(src_path), "fork_at": 1}

        # Failed child command without --save-on-error does NOT write fork_output
        failed_out = tmp_path / "run_failed.tape.json"
        fail_rc = cli_main(
            [
                "run",
                str(src_path),
                "--mode",
                "once",
                "--upstream",
                f"http://127.0.0.1:{up_port}",
                "--fork-at",
                "1",
                "--fork-output",
                str(failed_out),
                "--quiet",
                "--",
                sys.executable,
                "-c",
                child_script + "raise SystemExit(3)\n",
            ]
        )
        assert fail_rc == 3
        assert not failed_out.exists()

        # CLI validation errors on serve & run (--fork-output without --fork-at, negative, etc.)
        assert (
            cli_main(["serve", str(src_path), "--mode", "once", "--fork-output", str(fork_out)])
            == 1
        )
        assert (
            cli_main(
                [
                    "run",
                    str(src_path),
                    "--mode",
                    "once",
                    "--fork-output",
                    str(fork_out),
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "run",
                    str(src_path),
                    "--mode",
                    "once",
                    "--fork-at",
                    "-1",
                    "--upstream",
                    f"http://127.0.0.1:{up_port}",
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "run",
                    str(src_path),
                    "--mode",
                    "once",
                    "--fork-at",
                    "1",
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
            == 1
        )
        assert (
            cli_main(
                [
                    "run",
                    str(src_path),
                    "--mode",
                    "replay",
                    "--fork-at",
                    "1",
                    "--upstream",
                    f"http://127.0.0.1:{up_port}",
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
            == 1
        )

        # 'rhinotape fork' with .gz preservation, directory destination with --force, & symlinks
        gz_src = tmp_path / "cli_src.tape.json.gz"
        Cassette.load(src_path).clone(gz_src).save()
        gz_out = tmp_path / "cli_out.tape.json.gz"
        assert cli_main(["fork", str(gz_src), "--at", "1", "-o", str(gz_out)]) == 0
        assert gz_out.read_bytes()[:2] == b"\x1f\x8b"
        assert len(Cassette.load(gz_out).interactions) == 1

        existing_dir = tmp_path / "dest_dir"
        existing_dir.mkdir()
        assert (
            cli_main(["fork", str(src_path), "--at", "1", "-o", str(existing_dir), "--force"]) == 1
        )

        dangling_link = tmp_path / "dangling.tape.json"
        dangling_link.symlink_to(tmp_path / "nonexistent_target.tape.json")
        assert cli_main(["fork", str(src_path), "--at", "1", "-o", str(dangling_link)]) == 1
        assert (
            cli_main(["fork", str(src_path), "--at", "1", "-o", str(dangling_link), "--force"]) == 0
        )
        assert not dangling_link.is_symlink()
        assert len(Cassette.load(dangling_link).interactions) == 1
    finally:
        up_httpd.shutdown()
        up_httpd.server_close()


# ---------------------------------------------------------------------------
# 9. Concurrency across fork_at boundary (threads, asyncio.gather, server, on_replay)
# ---------------------------------------------------------------------------


def test_thread_safety_across_fork_boundary_session_and_on_replay(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    src_path = tmp_path / "mt_src.tape.json"
    (
        CassetteBuilder(src_path)
        .add_openai_chat("same-prompt", reply="prefix-1")
        .add_openai_chat("same-prompt", reply="prefix-2")
        .add_openai_chat("same-prompt", reply="prefix-3")
        .save()
    )

    live_lock = threading.Lock()
    live_count = 0

    def _mt_upstream(req: httpx.Request) -> httpx.Response:
        nonlocal live_count
        with live_lock:
            live_count += 1
            idx = live_count
        return httpx.Response(200, json=_openai_json(f"live-{idx}"))

    # 6 threads fire simultaneously across fork_at=2: exact 2 replay offline, 4 go live!
    mt_branch = tmp_path / "mt_branch.tape.json"
    barrier = threading.Barrier(6)
    payload = {"model": "gpt-4o", "messages": [{"role": "user", "content": "same-prompt"}]}

    with TapeSession(src_path, mode=TapeMode.ONCE, fork_at=2, fork_output=mt_branch) as mt_sess:
        with httpx.Client(transport=httpx.MockTransport(_mt_upstream)) as client:

            def _worker() -> str:
                barrier.wait(timeout=5.0)
                resp = client.post(url, json=payload)
                assert resp.status_code == 200
                return str(resp.json()["choices"][0]["message"]["content"])

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(contextvars.copy_context().run, _worker) for _ in range(6)]
                results = [f.result() for f in futs]

        assert mt_sess.fork_reached is True
        assert mt_sess.fork_prefix_count == 2
        assert mt_sess.fork_live_count == 4
        assert live_count == 4
        assert sorted(r for r in results if r.startswith("prefix-")) == ["prefix-1", "prefix-2"]
        assert len([r for r in results if r.startswith("live-")]) == 4

    loaded_mt = Cassette.load(mt_branch)
    assert len(loaded_mt.interactions) == 6
    assert [i.llm.text for i in loaded_mt.interactions[:2]] == ["prefix-1", "prefix-2"]

    # Concurrent on_replay preserves prefix slot order even when slot 0 finishes slower than slot 1,
    # and on_replay exception cleanly rolls back queue + fork_prefix_slots so retry succeeds!
    order_src = tmp_path / "order_src.tape.json"
    (
        CassetteBuilder(order_src)
        .add_openai_chat("turn-a", reply="reply-a")
        .add_openai_chat("turn-b", reply="reply-b")
        .save()
    )
    slot0_entered = threading.Event()
    fail_once = {"done": False}

    def _hooks_replay(inter: Interaction, call_idx: int) -> Interaction | None:
        if call_idx == 0 and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("transient hook failure")
        if inter.llm.text == "reply-a":
            slot0_entered.set()
            time.sleep(0.04)
        return replace_response(inter, headers={**inter.response.headers, "X-Slot": str(call_idx)})

    order_branch = tmp_path / "order_branch.tape.json"
    with TapeSession(
        order_src,
        mode=TapeMode.ONCE,
        fork_at=2,
        fork_output=order_branch,
        on_replay=_hooks_replay,
    ) as ord_sess:
        with httpx.Client(transport=httpx.MockTransport(_mt_upstream)) as client:
            # First attempt raises in on_replay -> rolls back cleanly!
            with pytest.raises(RuntimeError, match="transient hook failure"):
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "turn-a"}]},
                )
            assert ord_sess.fork_prefix_count == 0
            assert ord_sess.fork_reached is False
            assert ord_sess.is_replaying is True

            # Retry turn-a in thread 0 (slow on_replay) while thread 1 runs turn-b concurrently
            def _call_a() -> None:
                r = client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "turn-a"}]},
                )
                assert r.status_code == 200

            def _call_b() -> None:
                assert slot0_entered.wait(timeout=5.0)
                r = client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "turn-b"}]},
                )
                assert r.status_code == 200

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fa = pool.submit(contextvars.copy_context().run, _call_a)
                fb = pool.submit(contextvars.copy_context().run, _call_b)
                fa.result()
                fb.result()

            assert ord_sess.fork_reached is True
            assert ord_sess.is_replaying is False
            client.post(url, json={"live_after": True})

    saved_ord = Cassette.load(order_branch)
    assert [i.llm.text for i in saved_ord.interactions[:2]] == ["reply-a", "reply-b"]
    assert len(saved_ord.interactions) == 3


@pytest.mark.asyncio
async def test_asyncio_gather_and_streaming_adapters_across_fork(tmp_path: Path) -> None:
    # 1. asyncio.gather across fork_at=2 on AsyncClient
    url = "https://api.openai.com/v1/chat/completions"
    src = tmp_path / "gather_src.tape.json"
    (
        CassetteBuilder(src)
        .add_openai_chat("parallel", reply="pre-1")
        .add_openai_chat("parallel", reply="pre-2")
        .save()
    )

    async_live = 0

    async def _async_up(req: httpx.Request) -> httpx.Response:
        nonlocal async_live
        async_live += 1
        await asyncio.sleep(0.005)
        return httpx.Response(200, json=_openai_json(f"async-live-{async_live}"))

    gather_out = tmp_path / "gather_out.tape.json"
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "parallel"}]}
    async with tape(src, mode=TapeMode.ONCE, fork_at=2, fork_output=gather_out) as g_sess:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_async_up)) as client:
            resps = await asyncio.gather(*(client.post(url, json=body) for _ in range(5)))
        texts = [r.json()["choices"][0]["message"]["content"] for r in resps]
        assert sorted(t for t in texts if t.startswith("pre-")) == ["pre-1", "pre-2"]
        assert async_live == 3
        assert g_sess.fork_prefix_count == 2
        assert g_sess.fork_live_count == 3

    # 2. aiohttp SSE streaming before AND after fork_at + asyncio.gather on aiohttp
    aio_sse_hits = 0

    async def _aio_sse(req: web.Request) -> web.StreamResponse:
        nonlocal aio_sse_hits
        aio_sse_hits += 1
        data = await req.json()
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        chunk = (
            f'data: {{"id":"1","model":"gpt-4o-mini","choices":'
            f'[{{"delta":{{"content":"aio-sse:{data["step"]}"}}}}]}}\n\n'
        ).encode()
        await resp.write(chunk)
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/sse", _aio_sse)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    base_url = f"http://127.0.0.1:{port}"

    try:
        aio_sse_src = tmp_path / "aio_sse_src.tape.json"
        aio_sse_out = tmp_path / "aio_sse_out.tape.json"
        async with tape(aio_sse_src, mode=TapeMode.RECORD):
            async with aiohttp.ClientSession(base_url=base_url) as cs:
                async with cs.post("/v1/chat/sse", json={"step": 1}) as r:
                    _ = [line async for line in r.content]
                async with cs.post("/v1/chat/sse", json={"step": 2}) as r:
                    _ = [line async for line in r.content]
        assert aio_sse_hits == 2

        aio_sse_hits = 0
        async with tape(aio_sse_src, mode=TapeMode.ONCE, fork_at=1, fork_output=aio_sse_out):
            async with aiohttp.ClientSession(base_url=base_url) as cs:
                # Unmatched before fork_at raises UnmatchedRequestError and never hits server
                with pytest.raises(UnmatchedRequestError):
                    await cs.post("/v1/chat/sse", json={"step": "wrong"})
                assert aio_sse_hits == 0

                # Prefix SSE stream offline
                async with cs.post("/v1/chat/sse", json={"step": 1}) as r1:
                    lines1 = b"".join([line async for line in r1.content]).decode("utf-8")
                assert "aio-sse:1" in lines1
                assert aio_sse_hits == 0

                # Live SSE stream after fork_at
                async with cs.post("/v1/chat/sse", json={"step": "2-live"}) as r2:
                    lines2 = b"".join([line async for line in r2.content]).decode("utf-8")
                assert "aio-sse:2-live" in lines2
                assert aio_sse_hits == 1

        loaded_aio_sse = Cassette.load(aio_sse_out)
        assert [i.llm.text for i in loaded_aio_sse.interactions] == ["aio-sse:1", "aio-sse:2-live"]
    finally:
        await runner.cleanup()


# ---------------------------------------------------------------------------
# 10. requests SSE streaming + urllib HTTP errors across fork_at
# ---------------------------------------------------------------------------


def test_requests_sse_stream_and_urllib_errors_across_fork(tmp_path: Path) -> None:
    server_hits = 0

    class _StreamAndErrHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_POST(self) -> None:
            nonlocal server_hits
            server_hits += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("fail"):
                err_bytes = json.dumps({"error": {"message": "rate_limited"}}).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return
            sse_payload = (
                f'data: {{"id":"r","model":"gpt-4o-mini","choices":'
                f'[{{"delta":{{"content":"sse-{body["step"]}"}}}}]}}\n\n'
                "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse_payload)))
            self.end_headers()
            self.wfile.write(sse_payload)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StreamAndErrHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()

    try:
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"

        # 1. requests with stream=True across fork_at
        req_sse_src = tmp_path / "req_sse_src.tape.json"
        req_sse_out = tmp_path / "req_sse_out.tape.json"
        with tape(req_sse_src, mode=TapeMode.RECORD):
            with requests.post(endpoint, json={"step": 1}, stream=True, timeout=5) as r:
                _ = list(r.iter_lines())
            with requests.post(endpoint, json={"step": 2}, stream=True, timeout=5) as r:
                _ = list(r.iter_lines())
        assert server_hits == 2

        server_hits = 0
        with tape(req_sse_src, mode=TapeMode.ONCE, fork_at=1, fork_output=req_sse_out):
            with pytest.raises(UnmatchedRequestError):
                requests.post(endpoint, json={"step": "bad"}, stream=True, timeout=5)
            assert server_hits == 0

            with requests.post(endpoint, json={"step": 1}, stream=True, timeout=5) as r1:
                lines1 = b"\n".join(list(r1.iter_lines())).decode("utf-8")
            assert "sse-1" in lines1
            assert server_hits == 0

            with requests.post(endpoint, json={"step": "2-live"}, stream=True, timeout=5) as r2:
                lines2 = b"\n".join(list(r2.iter_lines())).decode("utf-8")
            assert "sse-2-live" in lines2
            assert server_hits == 1

        assert [i.llm.text for i in Cassette.load(req_sse_out).interactions] == [
            "sse-1",
            "sse-2-live",
        ]

        # 2. urllib HTTPError (429) in prefix + live recovery after fork_at
        u_err_src = tmp_path / "u_err_src.tape.json"
        u_err_out = tmp_path / "u_err_out.tape.json"
        server_hits = 0
        with tape(u_err_src, mode=TapeMode.RECORD, patch_urllib=True):
            req_fail = urllib.request.Request(
                endpoint,
                data=json.dumps({"step": 1, "fail": True}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_fail, timeout=5)
            assert exc_info.value.code == 429
            exc_info.value.close()
        assert server_hits == 1

        server_hits = 0
        with tape(
            u_err_src, mode=TapeMode.ONCE, fork_at=1, fork_output=u_err_out, patch_urllib=True
        ):
            req_fail = urllib.request.Request(
                endpoint,
                data=json.dumps({"step": 1, "fail": True}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info2:
                urllib.request.urlopen(req_fail, timeout=5)
            assert exc_info2.value.code == 429
            exc_info2.value.close()
            assert server_hits == 0

            req_ok = urllib.request.Request(
                endpoint,
                data=json.dumps({"step": "recovered"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_ok, timeout=5) as resp_ok:
                assert b"sse-recovered" in resp_ok.read()
            assert server_hits == 1

        loaded_u = Cassette.load(u_err_out)
        assert [i.response.status_code for i in loaded_u.interactions] == [429, 200]
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 11. Partial prefix, in-place safety, FileCassetteStore + .gz, metadata isolation
# ---------------------------------------------------------------------------


def test_partial_prefix_inplace_safety_file_store_gzip_and_metadata(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    src_path = tmp_path / "inplace.tape.json"
    (
        CassetteBuilder(src_path, metadata={"team": "infra", "nested": {"v": 1}})
        .add_openai_chat("c1", reply="r1")
        .add_openai_chat("c2", reply="r2")
        .add_openai_chat("c3", reply="r3")
        .save()
    )
    orig_bytes = src_path.read_bytes()

    # Path validation errors (empty, dot, existing directory, FileCassetteStore traversal)
    existing_dir = tmp_path / "a_dir"
    existing_dir.mkdir()
    loaded_src = Cassette.load(src_path)
    for bad_out in ("", "   ", ".", "..", existing_dir):
        with pytest.raises(ValueError):
            loaded_src.fork(1, output_path=bad_out)
        with pytest.raises(ValueError):
            TapeSession(src_path, mode=TapeMode.ONCE, fork_at=1, fork_output=bad_out)
        with pytest.raises(ValueError):
            TapeReplayServer(
                src_path,
                mode="once",
                upstream_url="https://api.openai.com",
                fork_at=1,
                fork_output=bad_out,
            )

    # 1. In-place fork (fork_output=None AND fork_output=src_path) exiting BEFORE fork_at
    #    MUST NOT overwrite/truncate the 3-interaction source cassette!
    for inplace_out in (None, src_path):
        with TapeSession(
            src_path, mode=TapeMode.ONCE, fork_at=2, fork_output=inplace_out
        ) as s_part:
            with httpx.Client(
                transport=httpx.MockTransport(
                    lambda r: (_ for _ in ()).throw(AssertionError("no live"))
                )
            ) as client:
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c1"}]},
                )
            assert s_part.fork_reached is False
            with pytest.raises(TapeAssertionError):
                s_part.assert_no_unused_interactions()
        assert src_path.read_bytes() == orig_bytes

    # 2. In-place fork with save_on_error=True when prefix fails OR live call fails before recording
    #    MUST NOT destroy the source cassette!
    def _failing_upstream(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("upstream down", request=req)

    with pytest.raises(httpx.ConnectError):
        with TapeSession(src_path, mode=TapeMode.ONCE, fork_at=2, save_on_error=True):
            with httpx.Client(transport=httpx.MockTransport(_failing_upstream)) as client:
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c1"}]},
                )
                client.post(
                    url,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c2"}]},
                )
                client.post(url, json={"live": 3})
    assert src_path.read_bytes() == orig_bytes

    # 3. Separate fork_output with partial prefix saves replayed prefix while keeping src intact
    partial_branch = tmp_path / "partial_branch.tape.json"
    with TapeSession(src_path, mode=TapeMode.ONCE, fork_at=2, fork_output=partial_branch):
        with httpx.Client(transport=httpx.MockTransport(_failing_upstream)) as client:
            client.post(
                url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c1"}]},
            )
    assert src_path.read_bytes() == orig_bytes
    assert len(Cassette.load(partial_branch).interactions) == 1

    # 4. In-place fork that DOES reach fork_at and records live updates cassette cleanly,
    #    and fork-of-fork does not mutate caller or source metadata!
    inplace_copy = tmp_path / "inplace_mutable.tape.json"
    inplace_copy.write_bytes(orig_bytes)
    caller_meta: dict[str, Any] = {"tags": ["b1"]}
    with TapeSession(
        inplace_copy,
        mode=TapeMode.ONCE,
        fork_at=2,
        fork_output=inplace_copy,
        metadata=caller_meta,
    ) as s_ok:
        caller_meta["tags"].append("mutated-outside")
        with httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_openai_json("new-3")))
        ) as client:
            client.post(
                url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c1"}]},
            )
            client.post(
                url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c2"}]},
            )
            s_ok.assert_no_unused_interactions()
            client.post(url, json={"live": 3})

    updated_inplace = Cassette.load(inplace_copy)
    assert [i.llm.text for i in updated_inplace.interactions] == ["r1", "r2", "new-3"]
    assert updated_inplace.metadata["tags"] == ["b1"]
    assert updated_inplace.metadata["forked_from"] == {"source": str(inplace_copy), "fork_at": 2}

    # Fork-of-fork preserves branch1's forked_from without mutating it
    branch2_path = tmp_path / "branch2.tape.json"
    with TapeSession(inplace_copy, mode=TapeMode.ONCE, fork_at=1, fork_output=branch2_path):
        with httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_openai_json("b2-2")))
        ) as client:
            client.post(
                url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c1"}]},
            )
            client.post(url, json={"live": "b2"})
    assert Cassette.load(inplace_copy).metadata["forked_from"]["fork_at"] == 2
    assert Cassette.load(branch2_path).metadata["forked_from"] == {
        "source": str(inplace_copy),
        "fork_at": 1,
    }

    # 5. FileCassetteStore + .tape.json.gz compression + path traversal rejection
    store_root = tmp_path / "file_store"
    fstore = FileCassetteStore(store_root)
    fstore.save("sub/source.tape.json.gz", Cassette.load(src_path))
    raw_gz_src = (store_root / "sub" / "source.tape.json.gz").read_bytes()
    assert raw_gz_src[:2] == b"\x1f\x8b"

    with pytest.raises(ValueError):
        TapeSession(
            "sub/source.tape.json.gz",
            mode=TapeMode.ONCE,
            store=fstore,
            fork_at=1,
            fork_output="../escape.tape.json",
        )
    with pytest.raises(ValueError):
        TapeSession(
            "sub/source.tape.json.gz",
            mode=TapeMode.ONCE,
            store=fstore,
            fork_at=1,
            fork_output="",
        )

    with TapeSession(
        "sub/source.tape.json.gz",
        mode=TapeMode.ONCE,
        store=fstore,
        fork_at=1,
        fork_output="sub/branched.tape.json.gz",
    ):
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(200, json=_openai_json("gz-live"))
            )
        ) as client:
            client.post(
                url,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c1"}]},
            )
            client.post(url, json={"step": "gz-2"})

    assert (store_root / "sub" / "source.tape.json.gz").read_bytes() == raw_gz_src
    branched_gz_file = store_root / "sub" / "branched.tape.json.gz"
    assert branched_gz_file.read_bytes()[:2] == b"\x1f\x8b"
    decompressed = json.loads(gzip.decompress(branched_gz_file.read_bytes()).decode("utf-8"))
    assert decompressed["metadata"]["forked_from"] == {
        "source": "sub/source.tape.json.gz",
        "fork_at": 1,
    }
    assert [i.llm.text for i in fstore.load("sub/branched.tape.json.gz").interactions] == [
        "r1",
        "gz-live",
    ]


# ---------------------------------------------------------------------------
# 12. TapeReplayServer concurrency, directory source, reset/save/assert, SSE, gzip
# ---------------------------------------------------------------------------


def test_tape_replay_server_concurrency_dir_sse_reset_save_and_gzip(tmp_path: Path) -> None:
    # 1. Directory source + SSE before & after fork_at + /__tape__/reset + /__tape__/save (.gz)
    src_dir = tmp_path / "srv_cassettes"
    src_dir.mkdir()
    (
        CassetteBuilder(src_dir / "01_first.tape.json")
        .add_openai_chat("d-1", reply="dir-sse-1", stream=True)
        .save()
    )
    (
        CassetteBuilder(src_dir / "02_second.tape.json")
        .add_openai_chat("d-2", reply="dir-json-2")
        .save()
    )

    up_lock = threading.Lock()
    up_calls = 0

    def _dir_upstream(req: httpx.Request) -> httpx.Response:
        nonlocal up_calls
        if req.url.path.endswith("/fail"):
            raise httpx.ConnectError("simulated upstream failure", request=req)
        with up_lock:
            up_calls += 1
            n = up_calls
        if req.url.path.endswith("/sse"):
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_SyncSSEStream(
                    [
                        f'data: {{"id":"s","model":"gpt-4o-mini","choices":'
                        f'[{{"delta":{{"content":"live-sse-{n}"}}}}]}}\n\n'.encode(),
                        b"data: [DONE]\n\n",
                    ]
                ),
            )
        return httpx.Response(200, json=_openai_json(f"live-json-{n}"))

    dir_branch_gz = tmp_path / "dir_branch.tape.json.gz"
    with TapeReplayServer(
        src_dir,
        mode="once",
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(_dir_upstream),
        fork_at=2,
        fork_output=dir_branch_gz,
    ) as srv:
        with httpx.Client() as client:
            # Before reaching fork_at, no_unused_interactions fails
            a_pre = client.post(f"{srv.url}/__tape__/assert", json={"no_unused_interactions": True})
            assert a_pre.status_code == 400

            # Prefix 1 (SSE) + Prefix 2 (JSON)
            with client.stream(
                "POST",
                f"{srv.url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "d-1"}],
                    "stream": True,
                },
            ) as rs1:
                raw_sse1 = rs1.read().decode("utf-8")
                assert "dir-" in raw_sse1 and "sse-1" in raw_sse1
            rj2 = client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "d-2"}]},
            )
            assert rj2.json()["choices"][0]["message"]["content"] == "dir-json-2"
            assert up_calls == 0

            # Now all fork_at=2 prefix interactions are consumed -> assert passes!
            a_mid = client.post(f"{srv.url}/__tape__/assert", json={"no_unused_interactions": True})
            assert a_mid.status_code == 200

            # Upstream failure after fork_at returns 502 without corrupting recorded list
            r502 = client.post(f"{srv.url}/v1/chat/fail", json={"x": 1})
            assert r502.status_code == 502

            # Live SSE stream after fork_at!
            with client.stream("POST", f"{srv.url}/v1/chat/sse", json={"stream": True}) as rs3:
                assert "live-sse-1" in rs3.read().decode("utf-8")
            assert up_calls == 1

            # Explicit /__tape__/save to custom relative .gz inside src_dir
            save_res = client.post(
                f"{srv.url}/__tape__/save", json={"cassette": "explicit_saved.tape.json.gz"}
            )
            assert save_res.status_code == 200
            assert (src_dir / "explicit_saved.tape.json.gz").read_bytes()[:2] == b"\x1f\x8b"

            # /__tape__/reset re-arms fork prefix from 0..2!
            rst = client.post(f"{srv.url}/__tape__/reset")
            assert rst.status_code == 200
            st_after_reset = client.get(f"{srv.url}/__tape__/stats").json()
            assert st_after_reset["fork_reached"] is False
            assert st_after_reset["fork_prefix_count"] == 0
            assert st_after_reset["fork_live_count"] == 0

            # Replay prefix 1 & 2 again offline, then 1 live JSON
            client.post(
                f"{srv.url}/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "d-1"}],
                    "stream": True,
                },
            )
            client.post(
                f"{srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "d-2"}]},
            )
            assert up_calls == 1
            client.post(f"{srv.url}/v1/chat/completions", json={"after_reset": True})
            assert up_calls == 2

    assert dir_branch_gz.read_bytes()[:2] == b"\x1f\x8b"
    saved_gz = Cassette.load(dir_branch_gz)
    assert [i.llm.text for i in saved_gz.interactions] == ["dir-sse-1", "dir-json-2", "live-json-2"]

    # 2. Multi-threaded concurrency on TapeReplayServer across fork_at=2 + in-place partial safety
    conc_src = tmp_path / "srv_conc.tape.json"
    (
        CassetteBuilder(conc_src)
        .add_openai_chat("same", reply="srv-p1")
        .add_openai_chat("same", reply="srv-p2")
        .add_openai_chat("same", reply="srv-p3")
        .save()
    )
    conc_orig_bytes = conc_src.read_bytes()

    # In-place server stopped after 1 (< fork_at=2) request does NOT overwrite conc_src!
    with TapeReplayServer(
        conc_src,
        mode="once",
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(_dir_upstream),
        fork_at=2,
    ) as inplace_srv:
        r_one = httpx.post(
            f"{inplace_srv.url}/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "same"}]},
        )
        assert r_one.status_code == 200
    assert conc_src.read_bytes() == conc_orig_bytes

    # 6 concurrent HTTP clients hit TapeReplayServer across fork_at=2 -> zero 404s!
    conc_out = tmp_path / "srv_conc_out.tape.json"
    up_calls = 0
    srv_barrier = threading.Barrier(6)
    with TapeReplayServer(
        conc_src,
        mode="once",
        upstream_url="https://api.openai.com",
        upstream_transport=httpx.MockTransport(_dir_upstream),
        fork_at=2,
        fork_output=conc_out,
    ) as conc_srv:

        def _hit_server() -> str:
            srv_barrier.wait(timeout=5.0)
            resp = httpx.post(
                f"{conc_srv.url}/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "same"}]},
            )
            assert resp.status_code == 200
            return str(resp.json()["choices"][0]["message"]["content"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            srv_results = list(pool.map(lambda _: _hit_server(), range(6)))

        st_conc = httpx.get(f"{conc_srv.url}/__tape__/stats").json()
        assert st_conc["unmatched_requests"] == 0
        assert st_conc["fork_prefix_count"] == 2
        assert st_conc["fork_live_count"] == 4
        assert up_calls == 4
        assert sorted(r for r in srv_results if r.startswith("srv-p")) == ["srv-p1", "srv-p2"]

    assert len(Cassette.load(conc_out).interactions) == 6

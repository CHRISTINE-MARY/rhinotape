"""Tests for Wave 24 direct per-instance httpx and duck-typed SDK client instrumentation."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from rhinotape import (
    InstrumentedClientHandle,
    TapeMode,
    instrument_sdk_client,
    tape,
)


class _FakeOpenAICompatClient:
    """Mimics openai.OpenAI / groq.Groq / mistralai style `_client` attribute holding httpx."""

    def __init__(self, transport: httpx.BaseTransport) -> None:
        self._client = httpx.Client(transport=transport)

    def chat(self, prompt: str) -> str:
        resp = self._client.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]},
        )
        return str(resp.json()["choices"][0]["message"]["content"])


class _FakeGoogleGenAIClient:
    """Mimics google-genai nested `_api_client._httpx_client` & `_async_httpx_client`."""

    class _ApiClient:
        def __init__(
            self,
            sync_tr: httpx.BaseTransport,
            async_tr: httpx.AsyncBaseTransport,
        ) -> None:
            self._httpx_client = httpx.Client(transport=sync_tr)
            self._async_httpx_client = httpx.AsyncClient(transport=async_tr)

    def __init__(
        self,
        sync_tr: httpx.BaseTransport,
        async_tr: httpx.AsyncBaseTransport,
    ) -> None:
        self._api_client = self._ApiClient(sync_tr, async_tr)

    def generate(self, text: str) -> dict[str, object]:
        r = self._api_client._httpx_client.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            json={"contents": [{"role": "user", "parts": [{"text": text}]}]},
        )
        return dict(r.json())

    async def agenerate(self, text: str) -> dict[str, object]:
        r = await self._api_client._async_httpx_client.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            json={"contents": [{"role": "user", "parts": [{"text": text}]}]},
        )
        return dict(r.json())


def test_sdk_client_instrumentation_isolated_from_unpatched_clients(tmp_path: Path) -> None:
    cas_path = tmp_path / "sdk_oai.tape.json"

    def _upstream_oai(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_1",
                "model": "gpt-4o",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "recorded sdk"}}
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    unpatched_hits = 0

    def _other_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal unpatched_hits
        unpatched_hits += 1
        return httpx.Response(200, json={"ok": "bypassed"})

    sdk = _FakeOpenAICompatClient(httpx.MockTransport(_upstream_oai))
    orig_transport = sdk._client._transport
    other_client = httpx.Client(transport=httpx.MockTransport(_other_handler))

    # Record via session.instrument with global patch_httpx=False
    with tape(cas_path, mode=TapeMode.RECORD, patch_httpx=False) as session:
        handle = session.instrument(sdk)
        assert isinstance(handle, InstrumentedClientHandle)
        assert handle.client_count == 1
        assert sdk.chat("hi") == "recorded sdk"
        # Other httpx clients remain untouched because patch_httpx=False!
        assert other_client.get("https://example.com/health").json()["ok"] == "bypassed"
        assert unpatched_hits == 1

    # Handle automatically restored on session exit
    assert handle.restored is True
    assert sdk._client._transport is orig_transport

    # Replay offline with broken upstream transport proving offline replay intercepts cleanly
    def _fail_upstream(_req: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Should replay from cassette, never call live transport!")

    replay_sdk = _FakeOpenAICompatClient(httpx.MockTransport(_fail_upstream))
    with tape(cas_path, mode=TapeMode.REPLAY, patch_httpx=False) as r_session:
        r_session.instrument(replay_sdk)
        assert replay_sdk.chat("hi") == "recorded sdk"
        r_session.assert_call_count(1)


@pytest.mark.asyncio
async def test_nested_sync_and_async_sdk_client_and_type_error(tmp_path: Path) -> None:
    cas_path = tmp_path / "gemini_sdk.tape.json"

    def _sync_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "sync_gem"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 6,
                },
            },
        )

    async def _async_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "async_gem"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 6,
                },
            },
        )

    gem = _FakeGoogleGenAIClient(
        httpx.MockTransport(_sync_handler),
        httpx.MockTransport(_async_handler),
    )

    async with tape(cas_path, mode=TapeMode.RECORD, patch_httpx=False) as session:
        handle = instrument_sdk_client(gem, session)
        assert handle.client_count == 2
        with handle:
            s_out = gem.generate("one")
            a_out = await gem.agenerate("two")
        assert handle.restored is True
        # Second restore call is idempotent
        handle.restore()
        assert s_out["candidates"]
        assert a_out["candidates"]

    with pytest.raises(TypeError):
        with tape(cas_path, mode=TapeMode.REPLAY, patch_httpx=False) as bad_session:
            bad_session.instrument(object())


@pytest.mark.parametrize(
    ("sync_attr", "async_attr"),
    [
        ("root_client", "root_async_client"),
        ("httpx_client", "async_client"),
        ("sync_client", "async_client"),
    ],
)
@pytest.mark.asyncio
async def test_public_sdk_client_attributes(
    tmp_path: Path, sync_attr: str, async_attr: str
) -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"path": request.url.path})
    )
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            sdk = SimpleNamespace(
                **{sync_attr: sync_client, async_attr: SimpleNamespace(_client=async_client)}
            )
            sdk._client = sdk

            async with tape(
                tmp_path / "public-sdk.tape.json", mode=TapeMode.RECORD, patch_httpx=False
            ) as session:
                handle = session.instrument(sdk)
                assert handle.client_count == 2
                assert sync_client.get("https://example.com/sync").json() == {"path": "/sync"}
                response = await async_client.get("https://example.com/async")
                assert response.json() == {"path": "/async"}
                session.assert_call_count(2)

            assert handle.restored
            assert sync_client._transport is transport
            assert async_client._transport is transport


@pytest.mark.asyncio
async def test_sync_and_async_mounts_with_none_bypass_record_and_replay(tmp_path: Path) -> None:
    cas_path = tmp_path / "mounts.tape.json"
    sync_default = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"via": "sync_default", "path": req.url.path})
    )
    sync_mount = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"via": "sync_mount", "path": req.url.path})
    )

    async def _async_default_fn(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"via": "async_default", "path": req.url.path})

    async def _async_mount_fn(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"via": "async_mount", "path": req.url.path})

    async_default = httpx.MockTransport(_async_default_fn)
    async_mount = httpx.MockTransport(_async_mount_fn)

    with httpx.Client(
        transport=sync_default,
        mounts={"https://bypass.example.test": None, "https://": sync_mount},
        trust_env=False,
    ) as sc:
        async with httpx.AsyncClient(
            transport=async_default,
            mounts={"https://bypass.example.test": None, "https://": async_mount},
            trust_env=False,
        ) as ac:
            orig_sc_mounts = dict(sc._mounts)
            orig_ac_mounts = dict(ac._mounts)

            async with tape(cas_path, mode=TapeMode.RECORD, patch_httpx=False) as session:
                h_sync = session.instrument(sc)
                h_async = instrument_sdk_client(ac, session)
                assert h_sync.client_count == 1
                assert h_async.client_count == 1
                # None bypass mount must stay None while non-None mounts are wrapped
                assert None in sc._mounts.values()
                assert None in ac._mounts.values()

                assert sc.get("https://mounted.example.test/m").json()["via"] == "sync_mount"
                assert sc.get("https://bypass.example.test/b").json()["via"] == "sync_default"
                assert (await ac.get("https://mounted.example.test/am")).json()[
                    "via"
                ] == "async_mount"
                assert (await ac.get("https://bypass.example.test/ab")).json()[
                    "via"
                ] == "async_default"
                session.assert_call_count(4)

            h_async.restore()
            assert sc._transport is sync_default
            assert ac._transport is async_default
            assert sc._mounts == orig_sc_mounts
            assert ac._mounts == orig_ac_mounts

    def _fail_sync(_req: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Replay must not hit live sync transport or mount")

    async def _fail_async(_req: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("Replay must not hit live async transport or mount")

    fail_s_tr = httpx.MockTransport(_fail_sync)
    fail_s_mount = httpx.MockTransport(_fail_sync)
    fail_a_tr = httpx.MockTransport(_fail_async)
    fail_a_mount = httpx.MockTransport(_fail_async)

    with httpx.Client(
        transport=fail_s_tr,
        mounts={"https://bypass.example.test": None, "https://": fail_s_mount},
        trust_env=False,
    ) as r_sc:
        async with httpx.AsyncClient(
            transport=fail_a_tr,
            mounts={"https://bypass.example.test": None, "https://": fail_a_mount},
            trust_env=False,
        ) as r_ac:
            async with tape(cas_path, mode=TapeMode.REPLAY, patch_httpx=False) as r_session:
                r_session.instrument(r_sc)
                r_session.instrument(r_ac)
                assert r_sc.get("https://mounted.example.test/m").json()["via"] == "sync_mount"
                assert r_sc.get("https://bypass.example.test/b").json()["via"] == "sync_default"
                assert (await r_ac.get("https://mounted.example.test/am")).json()[
                    "via"
                ] == "async_mount"
                assert (await r_ac.get("https://bypass.example.test/ab")).json()[
                    "via"
                ] == "async_default"
                r_session.assert_call_count(4)


@pytest.mark.asyncio
async def test_sync_and_async_proxy_record_and_replay(tmp_path: Path) -> None:
    cas_path = tmp_path / "proxy.tape.json"
    proxy_hits = 0

    class _ProxyHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal proxy_hits
            proxy_hits += 1
            body = json.dumps({"proxied": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ProxyHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        proxy_url = f"http://127.0.0.1:{port}"
        with httpx.Client(proxy=proxy_url, trust_env=False) as sc:
            async with httpx.AsyncClient(proxy=proxy_url, trust_env=False) as ac:
                async with tape(cas_path, mode=TapeMode.RECORD, patch_httpx=False) as session:
                    session.instrument(sc)
                    session.instrument(ac)
                    r1 = sc.post("http://llm.example.test/sync", json={"q": "1"})
                    r2 = await ac.post("http://llm.example.test/async", json={"q": "2"})
                    assert r1.json() == {"proxied": "http://llm.example.test/sync"}
                    assert r2.json() == {"proxied": "http://llm.example.test/async"}
                    session.assert_call_count(2)
            await asyncio.sleep(0.05)
        assert proxy_hits == 2
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    # Offline replay against unreachable proxy port proves proxy mount is intercepted
    dead_proxy = "http://127.0.0.1:9"
    with httpx.Client(proxy=dead_proxy, trust_env=False) as r_sc:
        async with httpx.AsyncClient(proxy=dead_proxy, trust_env=False) as r_ac:
            async with tape(cas_path, mode=TapeMode.REPLAY, patch_httpx=False) as r_session:
                r_session.instrument(r_sc)
                r_session.instrument(r_ac)
                assert r_sc.post("http://llm.example.test/sync", json={"q": "1"}).json() == {
                    "proxied": "http://llm.example.test/sync"
                }
                assert (
                    await r_ac.post("http://llm.example.test/async", json={"q": "2"})
                ).json() == {"proxied": "http://llm.example.test/async"}
                r_session.assert_call_count(2)


@pytest.mark.asyncio
async def test_out_of_order_restore_splices_transport_and_mount_chains(tmp_path: Path) -> None:
    sync_default = httpx.MockTransport(lambda _r: httpx.Response(200, json={"ok": "sd"}))
    sync_mount = httpx.MockTransport(lambda _r: httpx.Response(200, json={"ok": "sm"}))

    async def _ad(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": "ad"})

    async def _am(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": "am"})

    async_default = httpx.MockTransport(_ad)
    async_mount = httpx.MockTransport(_am)

    sdk_holder = SimpleNamespace(
        sync_client=httpx.Client(
            transport=sync_default,
            mounts={"https://bypass.example.test": None, "https://": sync_mount},
            trust_env=False,
        ),
        async_client=httpx.AsyncClient(
            transport=async_default,
            mounts={"https://bypass.example.test": None, "https://": async_mount},
            trust_env=False,
        ),
    )
    sc = sdk_holder.sync_client
    ac = sdk_holder.async_client
    orig_sc_mounts = dict(sc._mounts)
    orig_ac_mounts = dict(ac._mounts)

    try:
        async with tape(tmp_path / "s1.tape.json", mode=TapeMode.RECORD, patch_httpx=False) as s1:
            async with tape(
                tmp_path / "s2.tape.json",
                mode=TapeMode.RECORD,
                patch_httpx=False,
                ignore_hosts=["passthrough.example.test"],
            ) as s2:
                h1 = instrument_sdk_client(sdk_holder, s1)
                h2 = instrument_sdk_client(sdk_holder, s2)

                # Restore h1 BEFORE h2 (out-of-order)
                h1.restore()
                assert h1.restored
                h2_before = h2.restored
                assert not h2_before

                # Ignored by s2: if h1 remained in w2._upstream, s1 would still record!
                assert sc.get("http://passthrough.example.test/p").json() == {"ok": "sd"}
                assert sc.get("https://passthrough.example.test/p").json() == {"ok": "sm"}
                assert (await ac.get("http://passthrough.example.test/p")).json() == {"ok": "ad"}
                assert (await ac.get("https://passthrough.example.test/p")).json() == {"ok": "am"}
                assert sc.get("https://mounted.example.test/1").json() == {"ok": "sm"}
                assert sc.get("https://bypass.example.test/1").json() == {"ok": "sd"}
                assert (await ac.get("https://mounted.example.test/1")).json() == {"ok": "am"}
                assert (await ac.get("https://bypass.example.test/1")).json() == {"ok": "ad"}

                # h1 was unlinked so s1 recorded nothing; h2 recorded the 4 non-ignored calls
                s1.assert_call_count(0)
                s2.assert_call_count(4)

                # Now restore h2 and verify original MockTransport restored on _transport & _mounts
                h2.restore()
                h2_after = h2.restored
                assert h2_after
                assert sc._transport is sync_default
                assert ac._transport is async_default
                assert sc._mounts == orig_sc_mounts
                assert ac._mounts == orig_ac_mounts

                # Subsequent calls record to neither session
                assert sc.get("https://mounted.example.test/2").json() == {"ok": "sm"}
                assert (await ac.get("https://bypass.example.test/2")).json() == {"ok": "ad"}
                s1.assert_call_count(0)
                s2.assert_call_count(4)
    finally:
        sc.close()
        await ac.aclose()
        await asyncio.sleep(0.05)

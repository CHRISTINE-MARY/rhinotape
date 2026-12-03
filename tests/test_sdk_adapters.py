"""Tests for Wave 24 direct per-instance httpx and duck-typed SDK client instrumentation."""

from __future__ import annotations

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

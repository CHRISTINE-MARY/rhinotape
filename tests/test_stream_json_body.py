"""client.stream() against a plain JSON endpoint must record a parsed JSON body (#21)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator

import httpx

from rhinotape import MemoryCassetteStore, TapeMode, TapeSession
from rhinotape.transport import AsyncTapeTransport, TapeTransport

URL = "https://api.openai.com/v1/chat/completions"
PAYLOAD = {
    "id": "c1",
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


class _Stream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self) -> Iterator[bytes]:
        yield self._data[:10]
        yield self._data[10:]

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self:
            yield chunk


def _handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        stream=_Stream(json.dumps(PAYLOAD).encode()),
    )


def _check(session: TapeSession) -> None:
    (interaction,) = session.interactions
    assert interaction.response.body_encoding == "json"
    assert interaction.response.body == PAYLOAD
    assert interaction.response.stream_chunks is None
    assert interaction.llm.text == "Hello!"
    assert interaction.llm.usage.total_tokens == 15


def test_sync_stream_of_json_object_is_recorded_as_json() -> None:
    store = MemoryCassetteStore()
    with TapeSession("s.tape.json", mode=TapeMode.RECORD, store=store) as session:
        transport = TapeTransport(session, httpx.MockTransport(_handler))
        with (
            httpx.Client(transport=transport) as client,
            client.stream("POST", URL, json={}) as response,
        ):
            assert json.loads(response.read()) == PAYLOAD
        _check(session)


def test_async_stream_of_json_object_is_recorded_as_json() -> None:
    async def run() -> None:
        store = MemoryCassetteStore()
        with TapeSession("a.tape.json", mode=TapeMode.RECORD, store=store) as session:
            transport = AsyncTapeTransport(session, httpx.MockTransport(_handler))
            async with (
                httpx.AsyncClient(transport=transport) as client,
                client.stream("POST", URL, json={}) as response,
            ):
                assert json.loads(await response.aread()) == PAYLOAD
            _check(session)

    asyncio.run(run())

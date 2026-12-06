"""Tests for TapeTestCaseMixin setUp cleanup, generic gzip bridge, and generator decorators."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import httpx

from rhinotape import CassetteBuilder
from rhinotape.integrations import (
    GenericHTTPRequest,
    GenericHTTPResponse,
    TapeConfig,
    TapeTestCaseMixin,
    current_session,
    handle_generic_request,
    handle_generic_request_async,
)


def test_unittest_mixin_cleans_up_session_when_subclass_setup_skips_or_raises(
    tmp_path: Path,
) -> None:
    class _SkipInSetUpTest(TapeTestCaseMixin, unittest.TestCase):
        tape_dir = tmp_path
        tape_mode = "record"

        def setUp(self) -> None:
            super().setUp()
            self.skipTest("skipping after TapeTestCaseMixin.setUp")

        def test_never_runs(self) -> None:
            pass

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_SkipInSetUpTest)
    result = unittest.TestResult()
    suite.run(result)
    assert len(result.skipped) == 1
    assert current_session() is None


def test_handle_generic_request_sync_and_async_accept_decoded_gzip_header_responses(
    tmp_path: Path,
) -> None:
    cfg = TapeConfig(mode="record", tape_dir=tmp_path)

    with cfg.session("generic_sync") as sess:
        resp = handle_generic_request(
            sess,
            GenericHTTPRequest(method="POST", url="https://api.openai.com/v1/chat/completions"),
            lambda _req: GenericHTTPResponse(
                status_code=200,
                headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                body=b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}',
            ),
        )
        assert resp.status_code == 200
        assert b'"ok"' in resp.body

    async def _run_async() -> None:
        async with cfg.session("generic_async") as asess:

            async def _async_sender(_req: GenericHTTPRequest) -> GenericHTTPResponse:
                return GenericHTTPResponse(
                    status_code=200,
                    headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
                    body=b'{"ok":true}',
                )

            aresp = await handle_generic_request_async(
                asess,
                GenericHTTPRequest(method="GET", url="https://api.openai.com/v1/models"),
                _async_sender,
            )
            assert aresp.status_code == 200
            assert aresp.body == b'{"ok":true}'

    asyncio.run(_run_async())


def test_tape_config_decorator_keeps_session_open_across_sync_and_async_generators(
    tmp_path: Path,
) -> None:
    cass_path = tmp_path / "gen.tape.json"
    CassetteBuilder(cass_path).add_openai_chat("hello", reply="streamed item").save()
    cfg = TapeConfig(mode="replay", tape_dir=tmp_path, allow_playback_repeats=True)

    @cfg.decorator(cass_path)
    def _sync_gen() -> Iterator[str]:
        assert current_session() is not None
        with httpx.Client() as client:
            r = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            )
            yield r.json()["choices"][0]["message"]["content"]
        assert current_session() is not None

    assert list(_sync_gen()) == ["streamed item"]
    assert current_session() is None

    @cfg.decorator(cass_path)
    async def _async_gen() -> AsyncIterator[str]:
        assert current_session() is not None
        yield "async-ok"
        assert current_session() is not None

    async def _consume_async() -> list[str]:
        return [item async for item in _async_gen()]

    assert asyncio.run(_consume_async()) == ["async-ok"]
    assert current_session() is None

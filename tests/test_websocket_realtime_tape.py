"""Tests for Wave 17 bidirectional WebSocket / Realtime API session tape."""

from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    TapeAssertionError,
    TapeError,
    TapeNotFoundError,
    UnmatchedRequestError,
    WSCassette,
    WSFrame,
    WSRealtimeSummary,
    summarize_ws_realtime,
    ws_tape,
)


class _FakeLiveWebSocket:
    def __init__(self, script_recvs: list[str | bytes]) -> None:
        self.sent: list[str | bytes] = []
        self._recvs: deque[str | bytes] = deque(script_recvs)
        self.closed = False

    async def send(self, data: str | bytes) -> None:
        self.sent.append(data)

    async def recv(self) -> str | bytes:
        if not self._recvs:
            raise EOFError("done")
        return self._recvs.popleft()

    async def close(self) -> None:
        self.closed = True


def test_ws_realtime_record_replay_encrypted_signed_and_gemini(tmp_path: Path) -> None:
    async def _run() -> None:
        enc_path = tmp_path / "realtime.ws.tape.json.enc"
        audio_b64 = base64.b64encode(b"\x01\x02\x03\x04").decode("ascii")
        server_script: list[str | bytes] = [
            json.dumps({"type": "session.created", "session": {"model": "gpt-4o"}}),
            json.dumps({"type": "response.audio_transcript.delta", "delta": "Hello "}),
            json.dumps({"type": "response.audio_transcript.delta", "delta": "user_<ok>."}),
            json.dumps({"type": "response.audio.delta", "delta": audio_b64}),
            json.dumps(
                {
                    "type": "response.function_call_arguments.done",
                    "name": "lookup_order",
                    "call_id": "call_1",
                    "arguments": '{"id": 42}',
                }
            ),
            json.dumps(
                {
                    "type": "response.done",
                    "response": {"usage": {"input_tokens": 100, "output_tokens": 40}},
                }
            ),
        ]

        live_ws = _FakeLiveWebSocket(server_script)

        async def fake_connect(target_url: str) -> _FakeLiveWebSocket:
            assert "wss://" in target_url
            return live_ws

        # 1. Record mode with PII redaction, encryption, and HMAC signing
        async with ws_tape(
            enc_path,
            url="wss://api.openai.com/v1/realtime?api_key=sk-secret&model=gpt-4o",
            mode="record",
            connect=fake_connect,
            redact_pii=["email"],
            encryption_key="ws-enc-key",
            signing_key="ws-sig-key",
        ) as ws:
            await ws.send_json(
                {
                    "type": "conversation.item.create",
                    "event_id": "ev-live-111",
                    "item": {"text": "Check order for alice@example.com"},
                }
            )
            await ws.send(b"\xaa\xbb")
            received: list[Any] = []
            async for msg in ws:
                if isinstance(msg, bytes):
                    received.append(msg)
                else:
                    received.append(json.loads(msg))
            assert len(received) == 6
            ws.assert_transcript_contains("Hello user_<ok>.")
            ws.assert_tool_called("lookup_order")

        # Cassette on disk is encrypted & scrubbed of raw email and api_key
        raw_disk = enc_path.read_text(encoding="utf-8")
        assert "alice@example.com" not in raw_disk and "sk-secret" not in raw_disk
        loaded = WSCassette.load(enc_path, encryption_key="ws-enc-key")
        assert loaded.verify_signature("ws-sig-key") is True
        assert "sk-secret" not in loaded.url
        assert loaded.summary.audio_bytes_sent == 2 and loaded.summary.audio_bytes_received == 4
        assert loaded.summary.estimated_cost_usd > 0.0

        # 2. Offline replay mode with DIFFERENT event_id (ignored dynamically)
        async with ws_tape(
            enc_path,
            mode="replay",
            redact_pii=["email"],
            encryption_key="ws-enc-key",
        ) as rep:
            await rep.send_json(
                {
                    "type": "conversation.item.create",
                    "event_id": "ev-replay-999",
                    "item": {"text": "Check order for alice@example.com"},
                }
            )
            await rep.send(b"\xaa\xbb")
            first = await rep.receive_json()
            assert first["type"] == "session.created"
            rest = [m async for m in rep]
            assert len(rest) == 5
            rep.assert_transcript_contains("Hello")
            rep.assert_tool_called("lookup_order")
            rep.assert_cost_under(1.0)
            with pytest.raises(TapeAssertionError):
                rep.assert_tool_called("missing_tool")
            with pytest.raises(TapeAssertionError):
                rep.assert_cost_under(0.0)

        # 3. Strict outbound mismatch & missing file error
        async with ws_tape(enc_path, mode="once", encryption_key="ws-enc-key") as mismatch_ws:
            with pytest.raises(UnmatchedRequestError):
                await mismatch_ws.send_json({"type": "wrong_event"})

        with pytest.raises(TapeNotFoundError):
            async with ws_tape(tmp_path / "missing.ws.json", mode="replay"):
                pass

        with pytest.raises(TapeError):
            async with ws_tape(tmp_path / "rec_no_conn.ws.json", mode="record"):
                pass

    asyncio.run(_run())


def test_gemini_live_ws_summary_and_gzip_roundtrip(tmp_path: Path) -> None:
    audio_in = base64.b64encode(b"123456").decode("ascii")
    audio_out = base64.b64encode(b"abcdef").decode("ascii")
    frames = [
        WSFrame(
            direction="send", opcode="text", payload={"setup": {"model": "models/gemini-2.5-flash"}}
        ),
        WSFrame(
            direction="send",
            opcode="text",
            payload={
                "realtimeInput": {"mediaChunks": [{"mimeType": "audio/pcm", "data": audio_in}]}
            },
        ),
        WSFrame(
            direction="recv",
            opcode="text",
            payload={
                "serverContent": {
                    "modelTurn": {
                        "parts": [
                            {"text": "Hi from Gemini!"},
                            {"inlineData": {"mimeType": "audio/pcm", "data": audio_out}},
                        ]
                    }
                },
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 25},
            },
        ),
        WSFrame(
            direction="recv",
            opcode="text",
            payload={
                "toolCall": {
                    "functionCalls": [{"name": "search", "id": "fc1", "args": {"q": "hi"}}]
                }
            },
        ),
    ]
    summary = summarize_ws_realtime(
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent",
        frames,
    )
    assert isinstance(summary, WSRealtimeSummary)
    assert summary.provider == "gemini"
    assert summary.model == "gemini-2.5-flash"
    assert summary.transcript_text == "Hi from Gemini!"
    assert summary.tool_calls[0].name == "search"
    assert summary.audio_bytes_sent == 6 and summary.audio_bytes_received == 6

    gz_path = tmp_path / "gem.ws.tape.json.gz"
    cas = WSCassette(path=gz_path, url="wss://generativelanguage.googleapis.com/ws", frames=frames)
    cas.save()
    reloaded = WSCassette.load(gz_path)
    assert reloaded.summary.transcript_text == "Hi from Gemini!"
    assert reloaded.to_dict()["ws_schema_version"] == 1

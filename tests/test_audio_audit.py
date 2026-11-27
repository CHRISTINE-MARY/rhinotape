"""Tests for STT, TTS, and chat-audio WAV duration parser and RTF latency profiler."""

from __future__ import annotations

import base64
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

import rhinotape
from rhinotape.audio_audit import audit_audio_interactions, parse_wav_duration_seconds
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
)
from rhinotape.scrubbing import fingerprint_request
from rhinotape.session import tape


def _make_wav_bytes(duration_seconds: float = 1.0, sample_rate: int = 8000) -> bytes:
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    num_samples = int(round(sample_rate * duration_seconds))
    data_size = num_samples * block_align
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
    )
    data_chunk = struct.pack("<4sI", b"data", data_size) + (b"\x00" * data_size)
    riff_size = 4 + len(fmt_chunk) + len(data_chunk)
    return struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE") + fmt_chunk + data_chunk


def _make_interaction(
    *,
    url: str,
    req_body: Any,
    resp_body: Any,
    latency_ms: float = 100.0,
    status_code: int = 200,
    req_encoding: str = "json",
    resp_encoding: str = "json",
) -> Interaction:
    headers = {"content-type": "application/json"}
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers=headers,
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body, headers=headers),
            body_encoding=req_encoding,
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers=headers,
            body=resp_body,
            body_encoding=resp_encoding,
        ),
        latency_ms=latency_ms,
    )


def test_parse_wav_duration_seconds_exact() -> None:
    wav_1s = _make_wav_bytes(1.0)
    assert parse_wav_duration_seconds(wav_1s) == pytest.approx(1.0, rel=1e-4)
    wav_half = _make_wav_bytes(0.5)
    assert parse_wav_duration_seconds(wav_half) == pytest.approx(0.5, rel=1e-4)
    assert parse_wav_duration_seconds(b"not-a-wav-file") is None


def test_healthy_stt_tts_and_chat_audio_pass(tmp_path: Path) -> None:
    wav_b64 = base64.b64encode(_make_wav_bytes(1.0)).decode("ascii")
    stt_i = _make_interaction(
        url="https://api.openai.com/v1/audio/transcriptions",
        req_body={"model": "whisper-1", "data": wav_b64},
        resp_body={"text": "System latency looks healthy."},
        latency_ms=250.0,
    )
    tts_i = _make_interaction(
        url="https://api.openai.com/v1/audio/speech",
        req_body={"model": "tts-1", "input": "Hello world"},
        resp_body=wav_b64,
        resp_encoding="base64",
        latency_ms=300.0,
    )
    chat_i = _make_interaction(
        url="https://api.openai.com/v1/chat/completions",
        req_body={
            "model": "gpt-4o-audio-preview",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {"data": wav_b64, "format": "wav"},
                        }
                    ],
                }
            ],
        },
        resp_body={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "audio": {"data": wav_b64, "transcript": "Acknowledged!"},
                    }
                }
            ]
        },
        latency_ms=400.0,
    )
    cas = Cassette(path=tmp_path / "audio_ok.tape.json", interactions=[stt_i, tts_i, chat_i])
    rep = audit_audio_interactions(cas, max_rtf=1.0, max_tts_latency_ms=2000.0)
    assert rep.passed is True
    assert rep.audio_turns == 3
    assert rep.total_duration_seconds == pytest.approx(4.0, rel=1e-3)
    assert rep.max_observed_rtf == pytest.approx(0.30, rel=1e-2)


def test_aud001_empty_stt_transcript_detected(tmp_path: Path) -> None:
    wav_b64 = base64.b64encode(_make_wav_bytes(1.0)).decode("ascii")
    inter = _make_interaction(
        url="https://api.openai.com/v1/audio/transcriptions",
        req_body={"model": "whisper-1", "data": wav_b64},
        resp_body={"text": "   "},
        latency_ms=120.0,
    )
    rep = audit_audio_interactions(Cassette(path=tmp_path / "aud1.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert rep.issues[0].rule_id == "AUD001"


def test_aud002_empty_tts_audio_detected(tmp_path: Path) -> None:
    inter = _make_interaction(
        url="https://api.openai.com/v1/audio/speech",
        req_body={"model": "tts-1", "input": "Hi"},
        resp_body=None,
        resp_encoding="empty",
        latency_ms=100.0,
    )
    rep = audit_audio_interactions(Cassette(path=tmp_path / "aud2.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert rep.issues[0].rule_id == "AUD002"


def test_aud003_missing_chat_audio_transcript_detected(tmp_path: Path) -> None:
    wav_b64 = base64.b64encode(_make_wav_bytes(1.0)).decode("ascii")
    inter = _make_interaction(
        url="https://api.openai.com/v1/chat/completions",
        req_body={
            "model": "gpt-4o-audio-preview",
            "messages": [{"role": "user", "content": "Say hi"}],
        },
        resp_body={
            "choices": [
                {"message": {"role": "assistant", "audio": {"data": wav_b64, "transcript": ""}}}
            ]
        },
        latency_ms=150.0,
    )
    rep = audit_audio_interactions(Cassette(path=tmp_path / "aud3.tape.json", interactions=[inter]))
    assert rep.passed is False
    assert rep.issues[0].rule_id == "AUD003"


def test_aud004_rtf_and_tts_latency_slo_breach(tmp_path: Path) -> None:
    wav_b64 = base64.b64encode(_make_wav_bytes(1.0)).decode("ascii")
    slow_stt = _make_interaction(
        url="https://api.openai.com/v1/audio/transcriptions",
        req_body={"model": "whisper-1", "data": wav_b64},
        resp_body={"text": "ok"},
        latency_ms=2500.0,
    )
    slow_tts = _make_interaction(
        url="https://api.openai.com/v1/audio/speech",
        req_body={"model": "tts-1", "input": "Hello"},
        resp_body=wav_b64,
        resp_encoding="base64",
        latency_ms=6000.0,
    )
    rep = audit_audio_interactions(
        Cassette(path=tmp_path / "aud4.tape.json", interactions=[slow_stt, slow_tts]),
        max_rtf=1.0,
        max_tts_latency_ms=5000.0,
    )
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues] == ["AUD004", "AUD004"]


def test_audio_session_assertion_cli_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wav_b64 = base64.b64encode(_make_wav_bytes(1.0)).decode("ascii")
    cas_path = tmp_path / "session_aud.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_interaction(
                url="https://api.openai.com/v1/audio/transcriptions",
                req_body={"model": "whisper-1", "data": wav_b64},
                resp_body={"text": "ok"},
                latency_ms=1800.0,
            )
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/audio/transcriptions", json={"model": "whisper-1"}
            )
        with pytest.raises(TapeAssertionError, match="AUD004"):
            session.assert_audio_slo(max_rtf=1.0)

    assert cli_main(["audio-audit", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "AUD004"

    for sym in (
        "AudioAuditIssue",
        "AudioAuditReport",
        "AudioTurnMetrics",
        "audit_audio_interactions",
        "parse_wav_duration_seconds",
        "render_audio_markdown",
        "render_audio_text",
    ):
        assert sym in rhinotape.__all__

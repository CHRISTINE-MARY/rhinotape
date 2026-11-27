"""Tests for WebSocket Realtime voice barge-in, turn-taking latency, and closure auditor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    TapeAssertionError,
    WSCassette,
    WSFrame,
    audit_realtime_session,
    render_realtime_markdown,
    render_realtime_text,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _ws(tmp_path: Path, name: str, frames: list[WSFrame]) -> WSCassette:
    return WSCassette(path=tmp_path / name, url="wss://api.openai.com/v1/realtime", frames=frames)


def _ev(direction: str, ev_type: str, *, delay_ms: float = 0.0, **extra: object) -> WSFrame:
    return WSFrame(
        direction=direction,
        opcode="text",
        payload={"type": ev_type, **extra},
        delay_ms=delay_ms,
    )


def test_clean_voice_turn_and_handled_barge_in_pass(tmp_path: Path) -> None:
    cas = _ws(
        tmp_path,
        "clean.ws.json",
        [
            _ev("send", "input_audio_buffer.speech_stopped", delay_ms=10),
            _ev("recv", "response.created", delay_ms=120),
            _ev("recv", "response.audio.delta", delay_ms=180, delta="AA=="),
            _ev("send", "input_audio_buffer.speech_started", delay_ms=50),
            _ev("send", "response.cancel", delay_ms=15),
            _ev("send", "conversation.item.truncate", delay_ms=5),
            _ev("recv", "response.cancelled", delay_ms=10),
        ],
    )
    rep = audit_realtime_session(cas, strict_latency=True)
    assert rep.passed is True
    assert rep.sessions_checked == 1
    assert rep.barge_in_events == 1
    assert rep.max_turnaround_ms == 300.0
    assert rep.issues == []


def test_rtm001_detects_unhandled_barge_in_streaming_audio(tmp_path: Path) -> None:
    cas = _ws(
        tmp_path,
        "barge_in.ws.json",
        [
            _ev("recv", "response.created"),
            _ev("recv", "response.audio.delta"),
            _ev("send", "input_audio_buffer.speech_started"),
            _ev("recv", "response.audio.delta"),
            _ev("recv", "response.audio.delta"),
            _ev("recv", "response.audio.delta"),
            _ev("recv", "response.done"),
        ],
    )
    rep = audit_realtime_session(cas, max_post_barge_in_deltas=2)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "RTM001"


def test_rtm002_detects_dangling_unclosed_response(tmp_path: Path) -> None:
    cas = _ws(
        tmp_path,
        "unclosed.ws.json",
        [
            _ev("recv", "response.created"),
            _ev("recv", "response.text.delta", delta="hi"),
        ],
    )
    rep = audit_realtime_session(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "RTM002"


def test_rtm003_detects_server_error_event_frame(tmp_path: Path) -> None:
    cas = _ws(
        tmp_path,
        "err.ws.json",
        [_ev("recv", "error", error={"code": "rate_limit", "message": "Slow down"})],
    )
    rep = audit_realtime_session(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "RTM003"
    assert "Slow down" in rep.issues[0].detail


def test_rtm004_slow_turnaround_latency_warning_vs_strict(tmp_path: Path) -> None:
    cas = _ws(
        tmp_path,
        "slow.ws.json",
        [
            _ev("send", "input_audio_buffer.commit", delay_ms=10),
            _ev("recv", "response.audio.delta", delay_ms=2200),
            _ev("recv", "response.done", delay_ms=20),
        ],
    )
    rep_warn = audit_realtime_session(cas, max_turnaround_ms=1500.0)
    assert rep_warn.passed is True
    assert rep_warn.max_turnaround_ms == 2200.0
    assert rep_warn.issues[0].rule_id == "RTM004"
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_realtime_session(cas, max_turnaround_ms=1500.0, strict_latency=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"


def test_gemini_live_interrupted_and_turn_complete_pass(tmp_path: Path) -> None:
    cas = _ws(
        tmp_path,
        "gemini.ws.json",
        [
            WSFrame(
                direction="recv",
                opcode="text",
                payload={"serverContent": {"modelTurn": {"parts": []}}},
            ),
            WSFrame(
                direction="recv",
                opcode="text",
                payload={"serverContent": {"interrupted": True, "turnComplete": True}},
            ),
        ],
    )
    rep = audit_realtime_session(cas)
    assert rep.passed is True
    assert rep.issues == []


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    cas = _ws(tmp_path, "dir.ws.tape.json", [_ev("recv", "response.created")])
    cas.save()

    rep = audit_realtime_session(tmp_path)
    assert rep.passed is False
    assert "RTM002" in render_realtime_text(rep)
    assert "| `RTM002`" in render_realtime_markdown(rep)
    assert audit_realtime_session(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_realtime_session(tmp_path / "missing.ws.tape.json")


def test_cli_realtime_audit_json_markdown_and_invalid_args(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = _ws(
        tmp_path,
        "cli.ws.tape.json",
        [
            _ev("send", "input_audio_buffer.commit"),
            _ev("recv", "response.audio.delta", delay_ms=900),
            _ev("recv", "response.done"),
        ],
    )
    cas.save()
    capsys.readouterr()
    assert (
        cli_main(
            [
                "realtime-audit",
                str(cas.path),
                "--max-turnaround-ms",
                "500",
                "--strict-latency",
                "--json",
            ]
        )
        == 1
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "rtm.md"
    assert cli_main(["realtime-audit", str(cas.path), "--markdown", "-o", str(out_md)]) == 0
    assert "## WebSocket Realtime Voice & Barge-In Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )
    assert cli_main(["realtime-audit", str(cas.path), "--max-turnaround-ms", "0"]) == 1


def test_ws_cassette_assert_healthy_realtime(tmp_path: Path) -> None:
    bad = _ws(tmp_path, "bad_ws.ws.json", [_ev("recv", "response.created")])
    with pytest.raises(TapeAssertionError, match="RTM002"):
        bad.assert_healthy_realtime()

    good = _ws(
        tmp_path,
        "good_ws.ws.json",
        [_ev("recv", "response.created"), _ev("recv", "response.done")],
    )
    good.assert_healthy_realtime()

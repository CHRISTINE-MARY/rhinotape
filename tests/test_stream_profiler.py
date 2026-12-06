"""Tests for SSE streaming fidelity, inter-chunk jitter, stall, and framing profiler."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    StreamProfileReport,
    TapeAssertionError,
    TapeMode,
    profile_streams,
    render_stream_profile_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_healthy_openai_stream_profile(tmp_path: Path) -> None:
    cas_path = tmp_path / "healthy_stream.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat("Stream hello", reply="Hello streaming world!", stream=True)
        .build()
    )
    inter = cas.interactions[0]
    assert inter.response.stream_chunks is not None
    delays = tuple(25.0 for _ in inter.response.stream_chunks)
    cas.interactions[0] = replace(
        inter,
        response=replace(inter.response, chunk_delays_ms=delays),
    )
    cas.save()

    rep = profile_streams(cas_path, stall_threshold_ms=200.0, max_ttft_ms=100.0)
    assert isinstance(rep, StreamProfileReport)
    assert rep.passed is True
    assert rep.stream_calls == 1
    assert rep.total_stalls == 0
    assert rep.malformed_frames == 0
    assert rep.missing_terminators == 0
    assert rep.turns[0].p95_gap_ms == 25.0
    assert "PASS" in render_stream_profile_markdown(rep)


def test_detects_mid_stream_stall_and_session_assertion(tmp_path: Path) -> None:
    cas_path = tmp_path / "stall_stream.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat("Tell story", reply="Once upon a time", stream=True)
        .build()
    )
    inter = cas.interactions[0]
    assert inter.response.stream_chunks is not None
    delays = [20.0 for _ in inter.response.stream_chunks]
    if len(delays) >= 3:
        delays[2] = 950.0
    cas.interactions[0] = replace(
        inter,
        response=replace(inter.response, chunk_delays_ms=tuple(delays)),
    )
    cas.save()

    rep = profile_streams(cas_path, stall_threshold_ms=400.0)
    assert rep.passed is False
    assert rep.total_stalls >= 1
    assert rep.turns[0].max_gap_ms == 950.0

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Tell story"}]},
            )
        with pytest.raises(TapeAssertionError, match="stall"):
            session.assert_no_stream_stalls(max_gap_ms=400.0)


def test_detects_malformed_sse_and_missing_terminator(tmp_path: Path) -> None:
    cas_path = tmp_path / "broken_stream.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("Broken", reply="Partial", stream=True).build()
    inter = cas.interactions[0]
    broken_chunks = (
        'data: {"choices":[{"index":0,"delta":{"content":"Par"},"finish_reason":null}]}\n\n',
        "data: {broken_json\n\n",
    )
    cas.interactions[0] = replace(
        inter,
        response=replace(inter.response, stream_chunks=broken_chunks, chunk_delays_ms=(15.0, 30.0)),
    )
    cas.save()

    rep = profile_streams(cas_path)
    assert rep.passed is False
    assert rep.malformed_frames == 1
    assert rep.missing_terminators == 1


def test_stream_profile_cli_json_and_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_stream.tape.json"
    cas = CassetteBuilder(cas_path).add_openai_chat("Cut off", reply="Hi", stream=True).build()
    inter = cas.interactions[0]
    cas.interactions[0] = replace(
        inter,
        response=replace(
            inter.response,
            stream_chunks=('data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',),
            chunk_delays_ms=(80.0,),
        ),
    )
    cas.save()

    rc_warn = main(["stream-profile", str(cas_path), "--json"])
    assert rc_warn == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["missing_terminators"] == 1

    rc_strict = main(["stream-profile", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "profile_streams" in rhinotape.__all__


# Builder fixtures exercise the public profiler with complete and truncated streams.
@pytest.mark.parametrize("method", ["add_openai_responses", "add_cohere_chat"])
def test_provider_stream_completion_and_truncation(method: str) -> None:
    builder = CassetteBuilder()
    getattr(builder, method)("Hello", reply="Hello world", stream=True)
    cas = builder.build()
    assert profile_streams(cas).passed
    inter = cas.interactions[0]
    chunks = inter.response.stream_chunks
    assert chunks is not None and len(chunks) > 1
    cas.interactions[0] = replace(
        inter, response=replace(inter.response, stream_chunks=chunks[:-1], chunk_delays_ms=None)
    )
    report = profile_streams(cas)
    assert report.missing_terminators == 1
    assert not report.passed


@pytest.mark.parametrize(
    "event", ["response.completed", "response.failed", "response.incomplete", "message-end"]
)
@pytest.mark.parametrize("form", ["event", "data"])
def test_terminal_event_forms(event: str, form: str) -> None:
    # A terminal event can be carried by the SSE name or by its JSON type.
    from rhinotape.stream_profile import _inspect_sse_framing

    frame = f"event: {event}\n\n" if form == "event" else f'data: {{"type":"{event}"}}\n\n'
    assert _inspect_sse_framing([frame]) == (0, False)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        ("response.created", "response.completed"),
        ("response.output_text.delta", "response.failed"),
        ("response.output_text.delta", "response.incomplete"),
        ("message-start", "message-end"),
        ("content-delta", "message-end"),
    ],
)
@pytest.mark.parametrize("form", ["event", "data"])
def test_terminal_events_distinguish_complete_and_truncated_streams(
    start: str, end: str, form: str
) -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    def frame(event: str) -> str:
        if form == "event":
            return f"event: {event}\ndata: {{}}\n\n"
        return f'data: {{"type": "{event}"}}\n\n'

    stream = frame(start) + frame(end)
    # Network chunks need not align with event or JSON boundaries.
    chunks = [stream[:9], stream[9:25], stream[25:]]
    assert _inspect_sse_framing(chunks) == (0, False)
    assert _inspect_sse_framing([frame(start)]) == (0, True)


def test_terminal_event_does_not_hide_malformed_frame() -> None:
    # A clean end marker must not conceal a malformed earlier frame.
    from rhinotape.stream_profile import _inspect_sse_framing

    assert _inspect_sse_framing(
        ["data: {bad json}\n\n", 'data: {"type":"response.completed"}\n\n']
    ) == (1, False)


@pytest.mark.parametrize("event", ["tool-call-start", "tool-call-delta", "tool-call-end"])
def test_cohere_tool_event_without_message_end_is_truncated(event: str) -> None:
    from rhinotape.stream_profile import _inspect_sse_framing

    assert _inspect_sse_framing([f"event: {event}\n\n"]) == (0, True)

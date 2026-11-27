"""Tests for agent runaway circuit-breaker simulator and prevented-spend analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.circuit_breaker import CircuitBreakerPolicy, simulate_circuit_breaker
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.session import tape


def test_healthy_trace_stays_closed(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "healthy_cb.tape.json")
        .add_openai_chat("Turn 1", reply="ok", input_tokens=100, output_tokens=50, latency_ms=20.0)
        .add_openai_chat(
            "Turn 2", reply="done", input_tokens=150, output_tokens=40, latency_ms=25.0
        )
        .build()
    )
    report = simulate_circuit_breaker(cas)
    assert report.passed is True
    assert report.state == "CLOSED"
    assert report.trip is None
    assert report.executed_turns == 2
    assert report.prevented_turns == 0
    assert report.prevented_cost_usd == 0.0


def test_cost_cap_trips_and_calculates_prevented_spend(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "cost_trip.tape.json")
        .add_openai_chat("T1", reply="a", model="gpt-4o", input_tokens=1000, output_tokens=500)
        .add_openai_chat("T2", reply="b", model="gpt-4o", input_tokens=1000, output_tokens=500)
        .add_openai_chat("T3", reply="c", model="gpt-4o", input_tokens=2000, output_tokens=1000)
        .add_openai_chat("T4", reply="d", model="gpt-4o", input_tokens=2000, output_tokens=1000)
        .build()
    )
    first_cost = cas.interactions[0].llm.estimated_cost_usd
    assert first_cost > 0
    policy = CircuitBreakerPolicy(max_cumulative_cost_usd=first_cost * 1.5)
    report = simulate_circuit_breaker(cas, policy=policy)
    assert report.passed is False
    assert report.state == "OPEN"
    assert report.trip is not None
    assert report.trip.reason_code == "CB_COST_CAP"
    assert report.trip.turn_index == 1
    assert report.executed_turns == 2
    assert report.prevented_turns == 2
    assert report.prevented_cost_usd == pytest.approx(
        cas.interactions[2].llm.estimated_cost_usd + cas.interactions[3].llm.estimated_cost_usd
    )
    assert report.prevented_tokens == 6000


def test_http_error_streak_trips_breaker(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "http_err.tape.json")
        .add_openai_chat("E1", status_code=503)
        .add_openai_chat("E2", status_code=502)
        .add_openai_chat("E3", status_code=500)
        .add_openai_chat("E4", status_code=500)
        .build()
    )
    report = simulate_circuit_breaker(cas, CircuitBreakerPolicy(max_consecutive_http_errors=3))
    assert report.passed is False
    assert report.trip is not None
    assert report.trip.reason_code == "CB_HTTP_ERROR_STREAK"
    assert report.executed_turns == 3
    assert report.prevented_turns == 1


def test_identical_tool_streak_trips_breaker(tmp_path: Path) -> None:
    tc = [{"name": "retry_lookup", "arguments": {"id": 99}}]
    cas = (
        CassetteBuilder(tmp_path / "loop_cb.tape.json")
        .add_openai_chat("1", tool_calls=tc)
        .add_openai_chat("2", tool_calls=tc)
        .add_openai_chat("3", tool_calls=tc)
        .add_openai_chat("4", tool_calls=tc)
        .build()
    )
    report = simulate_circuit_breaker(cas, CircuitBreakerPolicy(max_identical_tool_streak=3))
    assert report.passed is False
    assert report.trip is not None
    assert report.trip.reason_code == "CB_TOOL_LOOP_STREAK"
    assert report.executed_turns == 3
    assert report.prevented_turns == 1


def test_max_total_turns_trips_before_turn_executes(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "turns_cb.tape.json")
        .add_openai_chat("1", reply="ok")
        .add_openai_chat("2", reply="ok")
        .add_openai_chat("3", reply="ok")
        .build()
    )
    report = simulate_circuit_breaker(cas, CircuitBreakerPolicy(max_total_turns=2))
    assert report.passed is False
    assert report.trip is not None
    assert report.trip.reason_code == "CB_MAX_TURNS"
    assert report.trip.turn_index == 2
    assert report.executed_turns == 2
    assert report.prevented_turns == 1


def test_tape_session_assert_circuit_breaker(tmp_path: Path) -> None:
    loop_path = tmp_path / "session_cb.tape.json"
    tc = [{"name": "ping", "arguments": {}}]
    CassetteBuilder(loop_path).add_openai_chat("1", tool_calls=tc).add_openai_chat(
        "2", tool_calls=tc
    ).add_openai_chat("3", tool_calls=tc).save()

    with tape(loop_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            for _ in range(3):
                client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="CB_TOOL_LOOP_STREAK"):
            session.assert_circuit_breaker(max_identical_tool_streak=3)


def test_circuit_breaker_cli_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_cb.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("1", reply="a").add_openai_chat(
        "2", reply="b"
    ).add_openai_chat("3", reply="c").save()

    assert cli_main(["circuit-breaker", str(cas_path), "--max-turns", "2", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["state"] == "OPEN"
    assert out["prevented_turns"] == 1

    md_out = tmp_path / "cb.md"
    assert (
        cli_main(
            [
                "circuit-breaker",
                str(cas_path),
                "--max-turns",
                "2",
                "--warn-only",
                "--markdown",
                "-o",
                str(md_out),
            ]
        )
        == 0
    )
    assert "CB_MAX_TURNS" in md_out.read_text(encoding="utf-8")

    for sym in (
        "CircuitBreakerPolicy",
        "CircuitBreakerReport",
        "CircuitBreakerTrip",
        "render_circuit_breaker_markdown",
        "render_circuit_breaker_text",
        "simulate_circuit_breaker",
    ):
        assert sym in rhinotape.__all__

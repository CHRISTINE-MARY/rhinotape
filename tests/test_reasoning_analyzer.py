"""Tests for reasoning/thinking token efficiency, starvation, and circular loops."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    ReasoningReport,
    TapeAssertionError,
    TapeMode,
    analyze_reasoning,
    render_reasoning_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_healthy_vs_overthinking_and_starved_output(tmp_path: Path) -> None:
    cas_path = tmp_path / "reasoning_mix.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Compute 2+2",
        reply="2+2 equals 4 cleanly.",
        model="o3",
        thinking="Adding two small integers gives 4.",
        input_tokens=20,
        output_tokens=60,
        reasoning_tokens=30,
    )
    b.add_openai_chat(
        "Solve halting problem",
        reply="",
        model="o3",
        thinking=("Wait maybe try induction again on every step. " * 6),
        input_tokens=40,
        output_tokens=500,
        reasoning_tokens=500,
    )
    b.build().save()

    rep = analyze_reasoning(cas_path, max_reasoning_share=0.70, min_tokens_for_ratio=50)
    assert isinstance(rep, ReasoningReport)
    assert rep.passed is False
    assert rep.turns[0].reasoning_share == pytest.approx(0.5)
    assert rep.starved_turns == (1,)
    assert rep.overthinking_turns == (1,)
    assert rep.loop_turns == (1,)
    assert "Reasoning Efficiency" in render_reasoning_markdown(rep)


def test_session_assert_reasoning_efficiency(tmp_path: Path) -> None:
    ok_path = tmp_path / "reason_ok.tape.json"
    CassetteBuilder(ok_path).add_openai_chat(
        "Short puzzle",
        reply="The answer is clearly forty-two.",
        model="o4-mini",
        thinking="Simple deduction yields 42.",
        input_tokens=20,
        output_tokens=50,
        reasoning_tokens=20,
    ).build().save()

    with tape(ok_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "o4-mini",
                    "messages": [{"role": "user", "content": "Short puzzle"}],
                },
            )
        session.assert_reasoning_efficiency(max_reasoning_share=0.80)

    bad_path = tmp_path / "reason_bad.tape.json"
    CassetteBuilder(bad_path).add_anthropic_message(
        "Stuck",
        reply="Yes.",
        model="claude-3-7-sonnet",
        thinking=("Let me double check that step from first principles carefully. " * 12),
        input_tokens=30,
        output_tokens=220,
    ).build().save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.anthropic.com/v1/messages",
                json={"model": "claude-3-7-sonnet", "messages": []},
            )
        with pytest.raises(TapeAssertionError, match="(overthinking|circular thinking)"):
            session.assert_reasoning_efficiency(max_reasoning_share=0.50)


def test_reasoning_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_reason.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Hard question",
        reply="",
        model="o3",
        thinking="Checking...",
        output_tokens=150,
        reasoning_tokens=150,
    ).build().save()

    rc_json = main(["reasoning", str(cas_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["starved_turns"] == [0]
    assert payload["passed"] is False

    rc_strict = main(["reasoning", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "analyze_reasoning" in rhinotape.__all__

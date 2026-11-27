"""Tests for multi-turn conversation constraint and memory consistency verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    render_memory_check_markdown,
    render_memory_check_text,
    tape,
    verify_conversation_memory,
)
from rhinotape.cli import main


def test_compliant_multiturn_conversation_passes(tmp_path: Path) -> None:
    cas = tmp_path / "ok.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        [
            {"role": "system", "content": "Never mention 'CompetitorX'. Max 20 words."},
            {"role": "user", "content": "Respond in JSON only without code blocks."},
        ],
        reply='{"status": "ready", "note": "concise reply"}',
    )
    b.add_openai_chat(
        [{"role": "user", "content": "Give the budget status."}],
        reply='{"budget_ok": true}',
    )
    b.save(cas)

    rep = verify_conversation_memory(cas)
    assert rep.passed is True
    assert rep.turns_checked == 2
    assert rep.constraints_extracted == 4
    assert rep.violations == ()
    assert "Conversation Memory Consistency: PASS" in render_memory_check_text(rep)


def test_detects_forbidden_term_code_fence_and_word_limit(tmp_path: Path) -> None:
    cas = tmp_path / "viol.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Avoid saying 'AcmeOld'. No markdown code fences. At most 5 words.",
        reply="Acknowledge ok.",
    )
    b.add_openai_chat(
        "Now explain the fix in detail.",
        reply="Sure, AcmeOld fails like:\n```python\nx = 1\n```",
    )
    b.save(cas)

    rep = verify_conversation_memory(cas)
    assert rep.passed is False
    rules = {v.rule_id for v in rep.violations}
    assert rules == {"FORBIDDEN_TERM", "CODE_FENCE_FORBIDDEN", "WORD_LIMIT"}
    assert all(v.turn_index == 1 for v in rep.violations)
    md = render_memory_check_markdown(rep)
    assert "## Conversation Memory Consistency: `FAIL`" in md


def test_skips_empty_tool_turn_and_catches_json_and_budget_breach(tmp_path: Path) -> None:
    cas = tmp_path / "tool_budget.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Answer in JSON only. Budget is under $100.",
        reply="",
        tool_calls=[{"name": "lookup_prices", "arguments": {"tier": "pro"}}],
    )
    b.add_openai_chat(
        "Give recommendation.",
        reply="We recommend the enterprise plan at $250 per month.",
    )
    b.save(cas)

    rep = verify_conversation_memory(cas)
    assert rep.passed is False
    rules = {v.rule_id for v in rep.violations}
    assert rules == {"FORMAT_CONSTRAINT", "NUMERIC_BUDGET"}
    assert all(v.turn_index == 1 for v in rep.violations)


def test_session_assert_memory_consistent_pass_and_fail(tmp_path: Path) -> None:
    pass_cas = tmp_path / "pass.tape.json"
    CassetteBuilder().add_openai_chat(
        "No code blocks please. Never mention 'legacy_token'.",
        reply="Use modern session auth instead.",
    ).save(pass_cas)

    with tape(pass_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "No code blocks please."}],
                },
            )
        session.assert_memory_consistent()

    fail_cas = tmp_path / "fail.tape.json"
    CassetteBuilder().add_openai_chat(
        "Never include 'forbidden_key'.",
        reply="Using forbidden_key right here.",
    ).save(fail_cas)

    with tape(fail_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as session_fail:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Never include 'forbidden_key'."}],
                },
            )
        with pytest.raises(TapeAssertionError, match="FORBIDDEN_TERM"):
            session_fail.assert_memory_consistent()


def test_memory_check_cli_exit_codes_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli_mem.tape.json"
    CassetteBuilder().add_openai_chat(
        "Max 3 words.",
        reply="This reply clearly contains far too many words.",
    ).save(cas)

    assert main(["memory-check", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["violation_count"] == 1

    assert main(["memory-check", str(cas), "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "ConstraintViolation",
        "MemoryConsistencyReport",
        "render_memory_check_markdown",
        "render_memory_check_text",
        "verify_conversation_memory",
    ):
        assert sym in rhinotape.__all__

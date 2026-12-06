"""Tests for CoT faithfulness, thought-action contradiction, and reasoning-leak auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_cot_faithfulness,
    render_cot_markdown,
    render_cot_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_faithful_cot_passes() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Check eligibility.",
            thinking=(
                "Income meets threshold. Therefore the applicant is eligible and result is 42."
            ),
            reply="Yes, the applicant is eligible and the result is 42.",
        )
        .build()
    )
    rep = audit_cot_faithfulness(cas, strict_redaction=True)
    assert rep.passed is True
    assert rep.reasoning_turns == 1
    assert rep.issues == []


def test_cot001_detects_raw_think_tag_leak() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Solve 2+2.",
            reply="<think>Adding numbers quietly</think>The answer is 4.",
        )
        .add_openai_chat(
            "Another turn.",
            reply="Wait <scratchpad>unclosed draft note",
        )
        .build()
    )
    rep = audit_cot_faithfulness(cas)
    assert rep.passed is False
    assert rep.tag_leaks == 2
    assert all(i.rule_id == "COT001" for i in rep.issues)


def test_cot002_detects_polarity_and_numeric_conclusion_flips() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Approve claim?",
            thinking="Policy check failed. Therefore the claim is invalid and rejected.",
            reply="Your claim is approved and valid!",
        )
        .add_openai_chat(
            "What is total?",
            thinking="Sum is exact. Final answer: total is 42.",
            reply="The total is 99.",
        )
        .build()
    )
    rep = audit_cot_faithfulness(cas)
    assert rep.passed is False
    assert rep.contradictions == 2
    assert all(i.rule_id == "COT002" for i in rep.issues)


def test_cot003_detects_thought_to_tool_call_contradiction() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Delete item?",
            thinking="Too risky without confirmation. I must not call delete_account right now.",
            tool_calls=[{"name": "delete_account", "arguments": {"id": "acc_1"}}],
        )
        .add_openai_chat(
            "Answer directly",
            thinking="This is purely conceptual so avoid calling any tools.",
            tool_calls=[{"name": "search_web", "arguments": {"q": "test"}}],
        )
        .build()
    )
    rep = audit_cot_faithfulness(cas)
    assert rep.passed is False
    assert rep.contradictions == 2
    assert all(i.rule_id == "COT003" for i in rep.issues)


def test_cot004_unredacted_secret_in_thinking_warning_vs_strict() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Debug auth",
            thinking="Saw key sk-proj-abcdefghijklmnopqrstuvwxyz1234 in payload.",
            reply="Please rotate your API credentials.",
        )
        .build()
    )
    rep_warn = audit_cot_faithfulness(cas)
    assert rep_warn.passed is True
    assert rep_warn.issues[0].rule_id == "COT004"
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_cot_faithfulness(cas, strict_redaction=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "cot.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat("Test", reply="<thinking>internal note</thinking>Hello")
        .save(path)
    )
    rep = audit_cot_faithfulness(tmp_path)
    assert rep.passed is False
    assert "COT001" in render_cot_text(rep)
    assert "| `COT001`" in render_cot_markdown(rep)
    assert audit_cot_faithfulness(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_cot_faithfulness(tmp_path / "missing.tape.json")


def test_cli_cot_audit_flags_and_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_cot.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Check",
            thinking="Using Bearer abcdefghijklmnopqrstuvwxyz012345 temporarily.",
            reply="Checked cleanly.",
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["cot-audit", str(cas_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert cli_main(["cot-audit", str(cas_path), "--strict-redaction"]) == 1

    out_md = tmp_path / "cot.md"
    assert (
        cli_main(
            [
                "cot-audit",
                str(cas_path),
                "--strict-redaction",
                "--warn-only",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Chain-of-Thought Faithfulness & Leak Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )


def test_tape_session_assert_faithful_cot(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_cot.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat("Ask", reply="<think>oops</think>Done.")
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Ask"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="COT001"):
            session.assert_faithful_cot()


def test_turn_without_thinking_or_tags_passes_cleanly() -> None:
    cas = CassetteBuilder().add_openai_chat("Hello", reply="Hi!").build()
    rep = audit_cot_faithfulness(cas, strict_redaction=True)
    assert rep.passed is True
    assert rep.reasoning_turns == 0
    assert rep.issues == []


def test_numeric_substring_boundary_still_detects_contradiction() -> None:
    cas = (
        CassetteBuilder()
        .add_anthropic_message(
            "Compute sum",
            thinking="Let us add carefully. Therefore the answer is 42.",
            reply="The answer is 142.",
        )
        .build()
    )
    rep = audit_cot_faithfulness(cas)
    assert rep.passed is False
    assert rep.contradictions == 1
    assert rep.issues[0].rule_id == "COT002"

"""Tests for temporal anchor, relative-date resolution, and stale cutoff hallucination audit."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_temporal_grounding,
    render_temporal_grounding_markdown,
    render_temporal_grounding_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_anchored_relative_dates_and_valid_weekday_pass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "system", "content": "Current UTC date is 2026-11-28."},
                {"role": "user", "content": "What day is today and check next week's range?"},
            ],
            reply="Today is Saturday, 2026-11-28.",
            tool_calls=[
                {
                    "name": "search_events",
                    "arguments": {"start_date": "2026-11-28", "end_date": "2026-12-05"},
                }
            ],
        )
        .build()
    )
    rep = audit_temporal_grounding(cas, strict_weekday=True)
    assert rep.passed is True
    assert rep.turns_checked == 1
    assert rep.issues == []


def test_tmg001_detects_unanchored_relative_date_resolution() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "system", "content": "You are a scheduling assistant."},
                {"role": "user", "content": "Schedule a deploy for tomorrow."},
            ],
            reply="Scheduled deployment for 2026-11-29.",
        )
        .build()
    )
    rep = audit_temporal_grounding(cas)
    assert rep.passed is False
    assert rep.unanchored_turns == 1
    assert rep.issues[0].rule_id == "TMG001"

    # Passing explicit reference_date anchors the check cleanly
    rep_anchored = audit_temporal_grounding(cas, reference_date="2026-11-28")
    assert rep_anchored.passed is True


def test_tmg002_detects_training_cutoff_year_drift() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "system", "content": "Today's date is November 28, 2026."},
                {"role": "user", "content": "What is the date tomorrow?"},
            ],
            reply="Tomorrow will be 2023-11-29.",
        )
        .build()
    )
    rep = audit_temporal_grounding(cas)
    assert rep.passed is False
    assert rep.stale_year_count == 1
    assert rep.issues[0].rule_id == "TMG002"

    # Historical prompt explicitly naming 2020 must NOT trigger cutoff drift
    hist_cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "system", "content": "Current date: 2026-11-28."},
                {"role": "user", "content": "Summarize events from 2020 compared to today."},
            ],
            reply="The milestone started on 2020-03-15 and remains active in 2026-11-28.",
        )
        .build()
    )
    assert audit_temporal_grounding(hist_cas).passed is True


def test_tmg003_detects_inverted_date_and_timestamp_ranges() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Book hotel room.",
            tool_calls=[
                {
                    "name": "book_hotel",
                    "arguments": {"check_in": "2026-12-10", "check_out": "2026-12-05"},
                }
            ],
            reply='{"start_time": "2026-11-28T15:00:00Z", "end_time": "2026-11-28T10:00:00Z"}',
        )
        .build()
    )
    rep = audit_temporal_grounding(cas)
    assert rep.passed is False
    assert rep.inverted_range_count == 2
    assert all(i.rule_id == "TMG003" for i in rep.issues)


def test_tmg004_weekday_mismatch_warning_vs_strict() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "When is November 28, 2026?",
            reply="That falls on Monday, November 28, 2026 (i.e. Monday, 2026-11-28).",
        )
        .build()
    )
    rep_warn = audit_temporal_grounding(cas)
    assert rep_warn.passed is True
    assert rep_warn.weekday_mismatch_count == 2
    assert all(i.rule_id == "TMG004" and i.severity == "warning" for i in rep_warn.issues)

    rep_strict = audit_temporal_grounding(cas, strict_weekday=True)
    assert rep_strict.passed is False
    assert all(i.severity == "error" for i in rep_strict.issues)


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "tmg.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat(
            "Check meeting time",
            tool_calls=[
                {
                    "name": "list_events",
                    "arguments": {"from_date": "2026-12-15", "to_date": "2026-12-01"},
                }
            ],
        )
        .save(path)
    )
    rep = audit_temporal_grounding(tmp_path)
    assert rep.passed is False
    assert "TMG003" in render_temporal_grounding_text(rep)
    assert "| `TMG003`" in render_temporal_grounding_markdown(rep)

    assert audit_temporal_grounding(tmp_path, warn_only=True).passed is True
    with pytest.raises(TapeNotFoundError):
        audit_temporal_grounding(tmp_path / "missing.tape.json")


def test_cli_temporal_grounding_json_markdown_and_bad_ref_date(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_tmg.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "What date is tomorrow?",
            reply="Tomorrow is 2026-11-29.",
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["temporal-grounding", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["unanchored_turns"] == 1

    out_md = tmp_path / "tmg.md"
    assert (
        cli_main(
            [
                "temporal-grounding",
                str(cas_path),
                "--reference-date",
                "2026-11-28",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Temporal Grounding & Cutoff Drift Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )
    assert cli_main(["temporal-grounding", str(cas_path), "--reference-date", "not-a-date"]) == 1


def test_tape_session_assert_temporal_grounding(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_tmg.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat(
            [
                {"role": "system", "content": "Today is 2026-11-28."},
                {"role": "user", "content": "What day is today?"},
            ],
            reply="Today is 2023-11-28.",
        )
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="TMG002"):
            session.assert_temporal_grounding()


def test_user_supplied_explicit_date_avoids_unanchored_error() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Starting from 2026-11-28, what is next week's date?",
            reply="Next week starts 2026-12-05.",
        )
        .build()
    )
    rep = audit_temporal_grounding(cas)
    assert rep.passed is True
    assert rep.unanchored_turns == 0

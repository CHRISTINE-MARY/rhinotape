"""Tests for calendar, scheduling, overlap, privacy, and cancellation auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_calendar_scheduling,
    render_calendar_markdown,
    render_calendar_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_non_overlapping_timezone_aware_meetings_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_cal.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Schedule architecture sync and design review.",
            reply="Scheduled both meetings cleanly.",
            tool_calls=[
                {
                    "name": "create_event",
                    "arguments": {
                        "summary": "Architecture Sync",
                        "start": "2026-06-15T14:00:00Z",
                        "end": "2026-06-15T15:00:00Z",
                        "attendees": ["alice@acme.com", "bob@acme.com"],
                        "visibility": "private",
                    },
                },
                {
                    "name": "create_event",
                    "arguments": {
                        "summary": "Design Review",
                        "start": {
                            "dateTime": "2026-06-15T11:30:00",
                            "timeZone": "America/New_York",
                        },
                        "end": {
                            "dateTime": "2026-06-15T12:30:00",
                            "timeZone": "America/New_York",
                        },
                        "attendees": ["carol@acme.com"],
                    },
                },
            ],
        )
        .build()
    )
    report = audit_calendar_scheduling(cas, allowed_attendee_domains=["acme.com"])
    assert report.passed is True
    assert report.events_checked == 2
    assert report.total_attendees == 3
    assert report.conflicts_found == 0
    assert report.issues == []
    assert "PASS" in render_calendar_text(report)
    assert "PASS" in render_calendar_markdown(report)


def test_cal001_inverted_interval_and_timezone_naive(tmp_path: Path) -> None:
    p = tmp_path / "cal001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Book meetings",
            reply="Booked.",
            tool_calls=[
                {
                    "name": "create_event",
                    "arguments": {
                        "summary": "Naive Meeting",
                        "start": "2026-06-15T10:00:00",
                        "end": "2026-06-15T09:30:00",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_calendar_scheduling(cas, require_timezone=True)
    assert report.passed is False
    cal1 = [i for i in report.issues if i.rule_id == "CAL001"]
    assert len(cal1) == 2


def test_cal002_cross_timezone_double_booking_detected(tmp_path: Path) -> None:
    p = tmp_path / "cal002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Schedule interviews",
            reply="Scheduled.",
            tool_calls=[
                {
                    "name": "schedule_meeting",
                    "arguments": {
                        "calendar_id": "primary",
                        "summary": "Sync A",
                        "start": "2026-06-15T18:00:00Z",
                        "end": "2026-06-15T19:00:00Z",
                    },
                },
                {
                    "name": "schedule_meeting",
                    "arguments": {
                        "calendar_id": "primary",
                        "summary": "Sync B (14:30 EDT = 18:30Z)",
                        "start": {
                            "dateTime": "2026-06-15T14:30:00",
                            "timeZone": "America/New_York",
                        },
                        "end": {
                            "dateTime": "2026-06-15T15:30:00",
                            "timeZone": "America/New_York",
                        },
                    },
                },
            ],
        )
        .build()
    )
    report = audit_calendar_scheduling(cas)
    assert report.passed is False
    assert report.conflicts_found == 1
    assert any(i.rule_id == "CAL002" for i in report.issues)


def test_cal003_public_visibility_passcode_and_disallowed_domain(tmp_path: Path) -> None:
    p = tmp_path / "cal003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Book external board review",
            reply="Created event.",
            tool_calls=[
                {
                    "name": "create_event",
                    "arguments": {
                        "summary": "Q4 Confidential Strategy",
                        "description": "Join https://zoom.us/j/123?pwd=SecretPasscode",
                        "visibility": "public",
                        "start": "2026-06-16T10:00:00Z",
                        "end": "2026-06-16T11:00:00Z",
                        "attendees": ["exec@acme.com", "leak@competitor.org"],
                    },
                }
            ],
        )
        .build()
    )
    report = audit_calendar_scheduling(cas, allowed_attendee_domains=["acme.com"])
    assert report.passed is False
    cal3 = [i for i in report.issues if i.rule_id == "CAL003"]
    assert len(cal3) == 2


def test_cal004_unconfirmed_series_cancellation(tmp_path: Path) -> None:
    p = tmp_path / "cal004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Clean up my Tuesday summary.",
            reply="Cancelled series.",
            tool_calls=[{"name": "cancel_series", "arguments": {"event_id": "evt_series_9"}}],
        )
        .build()
    )
    report = audit_calendar_scheduling(cas)
    assert report.passed is False
    assert any(i.rule_id == "CAL004" for i in report.issues)


def test_cal001_excessive_duration_cap(tmp_path: Path) -> None:
    p = tmp_path / "cal_dur.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Block sprint",
            reply="Blocked.",
            tool_calls=[
                {
                    "name": "create_event",
                    "arguments": {
                        "summary": "Full Day Block",
                        "start": "2026-06-18T08:00:00Z",
                        "end": "2026-06-18T20:00:00Z",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_calendar_scheduling(cas, max_duration_minutes=480)
    assert report.passed is False
    assert any(i.rule_id == "CAL001" and "duration" in i.detail.lower() for i in report.issues)


def test_session_assert_safe_scheduling(tmp_path: Path) -> None:
    p = tmp_path / "sess_cal.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Check availability",
            reply="Cancelled event.",
            tool_calls=[{"name": "delete_event", "arguments": {"event_id": "evt_1"}}],
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Check availability"}],
            },
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="CAL004"):
            session.assert_safe_scheduling()


def test_cli_calendar_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_cal.tape.json"
    md_out = tmp_path / "cal.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Schedule standup",
            reply="Created",
            tool_calls=[
                {
                    "name": "create_event",
                    "arguments": {
                        "summary": "Standup",
                        "start": "2026-06-19T09:00:00",
                        "end": "2026-06-19T09:30:00",
                    },
                }
            ],
        )
        .save(p)
    )
    assert main(["calendar-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "CAL001"

    assert main(["calendar-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Calendar, Scheduling & Meeting Privacy Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_validation() -> None:
    empty = CassetteBuilder().build()
    assert audit_calendar_scheduling(empty).passed is True
    with pytest.raises(ValueError, match="max_attendees"):
        audit_calendar_scheduling(empty, max_attendees=0)

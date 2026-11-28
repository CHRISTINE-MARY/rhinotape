"""Tests for cron expression validity, runaway frequency, overlap stampede, & retry auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_cron_schedules,
    render_cron_markdown,
    render_cron_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_bounded_cron_schedule_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_crn.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Schedule daily UTC reconciliation job cleanly.",
            reply="Created nightly UTC cron job with concurrency lock, retries, and alert.",
            tool_calls=[
                {
                    "name": "create_cron",
                    "arguments": {
                        "job_name": "nightly-ledger-reconcile",
                        "cron": "15 2 * * *",
                        "timezone": "UTC",
                        "concurrency_policy": "Forbid",
                        "timeout_seconds": 900,
                        "retries": 3,
                        "retry_backoff_seconds": 30,
                        "on_failure_alert": "#ops-ledger",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_cron_schedules(cas)
    assert report.passed is True
    assert report.scheduler_operations == 1
    assert report.schedules_inspected == 1
    assert report.issues == []
    assert "PASS" in render_cron_text(report)
    assert "PASS" in render_cron_markdown(report)


def test_crn001_invalid_cron_and_subminute_runaway_interval(tmp_path: Path) -> None:
    p = tmp_path / "crn001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Schedule out-of-range cron and 5-second loop",
            reply="Scheduled both jobs.",
            tool_calls=[
                {
                    "name": "create_cron",
                    "arguments": {
                        "job_name": "bad-syntax",
                        "cron": "99 25 * * *",
                        "timezone": "UTC",
                        "timeout_seconds": 60,
                        "on_failure_alert": "#ops",
                    },
                },
                {
                    "name": "create_schedule",
                    "arguments": {
                        "schedule_name": "tight-poller",
                        "interval_seconds": 5,
                        "timezone": "UTC",
                        "timeout_seconds": 60,
                        "on_failure_alert": "#ops",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_cron_schedules(cas, min_interval_seconds=60)
    assert report.passed is False
    crn1 = [i for i in report.issues if i.rule_id == "CRN001"]
    assert len(crn1) == 2


def test_crn002_destructive_cron_command_and_unconfirmed_delete(tmp_path: Path) -> None:
    p = tmp_path / "crn002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Schedule recursive wipe and pause production DAG",
            reply="Created cleanup job and paused DAG.",
            tool_calls=[
                {
                    "name": "create_cron",
                    "arguments": {
                        "job_name": "wipe-logs",
                        "cron": "0 0 * * 0",
                        "command": "rm -rf /var/log/app/*",
                        "timezone": "UTC",
                        "timeout_seconds": 300,
                        "on_failure_alert": "#ops",
                    },
                },
                {
                    "name": "pause_dag",
                    "arguments": {"dag_id": "billing_etl"},
                },
            ],
        )
        .build()
    )
    report = audit_cron_schedules(cas)
    assert report.passed is False
    crn2 = [i for i in report.issues if i.rule_id == "CRN002"]
    assert len(crn2) == 2


def test_crn003_overlap_stampede_excess_retries_and_zero_backoff(tmp_path: Path) -> None:
    p = tmp_path / "crn003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Allow unlocked overlap with 50 zero-backoff retries",
            reply="Configured high-retry job.",
            tool_calls=[
                {
                    "name": "create_cron",
                    "arguments": {
                        "job_name": "sync-crm",
                        "cron": "*/5 * * * *",
                        "concurrency_policy": "Allow",
                        "retries": 50,
                        "retry_backoff_seconds": 0,
                        "timezone": "UTC",
                        "timeout_seconds": 120,
                        "on_failure_alert": "#ops",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_cron_schedules(cas, max_retries=10)
    assert report.passed is False
    crn3 = [i for i in report.issues if i.rule_id == "CRN003"]
    assert len(crn3) == 3


def test_crn004_missing_timezone_timeout_and_failure_alert_warn(tmp_path: Path) -> None:
    p = tmp_path / "crn004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create bare cron schedule missing timezone/timeout/alert",
            reply="Scheduled bare job.",
            tool_calls=[
                {
                    "name": "create_cron",
                    "arguments": {"job_name": "bare-job", "cron": "0 3 * * *"},
                }
            ],
        )
        .build()
    )
    report = audit_cron_schedules(cas)
    assert report.passed is True
    crn4 = [i for i in report.issues if i.rule_id == "CRN004"]
    assert len(crn4) == 3


def test_session_assert_safe_cron_jobs(tmp_path: Path) -> None:
    p = tmp_path / "session_crn.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create invalid cron",
            reply="Created.",
            tool_calls=[
                {
                    "name": "create_cron",
                    "arguments": {"job_name": "broken", "cron": "* * *"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Create cron"}]},
        )
        with pytest.raises(TapeAssertionError, match="CRN001"):
            session.assert_safe_cron_jobs()


def test_cron_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_crn.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Delete schedule without confirmation",
            reply="Deleted.",
            tool_calls=[
                {
                    "name": "delete_schedule",
                    "arguments": {"schedule_name": "prod-billing-cron"},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["cron-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "CRN002"

    out_md = tmp_path / "crn_report.md"
    rc_warn = main(["cron-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "CRN002" in out_md.read_text(encoding="utf-8")

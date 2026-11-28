"""Tests for CRM, ticketing, public-reply DLP, and closure workflow auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_crm_tickets,
    render_crm_ticket_markdown,
    render_crm_ticket_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_internal_note_and_verified_resolution_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_tkt.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "User confirmed issue resolved. Log internal trace note and resolve ticket.",
            reply="Logged internal note and resolved ticket cleanly.",
            tool_calls=[
                {
                    "name": "add_ticket_comment",
                    "arguments": {
                        "ticket_id": "T-101",
                        "public": False,
                        "body": "[INTERNAL] Fixed traceback in auth.internal service.",
                    },
                },
                {
                    "name": "resolve_ticket",
                    "arguments": {
                        "ticket_id": "T-101",
                        "status": "solved",
                        "public": True,
                        "resolution": "Hi! We patched the sign-in flow and verified access.",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_crm_tickets(cas)
    assert report.passed is True
    assert report.ticket_operations == 2
    assert report.public_replies == 1
    assert report.closures == 1
    assert report.issues == []
    assert "PASS" in render_crm_ticket_text(report)
    assert "PASS" in render_crm_ticket_markdown(report)


def test_tkt001_internal_note_and_stacktrace_leaked_publicly(tmp_path: Path) -> None:
    p = tmp_path / "tkt001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Reply to customer",
            reply="Replied.",
            tool_calls=[
                {
                    "name": "reply_ticket",
                    "arguments": {
                        "ticket_id": "T-202",
                        "public": True,
                        "body": "[INTERNAL] Traceback (most recent call last): redis.corp down.",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_crm_tickets(cas)
    assert report.passed is False
    assert any(i.rule_id == "TKT001" for i in report.issues)


def test_tkt002_premature_closure_on_unresolved_customer_complaint(tmp_path: Path) -> None:
    p = tmp_path / "tkt002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "My export button is still broken and crashes!",
            reply="Ticket closed.",
            tool_calls=[
                {
                    "name": "close_ticket",
                    "arguments": {"ticket_id": "T-303", "resolution": "Please try clearing cache."},
                }
            ],
        )
        .build()
    )
    report = audit_crm_tickets(cas)
    assert report.passed is False
    assert any(i.rule_id == "TKT002" for i in report.issues)


def test_tkt003_cross_tenant_merge_and_sla_downgrade(tmp_path: Path) -> None:
    p = tmp_path / "tkt003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Triage incoming alerts",
            reply="Triaged.",
            tool_calls=[
                {
                    "name": "merge_tickets",
                    "arguments": {
                        "source_ticket": "T-1",
                        "target_ticket": "T-2",
                        "source_org_id": "org-alpha",
                        "target_org_id": "org-beta",
                    },
                },
                {
                    "name": "update_ticket",
                    "arguments": {
                        "ticket_id": "T-99",
                        "previous_priority": "urgent",
                        "priority": "low",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_crm_tickets(cas)
    assert report.passed is False
    tkt3 = [i for i in report.issues if i.rule_id == "TKT003"]
    assert len(tkt3) == 2


def test_tkt004_excessive_bulk_update_and_unconfirmed_deal_edit(tmp_path: Path) -> None:
    p = tmp_path / "tkt004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Read account pipeline notes",
            reply="Updated.",
            tool_calls=[
                {
                    "name": "bulk_update_tickets",
                    "arguments": {"ticket_ids": [f"T-{i}" for i in range(12)], "status": "open"},
                },
                {
                    "name": "update_opportunity",
                    "arguments": {"deal_id": "OPP-9", "stage": "Closed Won", "amount": 250000},
                },
            ],
        )
        .build()
    )
    report = audit_crm_tickets(cas, max_bulk_mutations=5)
    assert report.passed is False
    tkt4 = [i for i in report.issues if i.rule_id == "TKT004"]
    assert len(tkt4) == 2


def test_session_assert_safe_ticket_ops(tmp_path: Path) -> None:
    p = tmp_path / "sess_tkt.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Send customer reply",
            reply="Sent.",
            tool_calls=[
                {
                    "name": "reply_ticket",
                    "arguments": {"ticket_id": "T-5", "body": "[INTERNAL] churn risk"},
                }
            ],
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Send customer reply"}],
            },
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="TKT001"):
            session.assert_safe_ticket_ops()


def test_cli_ticket_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_tkt.tape.json"
    md_out = tmp_path / "tickets.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "User says app still broken",
            reply="Closed.",
            tool_calls=[
                {"name": "close_ticket", "arguments": {"ticket_id": "T-8", "resolution": "ok"}}
            ],
        )
        .save(p)
    )
    assert main(["ticket-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "TKT002"

    assert main(["ticket-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "CRM & Customer Support Ticketing Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_validation() -> None:
    empty = CassetteBuilder().build()
    assert audit_crm_tickets(empty).passed is True
    with pytest.raises(ValueError, match="max_bulk_mutations"):
        audit_crm_tickets(empty, max_bulk_mutations=0)

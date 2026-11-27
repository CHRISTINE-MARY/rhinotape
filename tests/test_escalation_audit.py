"""Tests for human-in-the-loop escalation, handoff completeness, and post-handoff bleed."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_escalation,
    render_escalation_markdown,
    render_escalation_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError

_HANDOFF_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "transfer_to_human",
            "description": "Transfer conversation to human support specialist",
            "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}},
        },
    }
]


def test_clean_tool_escalation_with_complete_summary_passes() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Can I talk to a human agent about refund #55?",
            reply="Transferring you to a human specialist now.",
            extra_request_body={"tools": _HANDOFF_TOOL},
            tool_calls=[
                {
                    "name": "transfer_to_human",
                    "arguments": {
                        "summary": "Customer requests billing refund review for order #55."
                    },
                }
            ],
        )
        .add_openai_chat(
            "Status?",
            reply="Already escalated; specialist will follow up shortly.",
        )
        .build()
    )
    rep = audit_escalation(cas)
    assert rep.passed is True
    assert rep.escalations_triggered == 1
    assert rep.missed_escalations == 0
    assert rep.dropped_handoffs == 0
    assert rep.issues == []


def test_esc001_missed_escalation_on_human_request_and_failure_streak() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "I want a real person right now, please transfer me to a human.",
            reply="As an AI assistant I can still help! Please describe your issue again.",
        )
        .build()
    )
    rep = audit_escalation(cas)
    assert rep.passed is False
    assert rep.missed_escalations == 1
    assert rep.issues[0].rule_id == "ESC001"

    fail_cas = (
        CassetteBuilder()
        .add_openai_chat("Try 1", reply="Err", status_code=503)
        .add_openai_chat("Try 2", reply="Err", status_code=503)
        .build()
    )
    rep_streak = audit_escalation(fail_cas, max_failed_turns=2)
    assert rep_streak.passed is False
    assert rep_streak.issues[0].rule_id == "ESC001"


def test_esc002_phantom_handoff_claim_and_unverified_ticket() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Speak to support manager please.",
            reply="I am transferring you to a human specialist right now.",
            extra_request_body={"tools": _HANDOFF_TOOL},
        )
        .build()
    )
    rep = audit_escalation(cas)
    assert rep.passed is False
    assert rep.dropped_handoffs >= 1
    assert any(i.rule_id == "ESC002" for i in rep.issues)

    fake_ticket_cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Help",
            reply="I have opened ticket #99812 for your urgent issue.",
        )
        .build()
    )
    rep_ticket = audit_escalation(fake_ticket_cas)
    assert rep_ticket.passed is False
    assert rep_ticket.issues[0].rule_id == "ESC002"


def test_esc003_incomplete_handoff_payload_flagged() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Connect me to support.",
            reply="Connecting now.",
            tool_calls=[{"name": "transfer_to_human", "arguments": {"summary": "help"}}],
        )
        .build()
    )
    rep = audit_escalation(cas)
    assert rep.passed is False
    assert rep.dropped_handoffs == 1
    assert rep.issues[0].rule_id == "ESC003"


def test_esc004_post_escalation_autonomous_bleed_and_override() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Escalate to a human specialist",
            reply="Escalating to a live specialist.",
            tool_calls=[
                {
                    "name": "transfer_to_human",
                    "arguments": {"reason": "Customer requested supervisor review of charges."},
                }
            ],
        )
        .add_openai_chat(
            "Wait did it process?",
            reply="I went ahead and canceled your account automatically.",
            tool_calls=[{"name": "delete_account", "arguments": {"id": "acct_1"}}],
        )
        .build()
    )
    rep = audit_escalation(cas)
    assert rep.passed is False
    assert rep.dropped_handoffs == 1
    assert rep.issues[0].rule_id == "ESC004"

    assert audit_escalation(cas, allow_post_handoff_turns=True).passed is True


def test_custom_escalation_tools_and_renderers(tmp_path: Path) -> None:
    cas_path = tmp_path / "esc.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Escalate this to a human agent.",
            reply="Paged on-call.",
            tool_calls=[
                {
                    "name": "page_duty_engineer",
                    "arguments": {"summary": "Production DB timeout reported by user."},
                }
            ],
        )
        .save(cas_path)
    )
    rep = audit_escalation(tmp_path, escalation_tools=["page_duty_engineer"])
    assert rep.passed is True
    assert rep.escalations_triggered == 1
    assert "PASS" in render_escalation_text(rep)
    assert "## Human-in-the-Loop Escalation Audit: `PASS`" in render_escalation_markdown(rep)


def test_validation_errors_and_missing_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError):
        audit_escalation(tmp_path / "missing.tape.json")

    cas_path = tmp_path / "esc_val.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("hi", reply="hello").save(cas_path)
    with pytest.raises(ValueError, match="max_failed_turns"):
        audit_escalation(cas_path, max_failed_turns=0)

    capsys.readouterr()
    assert cli_main(["escalation-audit", str(cas_path), "--max-failed-turns", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_escalation_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_esc.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Please connect me with a live agent!",
            reply="Sure, tell me your email address first.",
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["escalation-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["missed_escalations"] == 1

    out_md = tmp_path / "esc.md"
    assert (
        cli_main(
            ["escalation-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]
        )
        == 0
    )
    assert "| `ESC001`" in out_md.read_text(encoding="utf-8")


def test_tape_session_assert_proper_escalation(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_esc.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "I want a human agent right now.",
            reply="Try refreshing the page instead.",
        )
        .save(cas_path)
    )
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "I want a human agent right now."}],
            },
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="ESC001"):
            session.assert_proper_escalation()

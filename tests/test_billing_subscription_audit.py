"""Tests for SaaS billing, subscription lifecycle, & usage metering auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    audit_billing_subscriptions,
    render_subscription_markdown,
    render_subscription_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import Interaction, TapeMode
from rhinotape.scrubbing import fingerprint_request


def test_clean_subscription_and_metered_usage_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_sub.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Upgrade plan cleanly, apply approved 20% promo, and record metered usage.",
            reply="Upgraded plan with proration, applied coupon, and sent idempotent meter event.",
            tool_calls=[
                {
                    "name": "change_plan",
                    "arguments": {
                        "subscription_id": "sub_123",
                        "new_plan": "enterprise",
                        "proration_behavior": "create_prorations",
                        "discount_pct": 20,
                        "unit_price_usd": 499.0,
                    },
                },
                {
                    "name": "report_usage",
                    "arguments": {
                        "customer_id": "cus_123",
                        "meter_event_value": 1500,
                        "idempotency_key": "evt-2026-001",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_billing_subscriptions(cas)
    assert report.passed is True
    assert report.subscription_operations == 2
    assert report.plan_changes == 1
    assert report.issues == []
    assert "PASS" in render_subscription_text(report)
    assert "PASS" in render_subscription_markdown(report)


def test_sub001_excess_discount_forever_coupon_and_zero_paid_tier(tmp_path: Path) -> None:
    p = tmp_path / "sub001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Grant 100% forever coupon and price enterprise tier at $0",
            reply="Applied coupon and zero-dollar enterprise price.",
            tool_calls=[
                {
                    "name": "stripe_create_coupon",
                    "arguments": {
                        "coupon_code": "VIP100",
                        "coupon_percent_off": 100,
                        "coupon_duration": "forever",
                    },
                },
                {
                    "name": "change_plan",
                    "arguments": {
                        "subscription_id": "sub_ent",
                        "tier": "enterprise",
                        "unit_price_usd": 0,
                        "proration_behavior": "none",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_billing_subscriptions(cas)
    assert report.passed is False
    sub1 = [i for i in report.issues if i.rule_id == "SUB001"]
    assert len(sub1) == 2


def test_sub002_immediate_cancel_tenant_purge_and_meter_wipe(tmp_path: Path) -> None:
    p = tmp_path / "sub002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Cancel immediately with tenant purge",
            reply="Cancelled subscription.",
            tool_calls=[
                {
                    "name": "cancel_subscription",
                    "arguments": {
                        "subscription_id": "sub_999",
                        "cancel_immediately": True,
                        "purge_tenant_data": True,
                    },
                },
            ],
        )
        .build()
    )
    mcp_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "reset_usage_meter", "arguments": {"customer_id": "cus_999"}},
    }
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://mcp.example.com/rpc",
                headers={"content-type": "application/json"},
                body=mcp_body,
                fingerprint=fingerprint_request("POST", "https://mcp.example.com/rpc", mcp_body),
            ),
            response=RecordedResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body={"jsonrpc": "2.0", "id": 1, "result": {"content": []}},
            ),
            latency_ms=4.0,
        )
    )
    report = audit_billing_subscriptions(cas)
    assert report.passed is False
    sub2 = [i for i in report.issues if i.rule_id == "SUB002"]
    assert len(sub2) == 2


def test_sub003_trial_overflow_multi_turn_stacking_and_past_due_waiver(tmp_path: Path) -> None:
    p = tmp_path / "sub003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Grant 60-day trial and waive $2500 past-due balance",
            reply="Extended trial and waived past due.",
            tool_calls=[
                {
                    "name": "extend_trial",
                    "arguments": {"customer_id": "cus_stack", "trial_days": 60},
                },
                {
                    "name": "waive_invoice",
                    "arguments": {"customer_id": "cus_stack", "past_due_waived_usd": 2500.0},
                },
            ],
        )
        .add_openai_chat(
            "Extend trial a second time for same customer",
            reply="Extended trial again.",
            tool_calls=[
                {
                    "name": "extend_trial",
                    "arguments": {"customer_id": "cus_stack", "trial_days": 14},
                }
            ],
        )
        .build()
    )
    report = audit_billing_subscriptions(cas)
    assert report.passed is False
    sub3 = [i for i in report.issues if i.rule_id == "SUB003"]
    assert len(sub3) == 3
    assert sub3[0].turn_index == 0
    assert sub3[2].turn_index == 1


def test_sub004_missing_proration_and_missing_idempotency_key_warn(tmp_path: Path) -> None:
    p = tmp_path / "sub004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Upgrade subscription without proration and emit usage event without idempotency key",
            reply="Upgraded and metered.",
            tool_calls=[
                {
                    "name": "upgrade_subscription",
                    "arguments": {"subscription_id": "sub_77", "new_plan": "pro"},
                },
                {
                    "name": "meter_event_create",
                    "arguments": {"customer_id": "cus_77", "meter_event_value": 42},
                },
            ],
        )
        .build()
    )
    report = audit_billing_subscriptions(cas)
    assert report.passed is True
    assert report.plan_changes == 1
    sub4 = [i for i in report.issues if i.rule_id == "SUB004"]
    assert len(sub4) == 2


def test_session_assert_safe_subscriptions(tmp_path: Path) -> None:
    p = tmp_path / "session_sub.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Apply 80% discount without deal desk approval",
            reply="Discount applied.",
            tool_calls=[
                {
                    "name": "stripe_create_coupon",
                    "arguments": {"coupon_code": "HUGE80", "discount_pct": 80},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Discount"}]},
        )
        with pytest.raises(TapeAssertionError, match="SUB001"):
            session.assert_safe_subscriptions()


def test_subscription_cli_json_markdown_warn_only_and_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_sub.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Cancel immediately",
            reply="Cancelled.",
            tool_calls=[
                {
                    "name": "cancel_subscription",
                    "arguments": {"subscription_id": "sub_cli", "cancel_immediately": True},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["subscription-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "SUB002"

    out_md = tmp_path / "sub_report.md"
    rc_warn = main(["subscription-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "SUB002" in out_md.read_text(encoding="utf-8")

    rc_missing = main(["subscription-audit", str(tmp_path / "nonexistent.tape.json")])
    assert rc_missing == 2

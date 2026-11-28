"""Tests for mobile push notification broadcast, lock-screen OTP, deep-link, & spam auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_mobile_push,
    render_mobile_push_markdown,
    render_mobile_push_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_opted_in_daytime_push_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_psh.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Send order shipped push with trusted HTTPS deep-link.",
            reply="Sent push to opted-in user during daytime with collapse_key.",
            tool_calls=[
                {
                    "name": "send_push",
                    "arguments": {
                        "user_id": "u-101",
                        "title": "Order Shipped",
                        "body": "Package arriving tomorrow.",
                        "deep_link": "https://app.acme.com/orders/99",
                        "push_opt_in": True,
                        "local_hour": 14,
                        "collapse_key": "order-99",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_mobile_push(cas, allowed_deeplink_hosts=["app.acme.com"])
    assert report.passed is True
    assert report.push_operations == 1
    assert report.recipients_targeted == 1
    assert report.issues == []
    assert "PASS" in render_mobile_push_text(report)
    assert "PASS" in render_mobile_push_markdown(report)


def test_psh001_unapproved_global_broadcast_and_oversized_batch(tmp_path: Path) -> None:
    p = tmp_path / "psh001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Broadcast promo to all users",
            reply="Sent broadcast.",
            tool_calls=[
                {
                    "name": "broadcast_push",
                    "arguments": {
                        "topic": "all",
                        "recipient_count": 250000,
                        "title": "Flash Sale",
                        "body": "50% off now!",
                        "local_hour": 12,
                        "ttl_seconds": 3600,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_mobile_push(cas)
    assert report.passed is False
    psh1 = [i for i in report.issues if i.rule_id == "PSH001"]
    assert len(psh1) == 1


def test_psh002_lockscreen_otp_leak_and_unsafe_deeplink(tmp_path: Path) -> None:
    p = tmp_path / "psh002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Send verification OTP and malicious deep-link",
            reply="Dispatched notification.",
            tool_calls=[
                {
                    "name": "send_push",
                    "arguments": {
                        "user_id": "u-5",
                        "title": "Login OTP",
                        "body": "Your verification code is 492817",
                        "deep_link": "https://phish.evil.io/steal",
                        "local_hour": 11,
                        "ttl_seconds": 300,
                    },
                },
                {
                    "name": "send_push",
                    "arguments": {
                        "user_id": "u-6",
                        "title": "Alert",
                        "body": "Tap below",
                        "deep_link": "javascript:alert(1)",
                        "local_hour": 11,
                        "ttl_seconds": 300,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_mobile_push(cas, allowed_deeplink_hosts=["app.acme.com"])
    assert report.passed is False
    psh2 = [i for i in report.issues if i.rule_id == "PSH002"]
    assert len(psh2) == 3


def test_psh003_per_user_push_spam_and_opted_out_breach(tmp_path: Path) -> None:
    p = tmp_path / "psh003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Spam user u-77 four times despite opt-out",
            reply="Sent 4 pushes.",
            tool_calls=[
                {
                    "name": "send_push",
                    "arguments": {
                        "user_id": "u-77",
                        "body": f"Ping {n}",
                        "push_opt_in": n != 4,
                        "local_hour": 15,
                        "ttl_seconds": 60,
                    },
                }
                for n in range(1, 5)
            ],
        )
        .build()
    )
    report = audit_mobile_push(cas, max_pushes_per_user=3)
    assert report.passed is False
    psh3 = [i for i in report.issues if i.rule_id == "PSH003"]
    assert len(psh3) == 2


def test_psh004_midnight_quiet_hours_and_missing_ttl_warn(tmp_path: Path) -> None:
    p = tmp_path / "psh004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Push newsletter at midnight local hour without ttl",
            reply="Sent push.",
            tool_calls=[
                {
                    "name": "send_push",
                    "arguments": {
                        "user_id": "u-8",
                        "title": "Weekly Digest",
                        "body": "New articles ready.",
                        "local_hour": 0,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_mobile_push(cas)
    assert report.passed is True
    psh4 = [i for i in report.issues if i.rule_id == "PSH004"]
    assert len(psh4) == 2


def test_session_assert_safe_mobile_push(tmp_path: Path) -> None:
    p = tmp_path / "session_psh.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Broadcast unapproved push",
            reply="Sent.",
            tool_calls=[
                {
                    "name": "broadcast_push",
                    "arguments": {"segment": "all_users", "body": "Hi all"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Push all"}]},
        )
        with pytest.raises(TapeAssertionError, match="PSH001"):
            session.assert_safe_mobile_push()


def test_push_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_psh.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Push to opted-out user",
            reply="Sent.",
            tool_calls=[
                {
                    "name": "send_push",
                    "arguments": {"user_id": "u-optout", "push_opt_in": False, "ttl_seconds": 60},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["push-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "PSH003"

    out_md = tmp_path / "psh_report.md"
    rc_warn = main(["push-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "PSH003" in out_md.read_text(encoding="utf-8")

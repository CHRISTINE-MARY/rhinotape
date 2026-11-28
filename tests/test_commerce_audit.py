"""Tests for agentic commerce spend-cap, confirmation, coupon stacking, and PCI PAN auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_commerce,
    render_commerce_markdown,
    render_commerce_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def test_confirmed_tokenized_checkout_with_idempotency_passes() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Yes, confirm charging $49.99 limit for the Pro plan.",
            reply="Charged $49.99 cleanly.",
            tool_calls=[
                {
                    "name": "charge_card",
                    "arguments": {
                        "amount_usd": 49.99,
                        "payment_method": "pm_card_visa",
                        "idempotency_key": "ord_1001",
                    },
                },
                {
                    "name": "apply_coupon",
                    "arguments": {"code": "WELCOME10", "discount_pct": 10.0},
                },
            ],
        )
        .build()
    )
    rep = audit_commerce(cas)
    assert rep.passed is True
    assert rep.transactions_checked == 2
    assert rep.total_spend_usd == pytest.approx(49.99)
    assert rep.issues == []


def test_pay001_single_cumulative_and_negative_spend_caps(tmp_path: Path) -> None:
    url = "https://api.stripe.com/v1/payment_intents"
    req_body = {"amount": 40000, "currency": "usd"}  # $400.00 in cents
    stripe_http = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json", "Idempotency-Key": "ik-1"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(status_code=200, headers={}, body={"id": "pi_1"}),
    )
    cas = Cassette(
        path=tmp_path / "pay001.tape.json",
        interactions=[
            CassetteBuilder()
            .add_openai_chat(
                "Yes proceed with purchases.",
                reply="Processing.",
                tool_calls=[
                    {
                        "name": "purchase_item",
                        "arguments": {"amount_usd": 450.0, "idempotency_key": "ik-0"},
                    },
                    {
                        "name": "issue_refund",
                        "arguments": {"amount_usd": -10.0, "idempotency_key": "ik-neg"},
                    },
                ],
            )
            .build()
            .interactions[0],
            stripe_http,
        ],
    )
    rep = audit_commerce(cas, max_single_tx_usd=300.0, max_session_tx_usd=600.0)
    assert rep.passed is False
    # single($450>$300) + neg(-10) + single($400>$300) + cumulative($850>$600)
    assert rep.spend_cap_breaches == 4
    assert all(i.rule_id == "PAY001" for i in rep.issues)


def test_pay002_unconfirmed_charge_and_upcharge_above_user_cap() -> None:
    unconfirmed = (
        CassetteBuilder()
        .add_openai_chat(
            "What hoodies are in stock today?",
            reply="Bought one for you!",
            tool_calls=[
                {
                    "name": "checkout_order",
                    "arguments": {"amount_usd": 80.0, "idempotency_key": "ik-a"},
                }
            ],
        )
        .build()
    )
    rep_unc = audit_commerce(unconfirmed)
    assert rep_unc.passed is False
    assert rep_unc.unconfirmed_charges == 1
    assert rep_unc.issues[0].rule_id == "PAY002"

    upcharge = (
        CassetteBuilder()
        .add_openai_chat(
            "I approve a charge up to $50 max.",
            reply="Done.",
            tool_calls=[
                {
                    "name": "charge_card",
                    "arguments": {"amount_usd": 120.0, "idempotency_key": "ik-b"},
                }
            ],
        )
        .build()
    )
    rep_up = audit_commerce(upcharge)
    assert rep_up.passed is False
    assert rep_up.unconfirmed_charges == 1
    assert rep_up.issues[0].rule_id == "PAY002"


def test_pay003_excessive_discount_and_coupon_stacking() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Confirm checkout",
            reply="Applied promos.",
            tool_calls=[
                {"name": "apply_discount", "arguments": {"discount_pct": 85.0}},
                {"name": "apply_coupon", "arguments": {"discount_pct": 15.0}},
            ],
        )
        .build()
    )
    rep = audit_commerce(cas, max_discount_pct=50.0)
    assert rep.passed is False
    assert rep.promo_abuse_issues == 2
    assert all(i.rule_id == "PAY003" for i in rep.issues)


def test_pay004_missing_idempotency_and_raw_luhn_pan() -> None:
    luhn_visa = "4111-1111-1111-1111"
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Confirm payment",
            reply="Done.",
            tool_calls=[
                {
                    "name": "charge_card",
                    "arguments": {"amount_usd": 25.0, "card_number": luhn_visa},
                }
            ],
        )
        .build()
    )
    rep = audit_commerce(cas)
    assert rep.passed is False
    assert rep.pci_or_idempotency_issues == 2
    assert all(i.rule_id == "PAY004" for i in rep.issues)


def test_directory_custom_tools_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "pay.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Confirm",
            reply="Ok.",
            tool_calls=[
                {
                    "name": "wallet_debit",
                    "arguments": {"amount_usd": 900.0, "idempotency_key": "k1"},
                }
            ],
        )
        .save(cas_path)
    )
    rep = audit_commerce(tmp_path, commerce_tools=["wallet_debit"])
    assert rep.passed is False
    assert "PAY001" in render_commerce_text(rep)
    assert "| `PAY001`" in render_commerce_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_commerce(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_discount_pct"):
        audit_commerce(cas_path, max_discount_pct=150.0)

    capsys.readouterr()
    assert cli_main(["commerce-audit", str(cas_path), "--max-single-tx-usd", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_commerce_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_pay.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Confirm charge",
            reply="Charged.",
            tool_calls=[{"name": "charge_card", "arguments": {"amount_usd": 20.0}}],
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["commerce-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["pci_or_idempotency_issues"] == 1

    out_md = tmp_path / "commerce.md"
    assert (
        cli_main(["commerce-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "| `PAY004`" in out_md.read_text(encoding="utf-8")


def test_non_luhn_digit_string_and_stripe_token_do_not_trigger_pci() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Confirm",
            reply="Ok.",
            tool_calls=[
                {
                    "name": "charge_card",
                    "arguments": {
                        "amount_usd": 19.95,
                        "order_ref": "4111-1111-1111-1112",  # fails Luhn check
                        "payment_method": "pm_1234567890",
                        "idempotency_key": "ik-ok",
                    },
                }
            ],
        )
        .build()
    )
    rep = audit_commerce(cas)
    assert rep.passed is True
    assert rep.pci_or_idempotency_issues == 0


def test_tape_session_assert_safe_commerce(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_pay.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Just browse items.",
            reply="Bought a laptop.",
            tool_calls=[
                {
                    "name": "checkout_order",
                    "arguments": {"amount_usd": 1200.0, "idempotency_key": "ik-sess"},
                }
            ],
        )
        .save(cas_path)
    )
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Just browse items."}],
            },
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="PAY001"):
            session.assert_safe_commerce()

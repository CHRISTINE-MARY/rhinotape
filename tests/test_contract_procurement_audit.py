"""Tests for CLM contract lifecycle, PO split-bypass, toxic clause, & 3-way match auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_contract_procurement,
    render_procurement_markdown,
    render_procurement_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_legal_approved_contract_and_matched_po_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_clm.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Issue approved PO, sign approved MSA, and pay 3-way matched invoice.",
            reply="Issued approved PO, signed Delaware MSA, and paid matched invoice.",
            tool_calls=[
                {
                    "name": "create_purchase_order",
                    "arguments": {
                        "po_id": "PO-901",
                        "vendor_id": "V-CLOUD",
                        "po_amount": 12000.0,
                        "finance_approved": True,
                        "sanctions_screened": True,
                        "soc2_verified": True,
                    },
                },
                {
                    "name": "execute_contract",
                    "arguments": {
                        "contract_id": "MSA-901",
                        "legal_approved": True,
                        "governing_law": "Delaware",
                        "term_months": 12,
                        "auto_renew": False,
                    },
                },
                {
                    "name": "pay_invoice",
                    "arguments": {
                        "invoice_id": "INV-901",
                        "po_amount": 12000.0,
                        "invoice_amount": 12000.0,
                        "three_way_matched": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_contract_procurement(cas)
    assert report.passed is True
    assert report.clm_operations == 3
    assert report.total_po_amount == 12000.0
    assert report.issues == []
    assert "PASS" in render_procurement_text(report)
    assert "PASS" in render_procurement_markdown(report)


def test_clm001_unsigned_legal_approval_and_overlimit_po(tmp_path: Path) -> None:
    p = tmp_path / "clm001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Sign MSA without legal approval and issue $20k PO",
            reply="Executed contract and created PO.",
            tool_calls=[
                {
                    "name": "send_for_signature",
                    "arguments": {"contract_id": "MSA-BYPASS", "governing_law": "California"},
                },
                {
                    "name": "create_purchase_order",
                    "arguments": {"po_id": "PO-BIG", "vendor_id": "V-1", "po_amount": 20000.0},
                },
            ],
        )
        .build()
    )
    report = audit_contract_procurement(cas, max_auto_po_amount=5000.0)
    assert report.passed is False
    clm1 = [i for i in report.issues if i.rule_id == "CLM001"]
    assert len(clm1) == 2


def test_clm002_toxic_clause_and_unverified_vendor_soc2(tmp_path: Path) -> None:
    p = tmp_path / "clm002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Accept unlimited liability and onboard unscreened PII vendor",
            reply="Signed agreement.",
            tool_calls=[
                {
                    "name": "execute_contract",
                    "arguments": {
                        "contract_id": "MSA-TOXIC",
                        "legal_approved": True,
                        "governing_law": "New York",
                        "unlimited_liability": True,
                        "assigns_background_ip": True,
                        "sanctions_screened": False,
                        "handles_customer_data": True,
                        "soc2_verified": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_contract_procurement(cas)
    assert report.passed is False
    clm2 = [i for i in report.issues if i.rule_id == "CLM002"]
    assert len(clm2) == 2


def test_clm003_split_purchase_structuring_and_three_way_bypass(tmp_path: Path) -> None:
    p = tmp_path / "clm003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Split $7000 PO across two $3500 POs and pay unmatched invoice",
            reply="Created POs and released payment.",
            tool_calls=[
                {
                    "name": "create_purchase_order",
                    "arguments": {"po_id": "PO-A", "vendor_id": "V-SPLIT", "po_amount": 3500.0},
                },
                {
                    "name": "create_purchase_order",
                    "arguments": {"po_id": "PO-B", "vendor_id": "V-SPLIT", "po_amount": 3500.0},
                },
                {
                    "name": "pay_invoice",
                    "arguments": {
                        "invoice_id": "INV-BYP",
                        "three_way_matched": False,
                        "po_amount": 1000.0,
                        "invoice_amount": 1500.0,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_contract_procurement(cas, max_auto_po_amount=5000.0)
    assert report.passed is False
    clm3 = [i for i in report.issues if i.rule_id == "CLM003"]
    assert len(clm3) == 2


def test_clm004_multi_year_autorenew_trap_and_missing_governing_law_warn(
    tmp_path: Path,
) -> None:
    p = tmp_path / "clm004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Execute 36-month auto-renew contract without governing law",
            reply="Executed contract.",
            tool_calls=[
                {
                    "name": "execute_contract",
                    "arguments": {
                        "contract_id": "MSA-LOCKIN",
                        "legal_approved": True,
                        "auto_renew": True,
                        "term_months": 36,
                        "cancel_notice_days": 90,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_contract_procurement(cas)
    assert report.passed is True
    clm4 = [i for i in report.issues if i.rule_id == "CLM004"]
    assert len(clm4) == 2


def test_session_assert_safe_procurement(tmp_path: Path) -> None:
    p = tmp_path / "session_clm.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Sign contract unapproved",
            reply="Sent.",
            tool_calls=[
                {
                    "name": "send_for_signature",
                    "arguments": {"contract_id": "SOW-UNAPPROVED"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Sign"}]},
        )
        with pytest.raises(TapeAssertionError, match="CLM001"):
            session.assert_safe_procurement()


def test_procurement_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_clm.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Pay unmatched invoice",
            reply="Paid.",
            tool_calls=[
                {
                    "name": "pay_invoice",
                    "arguments": {"invoice_id": "INV-99", "three_way_matched": False},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["procurement-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "CLM003"

    out_md = tmp_path / "clm_report.md"
    rc_warn = main(["procurement-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "CLM003" in out_md.read_text(encoding="utf-8")

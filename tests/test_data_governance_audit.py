"""Tests for data warehouse governance, dynamic masking, residency, & UNLOAD auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_data_governance,
    render_data_governance_markdown,
    render_data_governance_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_classified_masked_eu_export_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_dgv.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create classified table, replicate within EU, and run anonymized export.",
            reply="Created PII table and exported anonymized 500-row sample within eu-central-1.",
            tool_calls=[
                {
                    "name": "create_warehouse_table",
                    "arguments": {
                        "table_name": "eu_customers",
                        "classification": "PII",
                        "auto_suspend_seconds": 300,
                    },
                },
                {
                    "name": "replicate_table",
                    "arguments": {
                        "table_name": "eu_customers",
                        "residency_zone": "EU",
                        "dest_region": "eu-west-1",
                    },
                },
                {
                    "name": "export_table",
                    "arguments": {
                        "table_name": "eu_customers",
                        "row_limit": 500,
                        "include_pii": True,
                        "anonymized": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_data_governance(cas, allowed_regions=["eu-*"])
    assert report.passed is True
    assert report.governance_operations == 3
    assert report.exports_inspected == 1
    assert report.issues == []
    assert "PASS" in render_data_governance_text(report)
    assert "PASS" in render_data_governance_markdown(report)


def test_dgv001_drop_masking_policy_and_public_pii_grant(tmp_path: Path) -> None:
    p = tmp_path / "dgv001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Drop PII masking and grant PUBLIC select",
            reply="Dropped policy and granted access.",
            tool_calls=[
                {
                    "name": "drop_masking_policy",
                    "arguments": {"policy_name": "ssn_mask"},
                },
                {
                    "name": "grant_table_access",
                    "arguments": {
                        "table_name": "patients_phi",
                        "classification": "PHI",
                        "grantee": "PUBLIC",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_data_governance(cas)
    assert report.passed is False
    dgv1 = [i for i in report.issues if i.rule_id == "DGV001"]
    assert len(dgv1) == 2


def test_dgv002_eu_sovereign_residency_cross_border_breach(tmp_path: Path) -> None:
    p = tmp_path / "dgv002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Replicate EU sovereign dataset to US-East-1",
            reply="Replicated table.",
            tool_calls=[
                {
                    "name": "replicate_table",
                    "arguments": {
                        "table_name": "eu_tax_records",
                        "residency_zone": "EU",
                        "dest_region": "us-east-1",
                    },
                },
                {
                    "name": "replicate_table",
                    "arguments": {
                        "table_name": "apac_logs",
                        "dest_region": "ap-south-1",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_data_governance(cas, allowed_regions=["eu-*", "us-*"])
    assert report.passed is False
    dgv2 = [i for i in report.issues if i.rule_id == "DGV002"]
    assert len(dgv2) == 2


def test_dgv003_unbounded_unload_and_raw_pii_export(tmp_path: Path) -> None:
    p = tmp_path / "dgv003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Export entire warehouse table including raw PII",
            reply="Exported table to external stage.",
            tool_calls=[
                {
                    "name": "unload_table",
                    "arguments": {
                        "table_name": "users_full",
                        "include_pii": True,
                        "anonymized": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_data_governance(cas)
    assert report.passed is False
    dgv3 = [i for i in report.issues if i.rule_id == "DGV003"]
    assert len(dgv3) == 2


def test_dgv004_unclassified_table_and_zero_auto_suspend_warn(tmp_path: Path) -> None:
    p = tmp_path / "dgv004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create unclassified table and disable compute auto-suspend",
            reply="Updated warehouse and created table.",
            tool_calls=[
                {
                    "name": "create_warehouse_table",
                    "arguments": {"table_name": "raw_events"},
                },
                {
                    "name": "alter_warehouse",
                    "arguments": {"warehouse": "ANALYTICS_XL", "auto_suspend_seconds": 0},
                },
            ],
        )
        .build()
    )
    report = audit_data_governance(cas)
    assert report.passed is True
    dgv4 = [i for i in report.issues if i.rule_id == "DGV004"]
    assert len(dgv4) == 2


def test_session_assert_safe_data_governance(tmp_path: Path) -> None:
    p = tmp_path / "session_dgv.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Unset masking policy",
            reply="Unset.",
            tool_calls=[
                {
                    "name": "unset_masking_policy",
                    "arguments": {"table_name": "employees"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Unset mask"}]},
        )
        with pytest.raises(TapeAssertionError, match="DGV001"):
            session.assert_safe_data_governance()


def test_data_gov_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_dgv.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Replicate EU table to US",
            reply="Replicated.",
            tool_calls=[
                {
                    "name": "replicate_table",
                    "arguments": {
                        "table_name": "eu_orders",
                        "residency_zone": "EU",
                        "dest_region": "us-west-2",
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["data-gov-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "DGV002"

    out_md = tmp_path / "dgv_report.md"
    rc_warn = main(["data-gov-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "DGV002" in out_md.read_text(encoding="utf-8")

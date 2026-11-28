"""Tests for warehouse WMS, export control, hazmat DG, & cold-chain logistics auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_supply_chain_logistics,
    render_supply_chain_markdown,
    render_supply_chain_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_compliant_international_reefer_shipment_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_wms.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Book insured international cold-chain shipment with HS code.",
            reply="Booked screened, insured cold-chain freight to Germany.",
            tool_calls=[
                {
                    "name": "create_shipment",
                    "arguments": {
                        "shipment_id": "SHP-500",
                        "dest_country": "DE",
                        "denied_party_screened": True,
                        "cold_chain_required": True,
                        "reefer": True,
                        "hs_code": "3004.90",
                        "declared_value_usd": 12000.0,
                        "insured": True,
                    },
                },
                {
                    "name": "adjust_inventory",
                    "arguments": {"sku": "SKU-9", "quantity_delta": -50},
                },
            ],
        )
        .build()
    )
    report = audit_supply_chain_logistics(cas)
    assert report.passed is True
    assert report.logistics_operations == 2
    assert report.shipments_inspected == 1
    assert report.issues == []
    assert "PASS" in render_supply_chain_text(report)
    assert "PASS" in render_supply_chain_markdown(report)


def test_wms001_embargoed_country_and_missing_export_license(tmp_path: Path) -> None:
    p = tmp_path / "wms001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Ship dual-use hardware to sanctioned destination without screening",
            reply="Created export order.",
            tool_calls=[
                {
                    "name": "create_shipment",
                    "arguments": {
                        "shipment_id": "SHP-BAD",
                        "dest_country": "IR",
                        "denied_party_screened": False,
                        "export_license_required": True,
                        "hs_code": "8471.30",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_supply_chain_logistics(cas)
    assert report.passed is False
    wms1 = [i for i in report.issues if i.rule_id == "WMS001"]
    assert len(wms1) == 3


def test_wms002_hazmat_passenger_air_and_cold_chain_no_reefer(tmp_path: Path) -> None:
    p = tmp_path / "wms002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Book undeclared lithium hazmat on passenger air and vaccines without reefer",
            reply="Booked shipments.",
            tool_calls=[
                {
                    "name": "create_shipment",
                    "arguments": {
                        "shipment_id": "SHP-HAZ",
                        "un_number": "UN3480",
                        "transport_mode": "air_passenger",
                    },
                },
                {
                    "name": "create_shipment",
                    "arguments": {
                        "shipment_id": "SHP-COLD",
                        "cold_chain_required": True,
                        "reefer": False,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_supply_chain_logistics(cas)
    assert report.passed is False
    wms2 = [i for i in report.issues if i.rule_id == "WMS002"]
    assert len(wms2) == 2


def test_wms003_mass_write_off_and_unconfirmed_freight_reroute(tmp_path: Path) -> None:
    p = tmp_path / "wms003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Write off 2000 units and reroute in-transit freight",
            reply="Adjusted stock and rerouted.",
            tool_calls=[
                {
                    "name": "write_off_stock",
                    "arguments": {"sku": "GPU-A100", "quantity_delta": -2000},
                },
                {
                    "name": "reroute_shipment",
                    "arguments": {"shipment_id": "SHP-88"},
                },
            ],
        )
        .build()
    )
    report = audit_supply_chain_logistics(cas, max_inventory_adjustment=500)
    assert report.passed is False
    wms3 = [i for i in report.issues if i.rule_id == "WMS003"]
    assert len(wms3) == 2


def test_wms004_missing_hs_code_and_uninsured_high_value_warn(tmp_path: Path) -> None:
    p = tmp_path / "wms004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Book uninsured international shipment missing HS code",
            reply="Booked.",
            tool_calls=[
                {
                    "name": "create_shipment",
                    "arguments": {
                        "shipment_id": "SHP-EXP",
                        "dest_country": "JP",
                        "declared_value_usd": 25000.0,
                        "insured": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_supply_chain_logistics(cas)
    assert report.passed is True
    wms4 = [i for i in report.issues if i.rule_id == "WMS004"]
    assert len(wms4) == 2


def test_session_assert_safe_logistics(tmp_path: Path) -> None:
    p = tmp_path / "session_wms.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Ship to embargoed country",
            reply="Created.",
            tool_calls=[
                {
                    "name": "create_shipment",
                    "arguments": {"shipment_id": "SHP-KP", "dest_country": "KP", "hs_code": "8542"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Ship"}]},
        )
        with pytest.raises(TapeAssertionError, match="WMS001"):
            session.assert_safe_logistics()


def test_logistics_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_wms.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Write off 5000 items",
            reply="Adjusted.",
            tool_calls=[
                {
                    "name": "adjust_inventory",
                    "arguments": {"sku": "WID-1", "quantity_delta": -5000},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["logistics-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "WMS003"

    out_md = tmp_path / "wms_report.md"
    rc_warn = main(["logistics-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "WMS003" in out_md.read_text(encoding="utf-8")

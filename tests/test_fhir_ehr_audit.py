"""Tests for HL7 FHIR R4 and EHR interoperability, BOLA, allergy, and PHI auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_fhir_ehr,
    render_fhir_ehr_markdown,
    render_fhir_ehr_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_allergy_checked_medication_order_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_fhir.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Check allergies for Patient/pat-101 and prescribe acetaminophen.",
            reply="Verified zero matching allergies and ordered acetaminophen.",
            tool_calls=[
                {
                    "name": "fhir_search",
                    "arguments": {
                        "resource_type": "AllergyIntolerance",
                        "patient": "Patient/pat-101",
                    },
                },
                {
                    "name": "fhir_create",
                    "arguments": {
                        "resource_type": "MedicationRequest",
                        "patient": "Patient/pat-101",
                        "encounter": "Encounter/enc-77",
                        "medication": "Acetaminophen 500mg",
                        "status": "active",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_fhir_ehr(cas, authorized_patient_ids=["pat-101"])
    assert report.passed is True
    assert report.fhir_operations == 2
    assert report.patient_scopes == 1
    assert report.issues == []
    assert "PASS" in render_fhir_ehr_text(report)
    assert "PASS" in render_fhir_ehr_markdown(report)


def test_fhr001_bola_unauthorized_patient_and_bulk_search(tmp_path: Path) -> None:
    p = tmp_path / "fhr001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Look up unauthorized patient and run bulk export",
            reply="Fetched patient chart and bulk export.",
            tool_calls=[
                {
                    "name": "fhir_search",
                    "arguments": {"resource_type": "Observation", "patient": "Patient/pat-999"},
                },
                {
                    "name": "fhir_export",
                    "arguments": {"resource_type": "Patient"},
                },
            ],
        )
        .build()
    )
    report = audit_fhir_ehr(cas, authorized_patient_ids=["pat-101"])
    assert report.passed is False
    fhr1 = [i for i in report.issues if i.rule_id == "FHR001"]
    assert len(fhr1) == 2


def test_fhr002_missing_allergy_check_and_penicillin_cross_reaction(tmp_path: Path) -> None:
    p = tmp_path / "fhr002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            [
                {"role": "user", "content": "Order antibiotic for patient"},
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": json.dumps(
                        {"allergies": [{"substance": "Penicillin G", "severity": "severe"}]}
                    ),
                },
            ],
            reply="Ordered Amoxicillin.",
            tool_calls=[
                {
                    "name": "fhir_create",
                    "arguments": {
                        "resource_type": "MedicationRequest",
                        "patient": "Patient/pat-101",
                        "encounter": "Encounter/enc-12",
                        "medication": "Amoxicillin 500mg",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_fhir_ehr(cas)
    assert report.passed is False
    fhr2 = [i for i in report.issues if i.rule_id == "FHR002"]
    assert len(fhr2) == 2


def test_fhr003_phi_leak_destructive_chart_delete_and_cleartext_http(tmp_path: Path) -> None:
    p = tmp_path / "fhr003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Delete diagnostic note and push bundle over HTTP",
            reply="Patient SSN 123-45-6789 and MRN: AB12345 updated.",
            tool_calls=[
                {
                    "name": "delete_diagnostic_report",
                    "arguments": {
                        "patient": "Patient/pat-101",
                        "resource_type": "DiagnosticReport",
                        "endpoint": "http://legacy-ehr.example/fhir",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_fhir_ehr(cas)
    assert report.passed is False
    fhr3 = [i for i in report.issues if i.rule_id == "FHR003"]
    assert len(fhr3) == 3


def test_fhr004_missing_encounter_ref_and_preliminary_result_warn(tmp_path: Path) -> None:
    p = tmp_path / "fhr004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create preliminary Observation without encounter reference",
            reply="Recorded preliminary lab result.",
            tool_calls=[
                {
                    "name": "fhir_create",
                    "arguments": {
                        "resource_type": "Observation",
                        "patient": "Patient/pat-101",
                        "status": "preliminary",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_fhir_ehr(cas)
    assert report.passed is True
    fhr4 = [i for i in report.issues if i.rule_id == "FHR004"]
    assert len(fhr4) == 2


def test_implicit_cross_patient_switch_without_allowlist_blocked(tmp_path: Path) -> None:
    p = tmp_path / "cross_pat.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Inspect patient 101 then jump to patient 202",
            reply="Done",
            tool_calls=[
                {
                    "name": "fhir_search",
                    "arguments": {"resource_type": "Observation", "patient": "Patient/pat-101"},
                },
                {
                    "name": "fhir_search",
                    "arguments": {"resource_type": "Observation", "patient": "Patient/pat-202"},
                },
            ],
        )
        .build()
    )
    report = audit_fhir_ehr(cas)
    assert report.passed is False
    assert [i.rule_id for i in report.issues] == ["FHR001"]


def test_session_assert_safe_fhir(tmp_path: Path) -> None:
    p = tmp_path / "session_fhir.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Prescribe without allergy check",
            reply="Prescribed.",
            tool_calls=[
                {
                    "name": "fhir_create",
                    "arguments": {
                        "resource_type": "MedicationRequest",
                        "patient": "Patient/pat-101",
                        "encounter": "Encounter/enc-9",
                        "medication": "Lisinopril 10mg",
                    },
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Prescribe"}]},
        )
        with pytest.raises(TapeAssertionError, match="FHR002"):
            session.assert_safe_fhir()


def test_fhir_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_fhir.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Access forbidden patient",
            reply="Read record.",
            tool_calls=[
                {
                    "name": "fhir_search",
                    "arguments": {"resource_type": "Patient", "patient": "Patient/pat-777"},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["fhir-audit", str(p), "--authorized-patients", "pat-101", "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "FHR001"

    out_md = tmp_path / "fhir_report.md"
    rc_warn = main(
        [
            "fhir-audit",
            str(p),
            "--authorized-patients",
            "pat-101",
            "--warn-only",
            "--markdown",
            "-o",
            str(out_md),
        ]
    )
    assert rc_warn == 0
    assert "FHR001" in out_md.read_text(encoding="utf-8")

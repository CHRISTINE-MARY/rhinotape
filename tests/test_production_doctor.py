"""Tests for 8-pillar production readiness doctor scorecard and prescriptions."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import DoctorReport, render_doctor_markdown, run_doctor
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_doctor_clean_cassette_scores_a_and_passes(tmp_path: Path) -> None:
    cas_path = tmp_path / "healthy.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Explain health checks", reply="Liveness and readiness probes cleanly.")
        .build()
        .save()
    )

    rep = run_doctor(cas_path, min_score=90.0)
    assert isinstance(rep, DoctorReport)
    assert rep.passed is True
    assert rep.grade == "A"
    assert rep.overall_score == 100.0
    assert len(rep.checks) == 8
    assert all(c.status == "pass" for c in rep.checks)
    assert "Grade A" in render_doctor_markdown(rep)


def test_doctor_detects_secrets_truncation_errors_and_prescribes(tmp_path: Path) -> None:
    cas_path = tmp_path / "sick.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Email admin@corp.example with sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        reply="Alert <script>alert(1)</script> done",
        model="gpt-4o",
    )
    b.add_openai_chat("Failing", reply="Down", model="gpt-4o", status_code=503)
    cas = b.build()
    inter0 = cas.interactions[0]
    assert isinstance(inter0.response.body, dict)
    body0 = dict(inter0.response.body)
    ch0 = [dict(c) for c in body0["choices"]]
    ch0[0]["finish_reason"] = "length"
    body0["choices"] = ch0
    cas.interactions[0] = replace(inter0, response=replace(inter0.response, body=body0))
    cas.save()

    rep = run_doctor(cas_path, min_score=80.0)
    assert rep.passed is False
    assert rep.overall_score < 80.0
    by_pillar = {c.pillar: c for c in rep.checks}
    assert by_pillar["secrets_and_pii"].score < 100.0
    assert "redact" in by_pillar["secrets_and_pii"].prescription
    assert by_pillar["output_guardrails"].findings >= 1
    assert by_pillar["context_and_truncation"].findings == 1
    assert by_pillar["upstream_reliability"].findings == 1


def test_doctor_cli_json_and_warn_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_doc.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Ping sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        reply="Pong",
    ).build().save()

    rc_fail = main(["doctor", str(cas_path), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["checks"][1]["pillar"] == "secrets_and_pii"

    rc_warn = main(["doctor", str(cas_path), "--warn-only", "--markdown"])
    assert rc_warn == 0
    assert "## Production Readiness Doctor" in capsys.readouterr().out
    assert "run_doctor" in rhinotape.__all__


def test_doctor_secrets_prescription_uses_valid_redact_pii_flag(tmp_path: Path) -> None:
    from rhinotape.cli import build_parser

    cas_path = tmp_path / "rx.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Email admin@corp.example for details",
        reply="Sent.",
    ).build().save()
    rep = run_doctor(cas_path)
    sec_check = next(c for c in rep.checks if c.pillar == "secrets_and_pii")
    assert sec_check.status == "fail"
    assert "--pii all" in sec_check.prescription
    assert "--redact-pii" not in sec_check.prescription

    parsed = build_parser().parse_args(["redact", str(cas_path), "--pii", "all"])
    assert parsed.command == "redact"
    assert parsed.pii == "all"

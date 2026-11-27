"""Tests for native CI workflow annotations, job summaries, GitLab CodeQuality, and JUnit."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    collect_ci_report,
    render_ci_junit_xml,
    render_github_annotations,
    render_github_step_summary,
    render_gitlab_codequality,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def _build_fixture_cassette(cas_path: Path) -> Path:
    builder = CassetteBuilder(cas_path)
    builder.add_openai_chat(
        "Check status",
        reply="Alert <script>alert(1)</script> found, status incomplete",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=20,
        latency_ms=850.0,
    )
    builder.add_openai_chat(
        "Retry call",
        reply="Upstream failed",
        model="gpt-4o",
        status_code=502,
        latency_ms=100.0,
    )
    cas = builder.build()
    first = cas.interactions[0]
    assert isinstance(first.response.body, dict)
    body = dict(first.response.body)
    choices = [dict(c) for c in body["choices"]]
    choices[0]["finish_reason"] = "length"
    body["choices"] = choices
    cas.interactions[0] = replace(first, response=replace(first.response, body=body))
    cas.save()
    return cas_path


def test_collect_ci_report_and_github_formats(tmp_path: Path) -> None:
    cas_path = _build_fixture_cassette(tmp_path / "suite" / "agent.tape.json")
    summary = collect_ci_report(cas_path.parent, max_latency_ms=500.0)
    assert summary.cassettes_checked == 1
    assert summary.total_calls == 2
    assert summary.passed is False
    rule_ids = {a.rule_id for a in summary.annotations}
    assert {"CI001", "CI002", "CI003", "CI004"}.issubset(rule_ids)

    gh = render_github_annotations(summary)
    assert "::error file=" in gh
    assert "::warning file=" in gh
    assert "Guardrail%3A" in gh or "title=" in gh

    step_md = render_github_step_summary(summary)
    assert "## rhinotape CI Report — FAIL" in step_md
    assert "CI002" in step_md


def test_gitlab_codequality_and_junit_xml_formats(tmp_path: Path) -> None:
    cas_path = _build_fixture_cassette(tmp_path / "ci_fail.tape.json")
    summary = collect_ci_report(cas_path)

    gl_raw = render_gitlab_codequality(summary)
    gl_items = json.loads(gl_raw)
    assert isinstance(gl_items, list) and len(gl_items) >= 2
    assert all(
        {"description", "check_name", "fingerprint", "severity", "location"} <= item.keys()
        for item in gl_items
    )
    assert any(item["severity"] == "major" for item in gl_items)

    junit_raw = render_ci_junit_xml(summary)
    root = ET.fromstring(junit_raw)
    assert root.tag == "testsuite"
    assert int(root.attrib["failures"]) >= 1
    assert root.findall("./testcase/failure")


def test_clean_cassette_passes_all_reporters(tmp_path: Path) -> None:
    cas_path = tmp_path / "healthy.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Hello", reply="Hi!", latency_ms=20.0).build().save()
    summary = collect_ci_report(cas_path, max_cost_usd=1.0, max_latency_ms=200.0)
    assert summary.passed is True
    assert summary.annotations == ()
    assert "::notice title=rhinotape CI::" in render_github_annotations(summary)
    assert render_gitlab_codequality(summary).strip() == "[]"
    root = ET.fromstring(render_ci_junit_xml(summary))
    assert root.attrib["failures"] == "0"


def test_ci_report_cli_step_summary_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = _build_fixture_cassette(tmp_path / "cli_ci.tape.json")
    summary_file = tmp_path / "step_summary.md"

    rc = main(
        [
            "ci-report",
            str(cas_path),
            "--format",
            "gitlab",
            "--step-summary-file",
            str(summary_file),
        ]
    )
    assert rc == 1
    parsed = json.loads(capsys.readouterr().out)
    assert isinstance(parsed, list)
    assert "## rhinotape CI Report — FAIL" in summary_file.read_text(encoding="utf-8")

    rc_warn = main(["ci-report", str(cas_path), "--format", "json", "--warn-only"])
    assert rc_warn == 0
    assert json.loads(capsys.readouterr().out)["passed"] is False
    assert "collect_ci_report" in rhinotape.__all__

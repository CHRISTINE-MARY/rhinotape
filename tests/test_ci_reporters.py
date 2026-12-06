"""Tests for native CI workflow annotations, job summaries, GitLab CodeQuality, and JUnit."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    CIAnnotation,
    CIReportSummary,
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


def test_junit_xml_sanitizes_xml10_forbidden_control_chars_and_preserves_valid_whitespace() -> None:
    forbidden = "\x1b[31mANSI\x1b[0m\x00\x07\x08\x0b\x0c\x1f\ud800\udfff\ufffe\uffff"
    valid_tail = "tab\there\nnewline — 日本語 café 🚀"
    payload = f"{forbidden}::{valid_tail}"

    clean_summary = CIReportSummary(
        target=f"suite/{payload}",
        cassettes_checked=1,
        total_calls=1,
        total_tokens=10,
        total_cost_usd=0.0001,
        annotations=(),
        passed=True,
    )
    clean_xml = render_ci_junit_xml(clean_summary)
    clean_root = ET.fromstring(clean_xml)
    ET.fromstring(clean_xml.encode("utf-8"))
    clean_tc = clean_root.find("./testcase")
    assert clean_tc is not None
    assert valid_tail in clean_tc.attrib["name"]
    assert "\ufffd" in clean_tc.attrib["name"]
    for bad_ch in ("\x1b", "\x00", "\x07", "\x08", "\x0b", "\x0c", "\x1f", "\ufffe", "\uffff"):
        assert bad_ch not in clean_xml

    failing_summary = CIReportSummary(
        target=f"target/{payload}",
        cassettes_checked=1,
        total_calls=2,
        total_tokens=42,
        total_cost_usd=0.001,
        annotations=(
            CIAnnotation(
                severity="error",
                file=f"tapes/{payload}.tape.json",
                line=3,
                title=f"Title {payload}",
                message=f"Error detail {payload}",
                rule_id=f"CI002-{payload}",
            ),
            CIAnnotation(
                severity="warn\x07\x1b[33m",
                file=f"tapes/warn_{payload}.tape.json",
                line=5,
                title=f"Warn {payload}",
                message=f"Warning detail {payload}",
                rule_id=f"CI003-{payload}",
            ),
        ),
        passed=False,
    )
    failing_xml = render_ci_junit_xml(failing_summary)
    root = ET.fromstring(failing_xml)
    ET.fromstring(failing_xml.encode("utf-8"))
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "1"

    testcases = root.findall("./testcase")
    assert len(testcases) == 2

    err_tc, warn_tc = testcases
    assert valid_tail in err_tc.attrib["classname"]
    assert valid_tail in err_tc.attrib["name"]
    assert "\ufffd" in err_tc.attrib["classname"]
    assert "\ufffd" in err_tc.attrib["name"]

    fail_el = err_tc.find("./failure")
    assert fail_el is not None
    assert valid_tail in fail_el.attrib["message"]
    assert valid_tail in fail_el.attrib["type"]
    assert fail_el.text is not None and valid_tail in fail_el.text
    assert "\ufffd" in fail_el.attrib["message"]
    assert "\ufffd" in fail_el.text

    sys_out = warn_tc.find("./system-out")
    assert sys_out is not None and sys_out.text is not None
    assert valid_tail in sys_out.text
    assert "\ufffd" in sys_out.text

    # Fingerprint / CodeQuality also remain safe when surrogates are present
    gl_items = json.loads(render_gitlab_codequality(failing_summary))
    assert len(gl_items) == 2 and all(len(it["fingerprint"]) == 32 for it in gl_items)


def test_junit_xml_end_to_end_cassette_with_ansi_and_control_chars(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "ansi_ctrl.tape.json"
    noisy_model = "gpt-4o-\x1b[31mERR\x1b[0m-\x00\x07\x1f\ufffe\uffff-\t\n日本語"
    CassetteBuilder(cas_path).add_openai_chat(
        "Ping",
        reply="Upstream crashed",
        model=noisy_model,
        status_code=502,
    ).build().save()

    rc = main(["ci-report", str(cas_path), "--format", "junit", "--warn-only"])
    assert rc == 0
    junit_out = capsys.readouterr().out
    root = ET.fromstring(junit_out)
    fail_el = root.find("./testcase/failure")
    assert fail_el is not None and fail_el.text is not None
    assert "日本語" in fail_el.text
    assert "\t\n" in fail_el.text
    assert "\ufffd" in fail_el.text


def test_github_annotations_and_step_summary_escape_injection_delimiters() -> None:
    summary = CIReportSummary(
        target="suite/a|b\nc`d\\e",
        cassettes_checked=1,
        total_calls=1,
        total_tokens=10,
        total_cost_usd=0.0005,
        annotations=(
            CIAnnotation(
                severity="error",
                file="dir,1:2/file%25\r\n|name`x`.tape.json",
                line=2,
                title="Guardrail: a,b%100\r\n::error::injected|title",
                message="Line 1 50%\r\n::error file=spoof::injected \\| `code`",
                rule_id="CI|002\nX",
            ),
        ),
        passed=False,
    )

    gh = render_github_annotations(summary)
    gh_lines = gh.splitlines()
    assert len(gh_lines) == 1
    assert gh_lines[0].startswith("::error ")
    assert "file=dir%2C1%3A2/file%2525%0D%0A|name`x`.tape.json" in gh_lines[0]
    assert "title=Guardrail%3A a%2Cb%25100%0D%0A%3A%3Aerror%3A%3Ainjected|title" in gh_lines[0]
    assert "::Line 1 50%25%0D%0A::error file=spoof::injected \\| `code`" in gh_lines[0]

    step_md = render_github_step_summary(summary)
    # Split into two GFM tables (metrics table and annotations table) and check column counts
    tables = [
        [ln for ln in block.splitlines() if ln.startswith("|")]
        for block in step_md.split("\n\n")
        if any(ln.startswith("|") for ln in block.splitlines())
    ]
    assert len(tables) == 2
    for tbl in tables:
        expected_pipes = tbl[0].count("|")
        for row in tbl:
            # Strip escaped backslashes first, then escaped pipes
            unescaped = row.replace("\\\\", "").replace("\\|", "")
            assert unescaped.count("|") == expected_pipes

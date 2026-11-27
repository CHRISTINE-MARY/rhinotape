"""Tests for flaky eval & replay Beta-Binomial analyzer and expiring quarantine manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.eval_runner import EvalCaseResult, EvalSuiteReport
from rhinotape.quarantine import (
    analyze_run_flakiness,
    build_quarantine_manifest,
    render_quarantine_markdown,
)


def test_flake_score_and_status_classification() -> None:
    runs = [
        {"stable_ok": True, "fifty_fifty_flake": True, "always_bad": False},
        {"stable_ok": True, "fifty_fifty_flake": False, "always_bad": False},
        {"stable_ok": True, "fifty_fifty_flake": True, "always_bad": False},
        {"stable_ok": True, "fifty_fifty_flake": False, "always_bad": False},
    ]
    rep = analyze_run_flakiness(runs)
    assert rep.passed is False
    assert rep.total_cases == 3
    assert rep.stable_pass_count == 1
    assert rep.flaky_count == 1
    assert rep.consistent_fail_count == 1
    by_id = {c.case_id: c for c in rep.cases}
    assert by_id["fifty_fifty_flake"].flake_score == pytest.approx(1.0)
    assert by_id["stable_ok"].flake_score == pytest.approx(0.0)
    assert rep.unquarantined_failures == ["always_bad", "fifty_fifty_flake"]


def test_junit_xml_multi_run_ingestion(tmp_path: Path) -> None:
    xml_1 = tmp_path / "run1.xml"
    xml_1.write_text(
        '<?xml version="1.0"?><testsuite tests="2">'
        '<testcase classname="eval" name="test_a"/>'
        '<testcase classname="eval" name="test_b"><failure message="drift"/></testcase>'
        "</testsuite>",
        encoding="utf-8",
    )
    xml_2 = tmp_path / "run2.xml"
    xml_2.write_text(
        '<?xml version="1.0"?><testsuite tests="2">'
        '<testcase classname="eval" name="test_a"/>'
        '<testcase classname="eval" name="test_b"/>'
        "</testsuite>",
        encoding="utf-8",
    )
    rep = analyze_run_flakiness([xml_1, xml_2])
    assert rep.passed is False
    assert rep.flaky_count == 1
    assert rep.unquarantined_failures == ["eval::test_b"]


def test_quarantine_manifest_suppresses_active_flake_until_expiry() -> None:
    runs = [
        {"stable": True, "flaky_eval": True},
        {"stable": True, "flaky_eval": False},
    ]
    pre_rep = analyze_run_flakiness(runs)
    manifest = build_quarantine_manifest(pre_rep, ttl_days=7, base_date="2026-11-20")
    assert len(manifest["entries"]) == 1
    assert manifest["entries"][0]["expires_at"] == "2026-11-27"

    active_rep = analyze_run_flakiness(
        runs, quarantine_manifest=manifest, reference_date="2026-11-25"
    )
    assert active_rep.passed is True
    assert active_rep.expired_quarantine_cases == []

    expired_rep = analyze_run_flakiness(
        runs, quarantine_manifest=manifest, reference_date="2026-11-28"
    )
    assert expired_rep.passed is False
    assert expired_rep.expired_quarantine_cases == ["flaky_eval"]


def test_consistent_fail_remains_blocked_even_when_flaky_allowed() -> None:
    runs = [
        {"flake": True, "broken": False},
        {"flake": False, "broken": False},
    ]
    rep = analyze_run_flakiness(runs, fail_on_unquarantined_flaky=False)
    assert rep.passed is False
    assert rep.unquarantined_failures == ["broken"]


def test_quarantine_cli_write_manifest_and_enforce(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r1 = tmp_path / "r1.json"
    r2 = tmp_path / "r2.json"
    r1.write_text(json.dumps({"results": {"ok": True, "flaky": True}}), encoding="utf-8")
    r2.write_text(json.dumps({"results": {"ok": True, "flaky": False}}), encoding="utf-8")
    man_path = tmp_path / "quarantine.json"

    assert (
        cli_main(
            [
                "quarantine",
                "--run",
                str(r1),
                "--run",
                str(r2),
                "--write-manifest",
                str(man_path),
                "--ttl-days",
                "10",
                "--reference-date",
                "2026-11-20",
                "--json",
            ]
        )
        == 1
    )
    _ = capsys.readouterr()
    assert man_path.exists()

    assert (
        cli_main(
            [
                "quarantine",
                "--run",
                str(r1),
                "--run",
                str(r2),
                "--manifest",
                str(man_path),
                "--reference-date",
                "2026-11-25",
                "--json",
            ]
        )
        == 0
    )
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["passed"] is True


def test_quarantine_validation_and_exports() -> None:
    with pytest.raises(ValueError, match="at least one run"):
        analyze_run_flakiness([])
    rep = analyze_run_flakiness([{"a": True}, {"a": False}])
    with pytest.raises(ValueError, match="ttl_days"):
        build_quarantine_manifest(rep, ttl_days=0)

    for sym in (
        "FlakeCaseStats",
        "QuarantineEntry",
        "QuarantineReport",
        "analyze_run_flakiness",
        "build_quarantine_manifest",
        "render_quarantine_markdown",
        "render_quarantine_text",
    ):
        assert sym in rhinotape.__all__


def test_eval_suite_report_objects_and_markdown_render(tmp_path: Path) -> None:
    def _eval_rep(passed_b: bool) -> EvalSuiteReport:
        results = [
            EvalCaseResult(
                name="case_a",
                cassette=str(tmp_path / "a.tape.json"),
                passed=True,
                checks_passed=1,
                checks_total=1,
                failures=[],
                calls=1,
                tokens=10,
                cost_usd=0.0,
                latency_ms=10.0,
            ),
            EvalCaseResult(
                name="case_b",
                cassette=str(tmp_path / "b.tape.json"),
                passed=passed_b,
                checks_passed=1 if passed_b else 0,
                checks_total=1,
                failures=[] if passed_b else ["drift"],
                calls=1,
                tokens=12,
                cost_usd=0.0,
                latency_ms=12.0,
            ),
        ]
        passed_cnt = sum(1 for c in results if c.passed)
        return EvalSuiteReport(
            suite_name="suite",
            total_cases=2,
            passed_cases=passed_cnt,
            failed_cases=2 - passed_cnt,
            pass_rate=passed_cnt / 2.0,
            total_calls=2,
            total_tokens=22,
            total_cost_usd=0.0,
            total_latency_ms=22.0,
            results=results,
        )

    rep = analyze_run_flakiness([_eval_rep(True), _eval_rep(False)])
    assert rep.flaky_count == 1
    md = render_quarantine_markdown(rep)
    assert "`case_b`" in md
    assert "`flaky`" in md

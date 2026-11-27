"""Tests for statistical two-sample KS and Jensen-Shannon cohort drift detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    DriftReport,
    detect_cohort_drift,
    jensen_shannon_divergence,
    ks_two_sample,
    render_drift_markdown,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_ks_two_sample_and_js_divergence_math() -> None:
    assert ks_two_sample([10.0, 20.0, 30.0], [10.0, 20.0, 30.0]) == 0.0
    assert ks_two_sample([10.0, 20.0], [100.0, 200.0]) == 1.0
    assert ks_two_sample([], [1.0]) == 0.0

    assert jensen_shannon_divergence(["alpha beta"], ["alpha beta"]) == 0.0
    assert jensen_shannon_divergence(["alpha beta"], ["gamma delta"]) == 1.0


def test_detect_cohort_drift_stable_vs_regressed(tmp_path: Path) -> None:
    base_path = tmp_path / "base.tape.json"
    b1 = CassetteBuilder(base_path)
    for _ in range(4):
        b1.add_openai_chat(
            "Summarize docs",
            reply="Deployment healthy with nominal memory usage.",
            model="gpt-4o",
            input_tokens=100,
            output_tokens=20,
            latency_ms=80.0,
        )
    b1.build().save()

    cand_ok = tmp_path / "cand_ok.tape.json"
    b2 = CassetteBuilder(cand_ok)
    for _ in range(4):
        b2.add_openai_chat(
            "Summarize docs",
            reply="Deployment healthy with nominal memory usage.",
            model="gpt-4o",
            input_tokens=102,
            output_tokens=21,
            latency_ms=85.0,
        )
    b2.build().save()

    stable = detect_cohort_drift(base_path, cand_ok)
    assert isinstance(stable, DriftReport)
    assert stable.passed is True
    assert stable.output_js_divergence == 0.0

    cand_bad = tmp_path / "cand_bad.tape.json"
    b3 = CassetteBuilder(cand_bad)
    for _ in range(4):
        b3.add_openai_chat(
            "Summarize docs",
            reply="Error refused panic exception crash timeout alert.",
            model="gpt-4o",
            input_tokens=400,
            output_tokens=120,
            latency_ms=650.0,
            status_code=500,
        )
    b3.build().save()

    drifted = detect_cohort_drift(base_path, cand_bad)
    assert drifted.passed is False
    assert drifted.output_js_divergence > 0.35
    assert drifted.error_rate_delta == 1.0
    assert any(m.metric == "latency_ms" and m.drifted for m in drifted.metrics)
    assert "Cohort Drift Report" in render_drift_markdown(drifted)


def test_drift_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = tmp_path / "b.tape.json"
    cand = tmp_path / "c.tape.json"
    CassetteBuilder(base).add_openai_chat(
        "Q", reply="Fast concise answer", latency_ms=20.0, input_tokens=10, output_tokens=5
    ).build().save()
    CassetteBuilder(cand).add_openai_chat(
        "Q",
        reply="Completely different vocabulary verbose trace output",
        latency_ms=500.0,
        input_tokens=200,
        output_tokens=100,
    ).build().save()

    rc_ok = main(["drift", str(base), str(cand), "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    rc_strict = main(["drift", str(base), str(cand), "--strict"])
    assert rc_strict == 1
    assert "detect_cohort_drift" in rhinotape.__all__

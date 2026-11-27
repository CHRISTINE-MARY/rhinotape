"""Tests for statistical A/B experiment analyzer with Welch t-test and bootstrap CIs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    analyze_ab_experiment,
    render_experiment_markdown,
    render_experiment_text,
    welch_t_test,
)
from rhinotape.cli import main


def test_welch_t_test_separates_shifted_and_identical_samples() -> None:
    t_same, p_same = welch_t_test([10.0, 10.0, 10.0], [10.0, 10.0, 10.0])
    assert t_same == 0.0
    assert p_same == 1.0

    t_diff, p_diff = welch_t_test(
        [100.0, 105.0, 98.0, 102.0, 101.0, 99.0],
        [45.0, 48.0, 44.0, 47.0, 46.0, 43.0],
    )
    assert t_diff < -10.0
    assert p_diff < 0.001

    assert welch_t_test([1.0], [2.0]) == (0.0, 1.0)


def test_ab_experiment_detects_significant_improvement(tmp_path: Path) -> None:
    ctrl = tmp_path / "control.tape.json"
    treat = tmp_path / "treatment.tape.json"

    bc = CassetteBuilder()
    bt = CassetteBuilder()
    for i in range(10):
        bc.add_openai_chat(
            f"Classify {i}",
            reply="yes",
            model="gpt-4o",
            input_tokens=1000 + i * 10,
            output_tokens=100,
            latency_ms=300.0 + (i % 3) * 5.0,
        )
        bt.add_openai_chat(
            f"Classify {i}",
            reply="yes",
            model="gpt-4o-mini",
            input_tokens=1000 + i * 10,
            output_tokens=100,
            latency_ms=80.0 + (i % 3) * 4.0,
        )
    bc.save(ctrl)
    bt.save(treat)

    rep = analyze_ab_experiment(ctrl, treat)
    assert rep.verdict == "SIGNIFICANT_IMPROVEMENT"
    by_m = {m.metric: m for m in rep.metrics}
    assert by_m["latency_ms"].significant is True
    assert by_m["latency_ms"].delta < 0.0
    assert by_m["cost_usd"].significant is True
    assert by_m["cost_usd"].delta < 0.0
    assert "A/B Experiment Verdict: SIGNIFICANT_IMPROVEMENT" in render_experiment_text(rep)


def test_ab_experiment_detects_significant_regression(tmp_path: Path) -> None:
    ctrl = tmp_path / "ctrl_ok.tape.json"
    treat = tmp_path / "treat_bad.tape.json"

    bc = CassetteBuilder()
    bt = CassetteBuilder()
    for i in range(8):
        bc.add_openai_chat(f"Q{i}", reply="ok", model="gpt-4o-mini", latency_ms=40.0 + i)
        bt.add_openai_chat(
            f"Q{i}",
            reply="err" if i % 2 == 0 else "ok",
            model="gpt-4o-mini",
            status_code=500 if i % 2 == 0 else 200,
            latency_ms=220.0 + i * 5.0,
        )
    bc.save(ctrl)
    bt.save(treat)

    rep = analyze_ab_experiment(ctrl, treat)
    assert rep.verdict == "SIGNIFICANT_REGRESSION"
    md = render_experiment_markdown(rep)
    assert "## A/B Experiment Analysis: `SIGNIFICANT_REGRESSION`" in md


def test_ab_experiment_inconclusive_on_tiny_noisy_sample(tmp_path: Path) -> None:
    ctrl = tmp_path / "tiny_c.tape.json"
    treat = tmp_path / "tiny_t.tape.json"
    CassetteBuilder().add_openai_chat("Q1", reply="ok", latency_ms=40.0).add_openai_chat(
        "Q2", reply="ok", latency_ms=60.0
    ).save(ctrl)
    CassetteBuilder().add_openai_chat("Q1", reply="ok", latency_ms=45.0).add_openai_chat(
        "Q2", reply="ok", latency_ms=55.0
    ).save(treat)

    rep = analyze_ab_experiment(ctrl, treat)
    assert rep.verdict == "INCONCLUSIVE"
    by_m = {m.metric: m for m in rep.metrics}
    assert by_m["latency_ms"].recommended_n_per_arm == 10000


def test_ab_experiment_seeded_bootstrap_cli_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ctrl = tmp_path / "c.tape.json"
    treat = tmp_path / "t.tape.json"
    bc = CassetteBuilder()
    bt = CassetteBuilder()
    for i in range(6):
        bc.add_openai_chat(f"P{i}", reply="a", model="gpt-4o", latency_ms=100.0 + i)
        bt.add_openai_chat(f"P{i}", reply="b", model="gpt-4o-mini", latency_ms=50.0 + i)
    bc.save(ctrl)
    bt.save(treat)

    r1 = analyze_ab_experiment(ctrl, treat, seed=123)
    r2 = analyze_ab_experiment(ctrl, treat, seed=123)
    assert r1.to_dict() == r2.to_dict()

    rc = main(["experiment", str(ctrl), str(treat), "--seed", "123", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "SIGNIFICANT_IMPROVEMENT"

    for sym in (
        "ExperimentMetricResult",
        "ExperimentReport",
        "analyze_ab_experiment",
        "render_experiment_markdown",
        "render_experiment_text",
        "welch_t_test",
    ):
        assert sym in rhinotape.__all__

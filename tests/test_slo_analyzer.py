"""Tests for Wave 32 tail-latency & error-budget SLO evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    SLOReport,
    SLOSpec,
    SQLiteCassetteStore,
    evaluate_slo,
    percentile,
    render_slo_markdown,
    render_slo_text,
)
from rhinotape.cli import main as cli_main


def test_percentile_math_and_slo_evaluation_pass_and_breach(tmp_path: Path) -> None:
    assert percentile([], 95.0) == 0.0
    assert percentile([42.0], 99.0) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == 30.0
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)

    builder = CassetteBuilder(tmp_path / "latencies.tape.json")
    for idx, lat in enumerate([50.0, 100.0, 150.0, 200.0, 900.0]):
        status = 500 if idx == 4 else 200
        builder.add_openai_chat(
            f"q{idx}",
            reply=f"r{idx}",
            latency_ms=lat,
            status_code=status,
        )
    cas = builder.build()

    ok_rep = evaluate_slo(cas, SLOSpec(max_p50_latency_ms=200.0, max_p95_latency_ms=1000.0))
    assert isinstance(ok_rep, SLOReport)
    assert ok_rep.passed is True
    assert ok_rep.p50_latency_ms == 150.0
    assert ok_rep.error_rate == 0.2
    assert "PASS" in render_slo_text(ok_rep)
    assert "SLO Report" in render_slo_markdown(ok_rep)

    bad_rep = evaluate_slo(
        cas,
        SLOSpec(max_p95_latency_ms=400.0, max_error_rate=0.05),
    )
    assert bad_rep.passed is False
    assert {b.metric for b in bad_rep.breaches} == {"p95_latency_ms", "error_rate"}


def test_slo_sqlite_target_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "slo.db"
    c1 = (
        CassetteBuilder(tmp_path / "a.tape.json")
        .add_openai_chat("1", reply="ok", latency_ms=80.0)
        .build()
    )
    c2 = (
        CassetteBuilder(tmp_path / "b.tape.json")
        .add_openai_chat("2", reply="slow", latency_ms=800.0)
        .build()
    )
    with SQLiteCassetteStore(db_path) as store:
        store.save("a.tape.json", c1)
        store.save("b.tape.json", c2)

    assert cli_main(["slo", str(db_path), "--max-p95-ms", "1000", "--json"]) == 0
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["passed"] is True
    assert ok_out["total_calls"] == 2

    assert cli_main(["slo", str(db_path), "--max-p95-ms", "500", "--json"]) == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["passed"] is False
    assert bad_out["breaches"][0]["metric"] == "p95_latency_ms"

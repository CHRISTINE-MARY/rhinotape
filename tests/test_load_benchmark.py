"""Tests for async concurrency, throughput, and latency replay benchmark harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    LoadBenchmarkResult,
    render_benchmark_markdown,
    run_replay_benchmark,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_async_replay_benchmark_from_file_and_memory(tmp_path: Path) -> None:
    cas_path = tmp_path / "bench.tape.json"
    cas = (
        CassetteBuilder(cas_path)
        .add_openai_chat("Bench ping", reply="Bench pong", model="gpt-4o", latency_ms=20.0)
        .build()
    )
    cas.save()

    rep_file = run_replay_benchmark(cas_path, total_requests=25, concurrency=5)
    assert isinstance(rep_file, LoadBenchmarkResult)
    assert rep_file.passed is True
    assert rep_file.succeeded == 25
    assert rep_file.failed == 0
    assert rep_file.requests_per_second > 0.0
    assert rep_file.p95_latency_ms >= rep_file.p50_latency_ms
    assert "Async Replay Benchmark" in render_benchmark_markdown(rep_file)

    mem_cas = (
        CassetteBuilder(tmp_path / "unsaved.tape.json").add_openai_chat("Mem", reply="Ok").build()
    )
    rep_mem = run_replay_benchmark(mem_cas, total_requests=10, concurrency=3)
    assert rep_mem.passed is True
    assert rep_mem.succeeded == 10


def test_benchmark_validation_and_threshold_gate(tmp_path: Path) -> None:
    cas_path = tmp_path / "bench_gate.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Gate", reply="Ok").build().save()

    with pytest.raises(ValueError, match="total_requests"):
        run_replay_benchmark(cas_path, total_requests=0)
    with pytest.raises(ValueError, match="concurrency"):
        run_replay_benchmark(cas_path, concurrency=0)

    rep_strict = run_replay_benchmark(
        cas_path,
        total_requests=12,
        concurrency=4,
        max_p95_ms=0.0,
    )
    assert rep_strict.passed is False


def test_bench_cli_json_and_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_bench.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("Hi", reply="Hello").build().save()

    rc = main(["bench", str(cas_path), "--requests", "15", "--concurrency", "5", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_requests"] == 15
    assert payload["concurrency"] == 5
    assert payload["succeeded"] == 15

    rc_fail = main(
        ["bench", str(cas_path), "--requests", "4", "--concurrency", "2", "--max-p95-ms", "0"]
    )
    assert rc_fail == 1
    _ = capsys.readouterr()
    assert "run_replay_benchmark" in rhinotape.__all__

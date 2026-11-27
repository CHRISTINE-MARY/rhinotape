"""Tests for Wave 22 quota RPM/TPM simulator and enforce_rate_limit replay hook."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    BUILTIN_QUOTA_TIERS,
    CassetteBuilder,
    QuotaSimulationReport,
    QuotaTier,
    TapeMode,
    enforce_rate_limit,
    render_quota_markdown,
    render_quota_text,
    simulate_quota,
    tape,
)
from rhinotape.cli import main as cli_main


def test_simulate_quota_detects_rpm_and_tpm_throttles(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "burst.tape.json")
    for idx in range(5):
        builder.add_openai_chat(
            f"prompt {idx}",
            reply=f"reply {idx}",
            input_tokens=400,
            output_tokens=200,
            latency_ms=10.0,
        )
    cas = builder.build()

    assert "openai-tier1" in BUILTIN_QUOTA_TIERS
    tier = QuotaTier(name="custom-strict", rpm=3, tpm=2_000)
    report = simulate_quota(cas, tier, burst_interval_ms=100.0)
    assert isinstance(report, QuotaSimulationReport)
    assert report.passed is False
    assert report.peak_rpm == 5
    assert report.peak_tpm == 3_000
    assert report.throttled_calls == 2  # calls 3 and 4 breach RPM=3 and TPM=2000
    assert report.total_wait_ms > 0.0
    assert "THROTTLED" in render_quota_text(report)
    assert "Provider Quota Simulation" in render_quota_markdown(report)

    # Spacious interval clears 60s window
    relaxed = simulate_quota(cas, tier, burst_interval_ms=25_000.0)
    assert relaxed.passed is True
    assert relaxed.throttled_calls == 0


def test_enforce_rate_limit_hook_with_deterministic_clock(tmp_path: Path) -> None:
    cas_path = tmp_path / "live_quota.tape.json"
    builder = CassetteBuilder(cas_path)
    for idx in range(4):
        builder.add_openai_chat(
            f"q{idx}",
            reply=f"ok{idx}",
            input_tokens=100,
            output_tokens=50,
        )
    builder.build().save()

    now = [100.0]
    hook = enforce_rate_limit(
        QuotaTier(name="rpm2", rpm=2),
        retry_after_s=3,
        clock=lambda: now[0],
    )
    statuses: list[int] = []
    retry_after: str | None = None
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path"), on_replay=hook):
        with httpx.Client() as client:
            for idx in range(4):
                if idx == 3:
                    now[0] += 61.0  # advance past 60s sliding window so 4th call recovers!
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "x"}]},
                )
                statuses.append(resp.status_code)
                if resp.status_code == 429:
                    retry_after = resp.headers.get("retry-after")

    assert statuses == [200, 200, 429, 200]
    assert retry_after == "3"


def test_quota_cli_output_and_fail_on_throttle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "free_gem.tape.json"
    b = CassetteBuilder(cas_path)
    for i in range(16):
        b.add_gemini_generate(f"p{i}", reply=f"r{i}", input_tokens=50, output_tokens=50)
    b.build().save()

    rc = cli_main(
        [
            "quota",
            str(cas_path),
            "--tier",
            "gemini-free",
            "--burst-interval-ms",
            "50",
            "--fail-on-throttle",
            "--json",
        ]
    )
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["throttled_calls"] == 1

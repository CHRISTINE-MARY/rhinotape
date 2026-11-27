"""Tests for Wave 35 multi-provider failover resilience analyzer & outage simulator."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    FailoverReport,
    TapeAssertionError,
    TapeMode,
    analyze_failover_resilience,
    render_failover_markdown,
    render_failover_text,
    simulate_provider_outage,
    tape,
)
from rhinotape.cli import main as cli_main


def test_simulate_provider_outage_falls_back_to_secondary_provider(tmp_path: Path) -> None:
    cas_path = tmp_path / "router.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Need help", reply="OpenAI ok", latency_ms=30.0)
        .add_anthropic_message("Need help", reply="Anthropic fallback ok", latency_ms=45.0)
        .build()
        .save()
    )

    hook = simulate_provider_outage("openai", status_code=503)
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path"), on_replay=hook) as sess:
        with httpx.Client() as client:
            r1 = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Need help"}]},
            )
            assert r1.status_code == 503
            r2 = client.post(
                "https://api.anthropic.com/v1/messages",
                json={"model": "claude-sonnet-4", "messages": [{"role": "user", "content": "x"}]},
            )
            assert r2.status_code == 200
            assert "Anthropic fallback ok" in r2.text
        sess.assert_failover_recovered()

    # Check report directly on recovered failure vs unrecovered cassette
    failover_cas = (
        CassetteBuilder(tmp_path / "recorded_failover.tape.json")
        .add_openai_chat("p1", reply="err", status_code=503, latency_ms=110.0)
        .add_anthropic_message("p1", reply="recovered", status_code=200, latency_ms=40.0)
        .build()
    )
    rep = analyze_failover_resilience(failover_cas)
    assert isinstance(rep, FailoverReport)
    assert rep.passed is True
    assert rep.primary_failures == 1
    assert rep.recovered_failures == 1
    assert rep.events[0].failed_provider == "openai"
    assert rep.events[0].recovered_provider == "anthropic"
    assert "PASS" in render_failover_text(rep)
    assert "Failover Resilience Report" in render_failover_markdown(rep)


def test_unrecovered_failover_raises_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_path = tmp_path / "unrecovered.tape.json"
    (CassetteBuilder(bad_path).add_openai_chat("p1", reply="down", status_code=503).build().save())
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "p1"}]},
            )
        with pytest.raises(TapeAssertionError):
            session.assert_failover_recovered()

    assert cli_main(["failover", str(bad_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["unrecovered_failures"] == 1

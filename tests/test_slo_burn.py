"""Tests for Google SRE multi-window, multi-burn-rate error-budget evaluator."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    evaluate_burn_rates,
    render_burn_markdown,
    render_burn_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_healthy_traffic_and_single_isolated_blip_pass() -> None:
    builder = CassetteBuilder()
    # One old isolated 500 at turn 0, then 19 clean calls -> trailing short window = 0 errors
    builder.add_openai_chat("p0", reply="err", status_code=500)
    for idx in range(1, 20):
        builder.add_openai_chat(f"p{idx}", reply="ok", status_code=200)
    cas = builder.build()

    rep = evaluate_burn_rates(cas, target_slo=0.99, short_window=5, long_window=20)
    assert rep.passed is True
    assert rep.total_events == 20
    assert rep.bad_events == 1
    assert rep.alerts == []


def test_fast_burn_dual_window_triggers_page_alert() -> None:
    builder = CassetteBuilder()
    for idx in range(10):
        builder.add_openai_chat(f"p{idx}", reply="ok", status_code=200)
    for idx in range(10, 20):
        builder.add_openai_chat(f"p{idx}", reply="overloaded", status_code=503)
    cas = builder.build()

    # 10/20 = 50% error => 50x burn (>14.4x), short 5/5 = 100% => 100x burn
    rep = evaluate_burn_rates(
        cas, target_slo=0.99, fast_burn_factor=14.4, short_window=5, long_window=20
    )
    assert rep.passed is False
    assert len(rep.alerts) == 1
    assert rep.alerts[0].tier == "fast_burn"
    assert rep.alerts[0].severity == "page"
    assert rep.remaining_budget_pct == 0.0


def test_slow_burn_triggers_ticket_and_fail_on_ticket_flag() -> None:
    builder = CassetteBuilder()
    # Target 0.90 (10% budget). Long=10, Short=4.
    # Want burn >= 2.0x (i.e. >= 20% error) and < 14.4x -> 2/4 bad on short (5x), 3/10 on long (3x)
    for idx in range(6):
        builder.add_openai_chat(f"ok{idx}", reply="ok", status_code=200)
    builder.add_openai_chat("b1", reply="err", status_code=429)
    builder.add_openai_chat("ok6", reply="ok", status_code=200)
    builder.add_openai_chat("b2", reply="err", status_code=429)
    builder.add_openai_chat("b3", reply="err", status_code=429)
    cas = builder.build()

    rep_ticket = evaluate_burn_rates(
        cas,
        target_slo=0.90,
        fast_burn_factor=14.4,
        slow_burn_factor=2.0,
        short_window=4,
        long_window=10,
        fail_on_ticket=False,
    )
    assert rep_ticket.passed is True
    assert len(rep_ticket.alerts) == 1
    assert rep_ticket.alerts[0].tier == "slow_burn"
    assert rep_ticket.alerts[0].severity == "ticket"

    rep_strict = evaluate_burn_rates(
        cas,
        target_slo=0.90,
        fast_burn_factor=14.4,
        slow_burn_factor=2.0,
        short_window=4,
        long_window=10,
        fail_on_ticket=True,
    )
    assert rep_strict.passed is False


def test_latency_slo_ms_contributes_to_error_budget_burn() -> None:
    builder = CassetteBuilder()
    for idx in range(5):
        builder.add_openai_chat(f"slow{idx}", reply="ok", latency_ms=2500.0)
    cas = builder.build()

    rep = evaluate_burn_rates(
        cas,
        target_slo=0.99,
        latency_slo_ms=1000.0,
        fast_burn_factor=14.4,
        short_window=5,
        long_window=5,
    )
    assert rep.passed is False
    assert rep.bad_events == 5
    assert rep.alerts[0].tier == "fast_burn"


def test_remaining_budget_math_exact() -> None:
    builder = CassetteBuilder()
    for idx in range(19):
        builder.add_openai_chat(f"g{idx}", reply="ok", status_code=200)
    builder.add_openai_chat("bad", reply="err", status_code=500)
    cas = builder.build()

    # 1/20 = 5% error against 10% budget (0.90 SLO) => 0.5x burn => 50% budget remaining
    rep = evaluate_burn_rates(cas, target_slo=0.90)
    assert rep.overall_burn_rate == pytest.approx(0.5)
    assert rep.remaining_budget_pct == pytest.approx(50.0)


def test_directory_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "brn.tape.json"
    b = CassetteBuilder(cas_path)
    for i in range(5):
        b.add_openai_chat(f"f{i}", reply="err", status_code=503)
    b.save(cas_path)

    rep = evaluate_burn_rates(tmp_path)
    assert rep.passed is False
    assert "PAGE" in render_burn_text(rep)
    assert "## SRE Multi-Window Error-Budget Burn Audit: `FAIL`" in render_burn_markdown(rep)
    assert evaluate_burn_rates(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        evaluate_burn_rates(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="target_slo"):
        evaluate_burn_rates(cas_path, target_slo=1.0)
    with pytest.raises(ValueError, match="long_window"):
        evaluate_burn_rates(cas_path, short_window=10, long_window=5)

    capsys.readouterr()
    assert cli_main(["burn-rate", str(cas_path), "--target-slo", "0.2"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_burn_rate_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_brn.tape.json"
    b = CassetteBuilder(cas_path)
    for i in range(5):
        b.add_openai_chat(f"e{i}", reply="fail", status_code=500)
    b.save(cas_path)

    capsys.readouterr()
    assert cli_main(["burn-rate", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["alerts"][0]["tier"] == "fast_burn"

    out_md = tmp_path / "burn.md"
    assert (
        cli_main(["burn-rate", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]) == 0
    )
    assert "| `fast_burn`" in out_md.read_text(encoding="utf-8")


def test_empty_cassette_burn_report_passes() -> None:
    cas = CassetteBuilder().build()
    rep = evaluate_burn_rates(cas)
    assert rep.passed is True
    assert rep.total_events == 0
    assert rep.remaining_budget_pct == pytest.approx(100.0)


def test_tape_session_assert_burn_rate_healthy(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_brn.tape.json"
    b = CassetteBuilder(cas_path)
    for i in range(5):
        b.add_openai_chat(f"q{i}", reply="500 error", status_code=500)
    b.save(cas_path)

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        for i in range(5):
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": f"q{i}"}]},
            )
            assert r.status_code == 500
        with pytest.raises(TapeAssertionError, match="PAGE"):
            session.assert_burn_rate_healthy()

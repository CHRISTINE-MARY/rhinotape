"""Tests for Wave 14 prompt prefix-cache analyzer & FinOps cross-model cost simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    CacheOpportunity,
    CassetteBuilder,
    FinOpsReport,
    ModelCostProjection,
    TapeNotFoundError,
    analyze_finops,
    render_finops_markdown,
    render_finops_text,
)
from rhinotape.cli import main as cli_main


def test_finops_prefix_cache_opportunities_and_projections(tmp_path: Path) -> None:
    long_system = "SYSTEM SPECIFICATION " + (
        "rule-block-abcdef0123456789 " * 250
    )  # ~6500+ chars (>1500 toks)

    cas_path = tmp_path / "agent_run.tape.json"
    CassetteBuilder(cas_path).add_anthropic_message(
        prompt="Question 1: summarize section A",
        system=long_system,
        reply="Summary A",
        model="claude-3-5-sonnet",
        input_tokens=1800,
        output_tokens=200,
        cached_input_tokens=0,
    ).add_anthropic_message(
        prompt="Question 2: summarize section B",
        system=long_system,
        reply="Summary B",
        model="claude-3-5-sonnet",
        input_tokens=1800,
        output_tokens=250,
        cached_input_tokens=0,
    ).add_anthropic_message(
        prompt="Question 3: summarize section C",
        system=long_system,
        reply="Summary C",
        model="claude-3-5-sonnet",
        input_tokens=1800,
        output_tokens=150,
        cached_input_tokens=1600,
    ).save(cas_path)

    report = analyze_finops(
        tmp_path,
        candidate_models=("claude-3-5-haiku", "gemini-2.5-flash"),
        min_prefix_tokens=512,
    )
    assert isinstance(report, FinOpsReport)
    assert report.cassettes_analyzed == 1
    assert report.total_calls == 3
    assert report.total_input_tokens == 5400
    assert report.total_cached_tokens == 1600
    assert report.actual_cache_hit_rate_pct > 25.0
    assert report.actual_cache_savings_usd > 0.0
    assert report.potential_additional_savings_usd > 0.0
    assert len(report.opportunities) == 1
    opp = report.opportunities[0]
    assert isinstance(opp, CacheOpportunity)
    assert opp.repeated_calls == 1  # Call #1 populates, call #2 missed cache, call #3 hit cache!
    assert "cache_control" in opp.recommendation

    assert len(report.model_projections) == 2
    assert all(isinstance(p, ModelCostProjection) for p in report.model_projections)
    haiku_proj, flash_proj = report.model_projections
    assert flash_proj.projected_cost_usd < haiku_proj.projected_cost_usd < report.current_cost_usd
    assert flash_proj.delta_usd < 0.0
    assert flash_proj.delta_pct is not None and flash_proj.delta_pct < 0.0

    as_dict = report.to_dict()
    assert len(as_dict["opportunities"]) == 1
    assert len(as_dict["model_projections"]) == 2
    assert "Cache Opportunities:" in render_finops_text(report)
    assert "| Candidate Model |" in render_finops_markdown(report)


def test_finops_cli_and_error_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "mini.tape.json"
    long_prompt = "Shared context " + ("chunk12345 " * 300)
    CassetteBuilder(cas).add_openai_chat(
        [{"role": "system", "content": long_prompt}, {"role": "user", "content": "one"}],
        reply="r1",
        model="gpt-4o",
        input_tokens=1000,
        output_tokens=100,
    ).add_openai_chat(
        [{"role": "system", "content": long_prompt}, {"role": "user", "content": "two"}],
        reply="r2",
        model="gpt-4o",
        input_tokens=1000,
        output_tokens=100,
    ).save(cas)

    assert (
        cli_main(
            [
                "finops",
                str(cas),
                "--models",
                "gpt-4o-mini,deepseek-chat",
                "--min-prefix-tokens",
                "500",
                "--json",
            ]
        )
        == 0
    )
    payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert payload["total_calls"] == 2
    assert payload["potential_additional_savings_usd"] > 0.0

    md_out = tmp_path / "finops.md"
    assert cli_main(["finops", str(cas), "--markdown", "-o", str(md_out)]) == 0
    assert "### rhinotape FinOps" in md_out.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        analyze_finops(cas, min_prefix_tokens=0)
    with pytest.raises(TapeNotFoundError):
        analyze_finops(tmp_path / "does_not_exist.tape.json")

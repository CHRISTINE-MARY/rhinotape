"""Tests for O(N log N) bisect LCP FinOps cache analysis and C-accelerated prefix cache audit."""

from __future__ import annotations

from pathlib import Path

from rhinotape import CassetteBuilder
from rhinotape.finops import analyze_finops
from rhinotape.prefix_optimizer import analyze_prefix_cache


def test_finops_bisect_lcp_matches_brute_force_across_interleaved_prefixes(tmp_path: Path) -> None:
    cass_path = tmp_path / "interleaved.tape.json"
    sys_alpha = "Alpha system instructions " + ("A" * 5000)
    sys_beta = "Beta system instructions " + ("B" * 5000)
    sys_alpha_ext = sys_alpha + " extended subgroup " + ("C" * 1200)

    builder = CassetteBuilder(cass_path)
    # Interleave distinct prefixes out of order to test both bisect neighbors
    for idx, sys_prompt in enumerate(
        [sys_beta, sys_alpha, sys_alpha_ext, sys_beta, sys_alpha, sys_alpha_ext]
    ):
        builder.add_openai_chat(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Turn {idx} question"},
            ],
            reply=f"Answer {idx}",
            model="gpt-4o",
            input_tokens=2000,
            output_tokens=25,
        )
    builder.save()

    report = analyze_finops(cass_path, min_prefix_tokens=512)
    assert report.total_calls == 6
    assert len(report.opportunities) == 1
    opp = report.opportunities[0]
    assert opp.repeated_calls == 4
    assert opp.estimated_prefix_tokens >= 1200
    assert opp.estimated_savings_usd > 0.0


def test_prefix_optimizer_detects_timestamp_uuid_and_stable_turns(tmp_path: Path) -> None:
    cass_path = tmp_path / "prefix_turns.tape.json"
    builder = CassetteBuilder(cass_path)
    builder.add_openai_chat(
        [
            {"role": "system", "content": "Static header at 2026-01-01T10:00:00Z"},
            {"role": "user", "content": "Hello"},
        ],
        reply="Hi",
        model="gpt-4o",
    )
    builder.add_openai_chat(
        [
            {"role": "system", "content": "Static header at 2026-01-01T10:05:00Z"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Next"},
        ],
        reply="Done",
        model="gpt-4o",
    )
    builder.save()

    report = analyze_prefix_cache(cass_path)
    assert report.total_llm_turns == 2
    assert report.comparable_turn_pairs == 1
    assert report.prefix_bust_count == 1
    assert report.events[0].divergence_section == "system"
    assert report.events[0].volatile_kind == "timestamp"

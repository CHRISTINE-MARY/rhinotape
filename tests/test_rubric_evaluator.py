"""Tests for Wave 36 deterministic weighted rubric evaluator & pairwise scorer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    RubricCriterion,
    RubricReport,
    TapeAssertionError,
    TapeMode,
    compare_rubric_pairwise,
    evaluate_rubric,
    render_rubric_markdown,
    render_rubric_text,
    tape,
)
from rhinotape.cli import main as cli_main


def test_rubric_scoring_hedging_fences_json_and_pairwise(tmp_path: Path) -> None:
    good = (
        CassetteBuilder(tmp_path / "good.tape.json")
        .add_openai_chat(
            "Explain JSON schema cleanly",
            reply='```json\n{"status": "ok", "count": 3}\n```',
            latency_ms=50.0,
        )
        .build()
    )
    hedged = (
        CassetteBuilder(tmp_path / "hedged.tape.json")
        .add_openai_chat(
            "Explain JSON schema cleanly",
            reply=(
                "As an AI language model, I apologize, but here is broken json:\n"
                '```json\n{"status": '
            ),
            latency_ms=500.0,
        )
        .build()
    )

    criteria = [
        RubricCriterion(name="no_hedge", weight=2.0, no_hedging=True),
        RubricCriterion(
            name="format",
            weight=3.0,
            balanced_code_fences=True,
            must_be_json=True,
            required_patterns=(r'"status"',),
        ),
        RubricCriterion(name="speed", weight=1.0, max_latency_ms=200.0),
    ]

    rep_good = evaluate_rubric(good, criteria, min_passing_score=0.9)
    assert isinstance(rep_good, RubricReport)
    assert rep_good.passed is True
    assert rep_good.weighted_score == 1.0
    assert "PASS" in render_rubric_text(rep_good)
    assert "Quality Rubric" in render_rubric_markdown(rep_good)

    rep_bad = evaluate_rubric(hedged, criteria, min_passing_score=0.8)
    assert rep_bad.passed is False
    assert rep_bad.weighted_score < 0.5

    pair = compare_rubric_pairwise(hedged, good, criteria)
    assert pair["winner"] == "right"
    assert pair["delta"] > 0.5


def test_session_assert_rubric_score_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "rubric_cli.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("answer", reply="As an AI language model, I cannot answer.")
        .build()
        .save()
    )

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "answer"}]},
            )
        with pytest.raises(TapeAssertionError):
            session.assert_rubric_score(
                [RubricCriterion(name="polite", no_hedging=True)],
                min_score=0.9,
            )

    rc = cli_main(["rubric", str(cas_path), "--no-hedging", "--min-score", "0.9", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["weighted_score"] == 0.0

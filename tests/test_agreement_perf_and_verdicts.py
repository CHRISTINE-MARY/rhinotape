"""Tests for Counter-accelerated Krippendorff alpha, prefix sums, and bool/fenced verdicts."""

from __future__ import annotations

from pathlib import Path

from rhinotape import CassetteBuilder, evaluate_judge_agreement, krippendorff_alpha


def test_evaluate_judge_agreement_parses_fenced_and_multiline_boolean_verdicts(
    tmp_path: Path,
) -> None:
    j1 = tmp_path / "judge1.tape.json"
    j2 = tmp_path / "judge2.tape.json"

    CassetteBuilder(j1).add_openai_chat(
        "Evaluate response quality",
        reply='```json\n{\n  "verdict": true,\n  "reason": "accurate"\n}\n```',
    ).add_openai_chat(
        "Evaluate second item",
        reply='{\n  "verdict": false\n}',
    ).save()

    CassetteBuilder(j2).add_openai_chat(
        "Evaluate response quality",
        reply='{\n  "verdict": false,\n  "reason": "hallucinated"\n}',
    ).add_openai_chat(
        "Evaluate second item",
        reply='```json\n{\n  "verdict": true\n}\n```',
    ).save()

    report = evaluate_judge_agreement({"j1": j1, "j2": j2}, warn_only=True)
    # Opposite boolean verdicts must NOT collapse to first-line '{' (100% false agreement)
    assert report.raw_agreement == 0.0
    assert report.items[0].verdicts == {"j1": "PASS", "j2": "FAIL"}
    assert report.items[1].verdicts == {"j1": "FAIL", "j2": "PASS"}
    assert report.krippendorff_alpha_score < 0.0


def test_krippendorff_alpha_ordinal_prefix_sums_and_many_raters() -> None:
    units = [[1, 1, 2, 1, 1, 2] if i % 2 == 0 else [4, 5, 5, 4, 5, 5] for i in range(40)]
    alpha_ord = krippendorff_alpha(units, level="ordinal")
    alpha_int = krippendorff_alpha(units, level="interval")
    assert 0.70 < alpha_ord <= 1.0
    assert 0.70 < alpha_int <= 1.0

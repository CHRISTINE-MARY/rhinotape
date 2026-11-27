"""Tests for inter-rater reliability metrics and Bradley-Terry Elo judge engine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape.agreement import (
    bradley_terry_ratings,
    cohen_kappa,
    evaluate_judge_agreement,
    fleiss_kappa,
    krippendorff_alpha,
)
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder


def test_cohen_kappa_exact_values() -> None:
    assert cohen_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == pytest.approx(1.0)
    assert cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == pytest.approx(0.0)
    assert cohen_kappa(
        ["Y", "Y", "Y", "N", "N", "N"],
        ["Y", "Y", "N", "N", "N", "N"],
    ) == pytest.approx(0.6666667, rel=1e-4)

    with pytest.raises(ValueError, match="Rater lengths"):
        cohen_kappa(["A"], ["A", "B"])


def test_fleiss_kappa_across_three_raters() -> None:
    perfect = [["PASS", "PASS", "PASS"], ["FAIL", "FAIL", "FAIL"], ["PASS", "PASS", "PASS"]]
    assert fleiss_kappa(perfect) == pytest.approx(1.0)

    mixed = [
        ["PASS", "PASS", "FAIL"],
        ["FAIL", "FAIL", "PASS"],
        ["PASS", "PASS", "PASS"],
        ["FAIL", "FAIL", "FAIL"],
    ]
    score = fleiss_kappa(mixed)
    assert 0.25 < score < 0.45


def test_krippendorff_alpha_nominal_ordinal_interval_with_missing() -> None:
    nominal_units = [
        ["A", "A", None],
        ["B", "B", "B"],
        ["C", "C", "C"],
        ["A", "A", "A"],
    ]
    assert krippendorff_alpha(nominal_units, level="nominal") == pytest.approx(1.0)

    # Disagreement of 1 vs 2 is smaller on interval/ordinal than 1 vs 5
    ordinal_close = [
        [1, 2, 1],
        [4, 5, 4],
        [1, 1, None],
        [5, 5, 5],
    ]
    alpha_ord = krippendorff_alpha(ordinal_close, level="ordinal")
    alpha_int = krippendorff_alpha(ordinal_close, level="interval")
    assert alpha_ord > 0.70
    assert alpha_int > 0.85


def test_bradley_terry_elo_ordering_and_mean() -> None:
    matches = [
        ("gpt-5", "claude-4", 1.0),
        ("gpt-5", "claude-4", 1.0),
        ("claude-4", "gemini-2", 1.0),
        ("claude-4", "gemini-2", 1.0),
        ("gpt-5", "gemini-2", 1.0),
        ("gpt-5", "claude-4", 0.5),
    ]
    elos = bradley_terry_ratings(matches, base_elo=1000.0)
    assert list(elos.keys()) == ["gpt-5", "claude-4", "gemini-2"]
    assert elos["gpt-5"] > elos["claude-4"] > elos["gemini-2"]
    assert sum(elos.values()) / len(elos) == pytest.approx(1000.0, abs=1e-6)


def test_evaluate_judge_agreement_cassettes_and_arena_tags(tmp_path: Path) -> None:
    j1 = (
        CassetteBuilder(tmp_path / "j1.tape.json")
        .add_openai_chat(
            "judge 1",
            reply='{"verdict": "PASS", "winner": "A"}',
            extra_request_body={"metadata": {"model_a": "alpha", "model_b": "beta"}},
        )
        .add_openai_chat(
            "judge 2",
            reply="Prefer second response [[B]]",
            extra_request_body={"metadata": {"model_a": "alpha", "model_b": "gamma"}},
        )
        .add_openai_chat("judge 3", reply="Verdict: FAIL")
        .build()
    )
    j2 = (
        CassetteBuilder(tmp_path / "j2.tape.json")
        .add_openai_chat("judge 1", reply="PASS")
        .add_openai_chat("judge 2", reply="[[B]]")
        .add_openai_chat("judge 3", reply="FAIL")
        .build()
    )
    report = evaluate_judge_agreement({"judge_a": j1, "judge_b": j2}, min_alpha=0.80)
    assert report.passed is True
    assert report.raw_agreement == pytest.approx(1.0)
    assert report.krippendorff_alpha_score == pytest.approx(1.0)
    assert report.interpretation == "almost_perfect"
    assert "alpha" in report.elo_leaderboard


def test_evaluate_judge_agreement_threshold_gate() -> None:
    report = evaluate_judge_agreement(
        {
            "r1": ["PASS", "FAIL", "PASS", "FAIL"],
            "r2": ["FAIL", "PASS", "PASS", "FAIL"],
        },
        min_alpha=0.60,
    )
    assert report.passed is False
    assert report.krippendorff_alpha_score < 0.60


def test_agreement_cli_jsonl_rater_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    c1 = tmp_path / "r1.tape.json"
    c2 = tmp_path / "r2.tape.json"
    CassetteBuilder(c1).add_openai_chat("q1", reply="PASS").add_openai_chat(
        "q2", reply="FAIL"
    ).save()
    CassetteBuilder(c2).add_openai_chat("q1", reply="PASS").add_openai_chat(
        "q2", reply="FAIL"
    ).save()

    assert (
        cli_main(
            [
                "agreement",
                "--rater",
                f"gpt={c1}",
                "--rater",
                f"claude={c2}",
                "--json",
            ]
        )
        == 0
    )
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["passed"] is True
    assert out_json["krippendorff_alpha_score"] == pytest.approx(1.0)

    jsonl_file = tmp_path / "ratings.jsonl"
    jsonl_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ratings": {"a": 5, "b": 5, "c": None},
                        "pairwise": {"model_a": "m1", "model_b": "m2", "winner": "a"},
                    }
                ),
                json.dumps(
                    {
                        "ratings": {"a": 1, "b": 1, "c": 1},
                        "pairwise": {"model_a": "m1", "model_b": "m2", "winner": "a"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    md_out = tmp_path / "agreement.md"
    assert (
        cli_main(
            [
                "agreement",
                "--jsonl",
                str(jsonl_file),
                "--level",
                "interval",
                "--markdown",
                "-o",
                str(md_out),
            ]
        )
        == 0
    )
    md_text = md_out.read_text(encoding="utf-8")
    assert "Krippendorff's Alpha" in md_text
    assert "Bradley-Terry Elo" in md_text

    for sym in (
        "AgreementReport",
        "JudgeItemVerdict",
        "bradley_terry_ratings",
        "cohen_kappa",
        "evaluate_judge_agreement",
        "fleiss_kappa",
        "krippendorff_alpha",
        "render_agreement_markdown",
        "render_agreement_text",
    ):
        assert sym in rhinotape.__all__

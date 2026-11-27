"""Tests for Wave 21 grounding, RAG citation integrity, and numeric fidelity verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    GroundingReport,
    TapeAssertionError,
    TapeMode,
    render_grounding_markdown,
    render_grounding_text,
    run_eval_suite,
    tape,
    verify_grounding,
)
from rhinotape.cli import main as cli_main


def test_grounding_passes_when_citations_urls_and_numbers_match_context(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "rag_ok.tape.json")
        .add_openai_chat(
            (
                "Context:\n"
                "[1] Revenue grew 14.5% to $1280M (https://docs.example.com/q4-report).\n"
                "[2] Churn dropped to 1.8%.\n"
                "Question: Summarize revenue and churn."
            ),
            reply=(
                "Revenue rose 14.5% reaching $1280M [1], while churn fell to 1.8% [2]. "
                "See https://docs.example.com/q4-report for details."
            ),
        )
        .build()
    )
    report = verify_grounding(
        cas,
        min_lexical_score=0.5,
        strict_numbers=True,
        check_urls=True,
        required_facts=["1280M", "1.8%"],
    )
    assert isinstance(report, GroundingReport)
    assert report.passed is True
    assert report.citations_found == 3
    assert report.valid_citations == 3
    assert report.lexical_grounding_score >= 0.5
    assert "PASS" in render_grounding_text(report)
    assert "Grounding Verification" in render_grounding_markdown(report)


def test_grounding_catches_phantom_citation_url_and_ungrounded_number(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "hallucinated.tape.json")
        .add_openai_chat(
            "Source [1]: Refund window is 30 days. API is https://api.example.com/v1.",
            reply=(
                "Per [4], the refund window is 99.5 days. Visit https://evil.example.org/phish "
                "for confirmation."
            ),
        )
        .build()
    )
    report = verify_grounding(cas, strict_numbers=True, check_urls=True)
    assert report.passed is False
    kinds = {i.kind for i in report.issues}
    evidences = {i.evidence for i in report.issues}
    assert "phantom_citation" in kinds
    assert "ungrounded_number" in kinds
    assert "[4]" in evidences
    assert "https://evil.example.org/phish" in evidences
    assert "99.5" in evidences

    # Bracket list in fenced code block should not trigger false phantom citation
    code_cas = (
        CassetteBuilder(tmp_path / "code.tape.json")
        .add_openai_chat(
            "Show Python indexing example.",
            reply="Use `arr`:\n```python\nval = arr[4]\n```\nDone.",
        )
        .build()
    )
    assert verify_grounding(code_cas).passed is True


def test_session_assert_grounded_eval_rules_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "ground_sess.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "[1] Latency SLA is 250ms.",
            reply="The latency SLA is 250ms [1] and 99.9% guaranteed per [7].",
        )
        .build()
        .save()
    )

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "sla?"}]},
            )
        with pytest.raises(TapeAssertionError):
            session.assert_grounded(strict_numbers=True)

    # Eval runner rules: no_phantom_citations & min_grounding_score
    suite_report = run_eval_suite(
        {
            "name": "Grounding Suite",
            "cases": [
                {
                    "name": "check_phantom",
                    "cassette": str(cas_path),
                    "no_phantom_citations": True,
                    "min_grounding_score": 0.4,
                }
            ],
        }
    )
    assert suite_report.passed_cases == 0
    assert any("no_phantom_citations" in f for f in suite_report.results[0].failures)

    # CLI exits 1 on phantom citation
    rc = cli_main(["grounding", str(cas_path), "--strict-numbers", "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["citations_found"] == 2
    assert out["valid_citations"] == 1

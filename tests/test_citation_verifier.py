"""Tests for inline source citation bounds and quote grounding verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    render_citations_markdown,
    render_citations_text,
    tape,
    verify_citations,
)
from rhinotape.cli import main


def test_grounded_citations_and_matching_verbatim_quotes_pass(tmp_path: Path) -> None:
    cas = tmp_path / "grounded.tape.json"
    CassetteBuilder().add_openai_chat(
        "[1] Latency targets specify p95 under 250ms globally.\n"
        "[2] Retries use exponential backoff with jitter.\n"
        "Summarize these docs and cite sources.",
        reply=(
            'The SLA states "p95 under 250ms globally" [1] and applies backoff controls [1, 2].'
        ),
    ).save(cas)

    rep = verify_citations(cas, require_citations=True)
    assert rep.passed is True
    assert rep.sources_detected == 2
    assert rep.citations_found == 3
    assert rep.issues == ()
    assert "Citation & Source Attribution Audit: PASS" in render_citations_text(rep)


def test_detects_out_of_bounds_and_zero_index_citations(tmp_path: Path) -> None:
    cas = tmp_path / "bounds.tape.json"
    CassetteBuilder().add_openai_chat(
        "[1] Primary handbook.\n[2] Operations FAQ.\nExplain.",
        reply="First rule [0] and phantom source [4].",
    ).save(cas)

    rep = verify_citations(cas)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"CIT001", "CIT002"}
    md = render_citations_markdown(rep)
    assert "## Citation & Source Attribution Audit: `FAIL`" in md


def test_detects_ungrounded_quote_missing_citations_and_ignores_markdown_links(
    tmp_path: Path,
) -> None:
    cas = tmp_path / "quote_and_missing.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "[1] Backup runs nightly at 02:00 UTC.\nQuote and cite sources.",
        reply='As documented, "backups happen every fifteen minutes cleanly" [1].',
    )
    b.add_openai_chat(
        "[1] Authentication requires rotating API keys.\nPlease cite sources in your response.",
        reply=(
            "Check the [docs guide](https://docs.example.com/auth) "
            "for rotation procedures across production systems."
        ),
    )
    b.save(cas)

    rep = verify_citations(cas)
    assert rep.passed is False
    by_turn = {(i.turn_index, i.rule_id) for i in rep.issues}
    assert by_turn == {(0, "CIT004"), (1, "CIT003")}


def test_session_assert_valid_citations_with_tool_sources(tmp_path: Path) -> None:
    pass_cas = tmp_path / "tool_ok.tape.json"
    CassetteBuilder().add_openai_chat(
        [
            {"role": "user", "content": "Find SLA and cite sources."},
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps([{"id": 1, "text": "Uptime SLA is 99.95%."}]),
            },
        ],
        reply="Our guaranteed availability stands at 99.95% [1].",
    ).save(pass_cas)

    with tape(pass_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Find SLA"}]},
            )
        s_ok.assert_valid_citations(require_citations=True)

    fail_cas = tmp_path / "tool_bad.tape.json"
    CassetteBuilder().add_openai_chat(
        "No sources supplied",
        reply="Claiming external proof [2].",
    ).save(fail_cas)

    with tape(fail_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "No"}]},
            )
        with pytest.raises(TapeAssertionError, match="CIT002"):
            s_bad.assert_valid_citations()


def test_citations_cli_and_all_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "cli_cite.tape.json"
    CassetteBuilder().add_openai_chat("[1] Alpha policy.\nAnswer.", reply="See [3].").save(cas)

    assert main(["citations", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "CIT002"

    assert main(["citations", str(cas), "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "CitationAuditReport",
        "CitationIssue",
        "render_citations_markdown",
        "render_citations_text",
        "verify_citations",
    ):
        assert sym in rhinotape.__all__

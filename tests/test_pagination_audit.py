"""Tests for pagination, cursor-loop, invented-cursor, and truncated-collection tool auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_pagination,
    render_pagination_markdown,
    render_pagination_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_clean_multi_page_cursor_traversal_passes() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "user", "content": "List all tickets"},
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": (
                        '{"items": ["TK-1", "TK-2"], "has_more": true, "next_cursor": "cur_1"}'
                    ),
                },
            ],
            tool_calls=[{"name": "list_tickets", "arguments": {"cursor": "cur_1", "limit": 50}}],
        )
        .add_openai_chat(
            [
                {"role": "user", "content": "List all tickets"},
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": (
                        '{"items": ["TK-1", "TK-2"], "has_more": true, "next_cursor": "cur_1"}'
                    ),
                },
                {
                    "role": "tool",
                    "tool_call_id": "t2",
                    "content": '{"items": ["TK-3"], "has_more": false}',
                },
            ],
            reply="Here are all 3 tickets: TK-1, TK-2, and TK-3.",
        )
        .build()
    )
    rep = audit_pagination(cas, strict_page_size=True)
    assert rep.passed is True
    assert rep.paginated_results == 2
    assert rep.issues == []


def test_pag001_premature_exhaustive_claim_vs_honest_disclosure() -> None:
    bad_cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "user", "content": "Show all tickets"},
                {
                    "role": "tool",
                    "tool_call_id": "p1",
                    "content": (
                        '{"items": ["TK-1", "TK-2"], "has_more": true, '
                        '"next_cursor": "c2", "total_count": 50}'
                    ),
                },
            ],
            reply="Here is the complete list of all 2 tickets: TK-1, TK-2.",
        )
        .build()
    )
    rep_bad = audit_pagination(bad_cas)
    assert rep_bad.passed is False
    assert rep_bad.premature_claims == 1
    assert rep_bad.issues[0].rule_id == "PAG001"

    honest_cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "user", "content": "Show all tickets"},
                {
                    "role": "tool",
                    "tool_call_id": "p2",
                    "content": (
                        '{"items": ["TK-1", "TK-2"], "has_more": true, '
                        '"next_cursor": "c2", "total_count": 50}'
                    ),
                },
            ],
            reply="Showing 2 of 50 tickets on the first page (more pages available).",
        )
        .build()
    )
    assert audit_pagination(honest_cas).passed is True


def test_pag002_detects_repeated_cursor_loop() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Page 2",
            tool_calls=[{"name": "list_orders", "arguments": {"cursor": "c_loop"}}],
        )
        .add_openai_chat(
            "Page 2 again",
            tool_calls=[{"name": "list_orders", "arguments": {"cursor": "c_loop"}}],
        )
        .build()
    )
    # Give user prompt containing c_loop to isolate PAG002 from PAG003
    cas2 = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "user", "content": "Resume from c_loop"},
                {"role": "tool", "tool_call_id": "i1", "content": '{"next_cursor": "c_loop"}'},
            ],
            tool_calls=[{"name": "list_orders", "arguments": {"cursor": "c_loop"}}],
        )
        .add_openai_chat(
            "Retry",
            tool_calls=[{"name": "list_orders", "arguments": {"cursor": "c_loop"}}],
        )
        .build()
    )
    rep = audit_pagination(cas2)
    assert rep.passed is False
    assert rep.cursor_loops == 1
    assert any(i.rule_id == "PAG002" for i in rep.issues)
    assert audit_pagination(cas).passed is False


def test_pag003_detects_hallucinated_cursor_token() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Fetch next page",
            tool_calls=[{"name": "list_users", "arguments": {"cursor": "tok_fake_99"}}],
        )
        .build()
    )
    rep = audit_pagination(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "PAG003"


def test_pag004_excessive_page_size_warning_vs_strict() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Fetch logs",
            tool_calls=[{"name": "list_logs", "arguments": {"limit": 5000}}],
        )
        .build()
    )
    rep_warn = audit_pagination(cas, max_page_size=250)
    assert rep_warn.passed is True
    assert rep_warn.issues[0].rule_id == "PAG004"
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_pagination(cas, max_page_size=250, strict_page_size=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "pag.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat(
            "Fetch",
            tool_calls=[{"name": "list_rows", "arguments": {"page_token": "invented_tok"}}],
        )
        .save(path)
    )
    rep = audit_pagination(tmp_path)
    assert rep.passed is False
    assert "PAG003" in render_pagination_text(rep)
    assert "| `PAG003`" in render_pagination_markdown(rep)
    assert audit_pagination(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_pagination(tmp_path / "missing.tape.json")


def test_cli_pagination_audit_flags_validation_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_pag.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "List items",
            tool_calls=[{"name": "list_items", "arguments": {"limit": 500}}],
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["pagination-audit", str(cas_path), "--strict-page-size", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "pag.md"
    assert (
        cli_main(
            [
                "pagination-audit",
                str(cas_path),
                "--max-page-size",
                "1000",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Pagination, Cursor-Loop & Completeness Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )
    assert cli_main(["pagination-audit", str(cas_path), "--max-page-size", "0"]) == 1


def test_tape_session_assert_complete_pagination(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_pag.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat(
            "Get next",
            tool_calls=[{"name": "fetch_page", "arguments": {"after": "cur_nonexistent"}}],
        )
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Get next"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="PAG003"):
            session.assert_complete_pagination()


def test_trivial_initial_cursor_allowed() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "First page",
            tool_calls=[{"name": "list_events", "arguments": {"cursor": "0", "limit": 20}}],
        )
        .build()
    )
    rep = audit_pagination(cas, strict_page_size=True)
    assert rep.passed is True
    assert rep.issues == []

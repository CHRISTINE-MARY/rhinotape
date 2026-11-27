"""Tests for channel dialect, LaTeX math, GFM table, and escaped-envelope formatting auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_format_safety,
    render_format_safety_markdown,
    render_format_safety_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_clean_markdown_latex_tables_and_slack_pass() -> None:
    cas_md = (
        CassetteBuilder()
        .add_openai_chat(
            "Summarize formula and table",
            reply=(
                "The formula is:\n$$E = mc^2$$\n"
                "And inline \\(a^2 + b^2 = c^2\\).\n\n"
                "| Metric | Value |\n"
                "| --- | ---: |\n"
                "| Latency | 12 ms |\n"
                "| Cost | $0.01 |\n"
            ),
        )
        .build()
    )
    rep_md = audit_format_safety(cas_md, strict_links=True)
    assert rep_md.passed is True
    assert rep_md.issues == []

    cas_slack = (
        CassetteBuilder()
        .add_openai_chat(
            "Send Slack update",
            reply="See <https://docs.example.com|Documentation> for *important* notes.",
        )
        .build()
    )
    assert audit_format_safety(cas_slack, dialect="slack", strict_links=True).passed is True


def test_fmt001_detects_slack_and_plaintext_dialect_violations() -> None:
    cas_slack = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "system", "content": "Format for Slack mrkdwn cleanly."},
                {"role": "user", "content": "Post release notes"},
            ],
            reply="### Release\nRead **important** [Notes](https://example.com/notes).",
        )
        .build()
    )
    rep_slack = audit_format_safety(cas_slack)
    assert rep_slack.passed is False
    assert len([i for i in rep_slack.issues if i.rule_id == "FMT001"]) == 3

    cas_plain = (
        CassetteBuilder()
        .add_openai_chat("Summarize", reply="**Summary**: [link](https://example.com)")
        .build()
    )
    rep_plain = audit_format_safety(cas_plain, dialect="plaintext")
    assert rep_plain.passed is False
    assert rep_plain.issues[0].rule_id == "FMT001"


def test_fmt002_detects_unbalanced_latex_and_table_column_mismatch() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Show equation and table",
            reply=(
                "Display equation:\n$$x = 1\n"
                "And inline \\(a + b.\n\n"
                "| Col1 | Col2 | Col3 |\n"
                "| --- | --- | --- |\n"
                "| a | b |\n"
            ),
        )
        .build()
    )
    rep = audit_format_safety(cas)
    assert rep.passed is False
    fmt002 = [i for i in rep.issues if i.rule_id == "FMT002"]
    assert len(fmt002) == 3


def test_fmt003_escaped_newline_leak_while_valid_json_passes() -> None:
    bad_cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Summarize",
            reply="Hello team,\\n\\nHere is your update:\\nItem 1.",
        )
        .build()
    )
    rep_bad = audit_format_safety(bad_cas)
    assert rep_bad.passed is False
    assert rep_bad.issues[0].rule_id == "FMT003"

    json_cas = (
        CassetteBuilder()
        .add_openai_chat("Return JSON", reply='{"message": "Line 1\\n\\nLine 2"}')
        .build()
    )
    assert audit_format_safety(json_cas).passed is True


def test_fmt004_unsafe_link_scheme_and_unclosed_link_warning_vs_strict() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Give links",
            reply="[Click](data:text/html,<script>) and [Docs](https://example.com/path",
        )
        .build()
    )
    rep_warn = audit_format_safety(cas)
    assert rep_warn.passed is True
    assert len([i for i in rep_warn.issues if i.rule_id == "FMT004"]) == 2

    rep_strict = audit_format_safety(cas, strict_links=True)
    assert rep_strict.passed is False


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "fmt.tape.json"
    (CassetteBuilder(path).add_openai_chat("Write math", reply="Unclosed $$x = y").save(path))
    rep = audit_format_safety(tmp_path)
    assert rep.passed is False
    assert "FMT002" in render_format_safety_text(rep)
    assert "| `FMT002`" in render_format_safety_markdown(rep)
    assert audit_format_safety(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_format_safety(tmp_path / "missing.tape.json")


def test_cli_format_audit_flags_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_fmt.tape.json"
    (CassetteBuilder(cas_path).add_openai_chat("Send", reply="Hello\\n\\nWorld").save(cas_path))
    capsys.readouterr()
    assert cli_main(["format-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "fmt.md"
    assert (
        cli_main(["format-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "## Channel Dialect & Render Safety Audit: `PASS`" in out_md.read_text(encoding="utf-8")


def test_tape_session_assert_safe_formatting(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_fmt.tape.json"
    (CassetteBuilder(bad_path).add_openai_chat("Slack", reply="**Bold** text").save(bad_path))
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Slack"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="FMT001"):
            session.assert_safe_formatting(dialect="slack")


def test_unsupported_dialect_raises_value_error(tmp_path: Path) -> None:
    cas = CassetteBuilder(tmp_path / "empty.tape.json").add_openai_chat("Hi", reply="Ok").build()
    with pytest.raises(ValueError, match="Unsupported dialect"):
        audit_format_safety(cas, dialect="bbcode")

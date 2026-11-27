"""Tests for Wave 25 structural semantic cassette diff & Git textconv."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    CassetteSemanticDiff,
    diff_cassettes,
    render_cassette_textconv,
    render_semantic_diff_markdown,
    render_semantic_diff_text,
)
from rhinotape.cli import main as cli_main


def test_textconv_deterministic_across_timestamps_and_gzip(tmp_path: Path) -> None:
    p_plain = tmp_path / "one.tape.json"
    p_gz = tmp_path / "one.tape.json.gz"
    b = (
        CassetteBuilder(p_plain)
        .add_openai_chat(
            "Explain backoff",
            reply="Use exponential backoff with jitter.",
            thinking="consider retries",
            tool_calls=[{"name": "lookup_docs", "arguments": {"topic": "retry"}}],
            model="gpt-4o",
            input_tokens=15,
            output_tokens=12,
        )
        .build()
    )
    b.save()
    b.clone(p_gz).save()

    t1 = render_cassette_textconv(p_plain)
    t2 = render_cassette_textconv(p_gz)
    assert t1 == t2
    assert "Turn 0" in t1
    assert "Explain backoff" in t1
    assert "Use exponential backoff with jitter." in t1
    assert "lookup_docs" in t1


def test_semantic_diff_identical_modified_and_added_turns(tmp_path: Path) -> None:
    left = (
        CassetteBuilder(tmp_path / "left.tape.json")
        .add_openai_chat(
            "Summarize Q1",
            reply="Q1 sales grew 10%.",
            model="gpt-4o",
            input_tokens=20,
            output_tokens=10,
        )
        .build()
    )
    same = (
        CassetteBuilder(tmp_path / "same.tape.json")
        .add_openai_chat(
            "Summarize Q1",
            reply="Q1 sales grew 10%.",
            model="gpt-4o",
            input_tokens=20,
            output_tokens=10,
        )
        .build()
    )
    assert diff_cassettes(left, same).identical is True

    right = (
        CassetteBuilder(tmp_path / "right.tape.json")
        .add_openai_chat(
            "Summarize Q1",
            reply="Q1 sales grew 12%.",
            model="gpt-4o-mini",
            tool_calls=[{"name": "fetch_ledger", "arguments": {"q": 1}}],
            input_tokens=20,
            output_tokens=15,
        )
        .add_openai_chat("Follow up", reply="Confirmed.", model="gpt-4o-mini")
        .build()
    )
    d = diff_cassettes(left, right)
    assert isinstance(d, CassetteSemanticDiff)
    assert d.identical is False
    assert d.modified_turns == 1
    assert d.added_turns == 1
    assert d.removed_turns == 0
    assert d.turns[0].model_change == ("gpt-4o", "gpt-4o-mini")
    assert any("Q1 sales grew 12%" in ln for ln in d.turns[0].response_text_diff_lines)
    assert "CHANGED" in render_semantic_diff_text(d)
    assert "```diff" in render_semantic_diff_markdown(d)


def test_semantic_diff_and_textconv_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p_left = tmp_path / "l.tape.json"
    p_right = tmp_path / "r.tape.json"
    CassetteBuilder(p_left).add_openai_chat("hi", reply="alpha").build().save()
    CassetteBuilder(p_right).add_openai_chat("hi", reply="beta").build().save()

    assert cli_main(["textconv", str(p_left)]) == 0
    assert "alpha" in capsys.readouterr().out

    rc = cli_main(["semantic-diff", str(p_left), str(p_right), "--exit-code", "--json"])
    assert rc == 1
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["identical"] is False
    assert parsed["modified_turns"] == 1

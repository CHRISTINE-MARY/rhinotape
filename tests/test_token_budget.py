"""Tests for staged priority-preserving input token budget trimmer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    TokenBudgetTrimReport,
    enforce_input_token_budget,
    render_token_budget_markdown,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_staged_trim_condenses_tools_drops_docs_and_history_preserving_system(
    tmp_path: Path,
) -> None:
    src = tmp_path / "huge_req.tape.json"
    out = tmp_path / "trimmed_req.tape.json"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_warehouse",
                "description": (
                    "Execute complex analytical SQL queries against the production enterprise "
                    "snowflake data warehouse with automatic schema resolution and pagination."
                ),
                "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "Critical system invariant."},
        {"role": "user", "content": "Old question 1 " + ("filler " * 20)},
        {"role": "assistant", "content": "Old answer 1 " + ("filler " * 20)},
        {"role": "user", "content": "Keep final query cleanly."},
    ]
    b = CassetteBuilder(src)
    b.add_openai_chat(
        msgs,
        reply="Result ready.",
        extra_request_body={
            "tools": tools,
            "documents": ["Doc one relevant info " * 8, "Doc two trailing filler " * 8],
        },
    )
    b.build().save()

    trimmed_cas, rep = enforce_input_token_budget(src, max_input_tokens=130, output_path=out)
    assert isinstance(rep, TokenBudgetTrimReport)
    assert rep.interactions_trimmed == 1
    assert rep.tool_descriptions_condensed == 1
    assert rep.documents_dropped >= 1
    assert rep.messages_dropped >= 1
    assert rep.est_tokens_after <= 130
    assert rep.all_within_budget is True

    out_body = trimmed_cas.interactions[0].request.body
    assert out_body["messages"][0]["content"] == "Critical system invariant."
    assert out_body["messages"][-1]["content"] == "Keep final query cleanly."
    assert Cassette.load(out).validate() == []
    assert "Input Token Budget Trim" in render_token_budget_markdown(rep)


def test_trim_budget_cli_and_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "cli_trim.tape.json"
    out = tmp_path / "cli_trim_out.tape.json"
    CassetteBuilder(src).add_openai_chat(
        "Short prompt " + ("word " * 120),
        reply="Ok",
    ).build().save()

    with pytest.raises(ValueError, match="max_input_tokens"):
        enforce_input_token_budget(src, max_input_tokens=0)

    rc = main(
        [
            "trim-budget",
            str(src),
            "-o",
            str(out),
            "--max-input-tokens",
            "80",
            "--strict",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_within_budget"] is True
    assert payload["est_tokens_after"] <= 80
    assert "enforce_input_token_budget" in rhinotape.__all__

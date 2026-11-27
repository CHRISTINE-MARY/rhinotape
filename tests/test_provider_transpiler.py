"""Tests for cross-provider cassette dialect transpiler."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    TranspileSummary,
    transpile_cassette,
    transpile_interaction,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_transpile_openai_to_anthropic_and_gemini_preserves_semantics(tmp_path: Path) -> None:
    src_path = tmp_path / "openai_src.tape.json"
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_quote",
                "description": "Fetch stock quote",
                "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}},
            },
        }
    ]
    b = CassetteBuilder(src_path)
    b.add_openai_chat(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Price of ACME?"},
        ],
        reply="",
        model="gpt-4o",
        tool_calls=[{"name": "get_quote", "arguments": {"ticker": "ACME"}}],
        input_tokens=40,
        output_tokens=15,
        extra_request_body={"tools": tools},
    )
    b.add_openai_chat(
        "Tool result: $42.50",
        reply="ACME trades at $42.50.",
        model="gpt-4o",
        input_tokens=60,
        output_tokens=12,
    )
    src_cas = b.build()
    src_cas.save()

    ant_cas = transpile_cassette(
        src_path,
        target_provider="anthropic",
        output_path=tmp_path / "ant.tape.json",
    )
    assert ant_cas.interactions[0].llm.provider == "anthropic"
    assert ant_cas.interactions[0].llm.tool_calls[0].name == "get_quote"
    assert ant_cas.interactions[0].request.body["system"] == "Be concise."
    assert ant_cas.interactions[1].llm.text == "ACME trades at $42.50."
    assert ant_cas.interactions[0].llm.usage.input_tokens == 40

    gem_cas = transpile_cassette(
        ant_cas,
        target_provider="gemini",
        target_model="gemini-2.5-pro",
        output_path=tmp_path / "gem.tape.json",
    )
    assert gem_cas.interactions[0].llm.provider == "gemini"
    assert gem_cas.interactions[0].llm.model == "gemini-2.5-pro"
    assert gem_cas.interactions[0].llm.tool_calls[0].name == "get_quote"
    assert gem_cas.interactions[0].llm.tool_calls[0].arguments == {"ticker": "ACME"}
    assert Cassette.load(tmp_path / "gem.tape.json").validate() == []


def test_roundtrip_gemini_back_to_openai_and_error_handling(tmp_path: Path) -> None:
    b = CassetteBuilder(tmp_path / "gem_src.tape.json")
    b.add_gemini_generate("Explain TLS", reply="TLS encrypts transport.", model="gemini-2.5-flash")
    b.add_gemini_generate("Fail call", reply="Bad request", status_code=400)
    cas = b.build()

    oai_0 = transpile_interaction(cas.interactions[0], target_provider="openai")
    oai_1 = transpile_interaction(cas.interactions[1], target_provider="openai")
    assert oai_0.llm.provider == "openai"
    assert oai_0.llm.text == "TLS encrypts transport."
    assert oai_1.response.status_code == 400
    assert "error" in oai_1.response.body

    with pytest.raises(ValueError, match="Unsupported target_provider"):
        transpile_interaction(cas.interactions[0], target_provider="unknown-llm")


def test_transpile_cli_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "cli_src.tape.json"
    out = tmp_path / "cli_out.tape.json"
    CassetteBuilder(src).add_anthropic_message(
        "Hello", reply="World", system="Act helpful."
    ).build().save()

    rc = main(["transpile", str(src), "-o", str(out), "--to", "openai", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    summary = TranspileSummary(**payload)
    assert summary.target_provider == "openai"
    assert summary.interactions_transpiled == 1
    loaded = Cassette.load(out)
    assert loaded.interactions[0].llm.text == "World"
    assert "transpile_cassette" in rhinotape.__all__

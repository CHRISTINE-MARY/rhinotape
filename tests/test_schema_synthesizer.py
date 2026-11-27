"""Tests for Wave 37 deterministic JSON Schema value & cassette synthesizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeMode,
    synthesize_cassette_from_schema,
    synthesize_json_value,
    tape,
    validate_json_schema,
    validate_tool_contracts,
)
from rhinotape.cli import main as cli_main


def test_synthesize_json_value_satisfies_complex_schema_and_formats() -> None:
    schema = {
        "$defs": {
            "Item": {
                "type": "object",
                "required": ["id", "email", "price"],
                "properties": {
                    "id": {"type": "string", "format": "uuid"},
                    "email": {"type": "string", "format": "email"},
                    "price": {"type": "number", "minimum": 1.0, "maximum": 50.0},
                    "kind": {"enum": ["book", "gear"]},
                },
            }
        },
        "type": "object",
        "required": ["order_id", "created_at", "items"],
        "properties": {
            "order_id": {"type": "integer", "minimum": 100, "maximum": 999},
            "created_at": {"type": "string", "format": "date-time"},
            "items": {"type": "array", "minItems": 2, "items": {"$ref": "#/$defs/Item"}},
        },
    }
    v1 = synthesize_json_value(schema, seed=7)
    v2 = synthesize_json_value(schema, seed=7)
    assert v1 == v2  # completely deterministic
    assert validate_json_schema(v1, schema, check_formats=True) == []
    assert len(v1["items"]) == 2

    assert CassetteBuilder  # keep import clean


def test_synthesize_cassette_response_tools_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    schema_path = tmp_path / "order_schema.json"
    schema_obj = {
        "title": "create_invoice",
        "type": "object",
        "required": ["customer_email", "amount"],
        "properties": {
            "customer_email": {"type": "string", "format": "email"},
            "amount": {"type": "integer", "minimum": 10, "maximum": 500},
        },
    }
    schema_path.write_text(json.dumps(schema_obj), encoding="utf-8")

    # Structured response mode + replay validation
    resp_cas_path = tmp_path / "synth_resp.tape.json"
    cas_resp = synthesize_cassette_from_schema(
        resp_cas_path,
        schema_path,
        provider="openai",
        mode="response",
        seed=42,
    )
    assert cas_resp.interactions[0].llm.text
    with tape(resp_cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as sess:
        import httpx

        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "x"}]},
            )
        sess.assert_json_schema(schema_obj)

    # Tool-call mode validated cleanly by Wave 27 contract validator
    tool_cas_path = tmp_path / "synth_tool.tape.json"
    rc = cli_main(
        [
            "synth",
            str(schema_path),
            "-o",
            str(tool_cas_path),
            "--provider",
            "anthropic",
            "--mode",
            "tools",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["calls"] == 2
    loaded = Cassette.load(tool_cas_path)
    assert validate_tool_contracts(loaded).passed is True

"""Tests for Wave 27 tool schema & OpenAPI 3.x contract validator."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    ToolContractReport,
    render_contracts_markdown,
    render_contracts_text,
    tape,
    validate_tool_contracts,
)
from rhinotape.cli import main as cli_main


def test_tool_contracts_valid_and_malformed_or_argument_violation(tmp_path: Path) -> None:
    tools_decl = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup city weather.",
                "parameters": {
                    "type": "object",
                    "required": ["city"],
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    good_cas = (
        CassetteBuilder(tmp_path / "good_contracts.tape.json")
        .add_openai_chat(
            "Weather in Oslo?",
            reply="",
            tool_calls=[{"name": "get_weather", "arguments": {"city": "Oslo"}}],
            extra_request_body={"tools": tools_decl},
        )
        .build()
    )
    good_rep = validate_tool_contracts(good_cas, require_descriptions=True, strict_schema=True)
    assert isinstance(good_rep, ToolContractReport)
    assert good_rep.passed is True
    assert good_rep.tools_declared == 1
    assert good_rep.tool_calls_checked == 1
    assert "PASS" in render_contracts_text(good_rep)
    assert "Tool Contract Report" in render_contracts_markdown(good_rep)

    # Wrong argument type + required unknown field in schema
    bad_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "required": ["city", "ghost_param"],
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]
    bad_cas = (
        CassetteBuilder(tmp_path / "bad_contracts.tape.json")
        .add_openai_chat(
            "Weather?",
            reply="",
            tool_calls=[{"name": "get_weather", "arguments": {"city": 123}}],
            extra_request_body={"tools": bad_tools},
        )
        .build()
    )
    bad_rep = validate_tool_contracts(bad_cas)
    assert bad_rep.passed is False
    kinds = {i.kind for i in bad_rep.issues}
    assert "malformed_tool_schema" in kinds
    assert "argument_schema_violation" in kinds


def test_tool_contracts_openapi_drift_session_assertion_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    openapi_doc = {
        "openapi": "3.0.3",
        "info": {"title": "Orders API", "version": "1.0"},
        "paths": {
            "/orders": {
                "post": {
                    "operationId": "create_order",
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["sku", "qty"],
                                    "properties": {
                                        "sku": {"type": "string"},
                                        "qty": {"type": "integer"},
                                    },
                                }
                            }
                        }
                    },
                }
            }
        },
    }
    spec_path = tmp_path / "openapi.json"
    spec_path.write_text(json.dumps(openapi_doc), encoding="utf-8")

    # Prompt defines qty as string instead of integer -> openapi_drift!
    cas_path = tmp_path / "drift.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Buy 2 gizmos",
            reply="",
            tool_calls=[{"name": "create_order", "arguments": {"sku": "GZ1", "qty": "two"}}],
            extra_request_body={
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "create_order",
                            "description": "Create order.",
                            "parameters": {
                                "type": "object",
                                "required": ["sku", "qty"],
                                "properties": {
                                    "sku": {"type": "string"},
                                    "qty": {"type": "string"},
                                },
                            },
                        },
                    }
                ]
            },
        )
        .build()
        .save()
    )

    rep = validate_tool_contracts(cas_path, openapi_spec=spec_path)
    assert rep.passed is False
    assert any(i.kind == "openapi_drift" for i in rep.issues)

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "buy"}]},
            )
        with pytest.raises(TapeAssertionError):
            session.assert_valid_tool_contracts(openapi_spec=spec_path)

    rc = cli_main(["contracts", str(cas_path), "--openapi", str(spec_path), "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert any(i["kind"] == "openapi_drift" for i in out["issues"])

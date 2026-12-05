"""Tests for Wave 27 tool schema & OpenAPI 3.x contract validator."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    ToolCall,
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


def test_tool_contracts_parameterless_tools_and_duplicate_declarations(tmp_path: Path) -> None:
    tools_decl = [
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Return current UTC time.",
            },
        },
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
        },
    ]
    valid_cas = (
        CassetteBuilder(tmp_path / "zero_arg_valid.tape.json")
        .add_openai_chat(
            "Time and weather in Oslo?",
            reply="",
            tool_calls=[
                {"name": "get_time", "arguments": {}},
                {"name": "get_weather", "arguments": {"city": "Oslo"}},
            ],
            extra_request_body={"tools": tools_decl},
        )
        .build()
    )
    valid_rep = validate_tool_contracts(valid_cas, require_descriptions=True, strict_schema=True)
    assert valid_rep.passed is True
    assert valid_rep.tools_declared == 2
    assert valid_rep.tool_calls_checked == 2
    assert valid_rep.issues == ()

    # Calling parameterless tool with unexpected arguments fails under strict_schema
    extra_arg_cas = (
        CassetteBuilder(tmp_path / "zero_arg_extra.tape.json")
        .add_openai_chat(
            "Time?",
            reply="",
            tool_calls=[{"name": "get_time", "arguments": {"tz": "UTC"}}],
            extra_request_body={"tools": tools_decl},
        )
        .build()
    )
    extra_rep = validate_tool_contracts(extra_arg_cas, strict_schema=True)
    assert extra_rep.passed is False
    assert [i.kind for i in extra_rep.issues] == ["argument_schema_violation"]

    # Duplicate parameterless tool declarations emit duplicate_declaration
    dup_tools = [
        {"type": "function", "function": {"name": "get_time", "description": "Time A."}},
        {"type": "function", "function": {"name": "get_time", "description": "Time B."}},
    ]
    dup_cas = (
        CassetteBuilder(tmp_path / "zero_arg_dup.tape.json")
        .add_openai_chat(
            "Time?",
            reply="",
            tool_calls=[
                {"name": "get_time", "arguments": {}},
                {"name": "unknown_tool", "arguments": {}},
            ],
            extra_request_body={"tools": dup_tools},
        )
        .build()
    )
    dup_rep = validate_tool_contracts(dup_cas)
    assert dup_rep.passed is False
    assert [(i.kind, i.tool_name) for i in dup_rep.issues] == [
        ("duplicate_declaration", "get_time"),
        ("undeclared_tool_call", "unknown_tool"),
    ]


def test_tool_contracts_malformed_schema_keywords_do_not_crash(tmp_path: Path) -> None:
    malformed_tools = [
        {
            "type": "function",
            "function": {
                "name": "bad_type",
                "parameters": {
                    "type": "object",
                    "properties": {"count": {"type": "int"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bad_pattern",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "pattern": "[unclosed"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bad_ref",
                "parameters": {
                    "type": "object",
                    "properties": {"item": {"$ref": "#/$defs/MissingDef"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bad_enum",
                "parameters": {
                    "type": "object",
                    "properties": {"mode": {"enum": "not-a-list"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bad_type_union",
                "parameters": {
                    "type": "object",
                    "properties": {"flag": {"type": 123}},
                },
            },
        },
    ]
    cas = (
        CassetteBuilder(tmp_path / "malformed_keywords.tape.json")
        .add_openai_chat(
            "Invoke malformed tools",
            reply="",
            tool_calls=[
                {"name": "bad_type", "arguments": {"count": 1}},
                {"name": "bad_pattern", "arguments": {"code": "A1"}},
                {"name": "bad_ref", "arguments": {"item": {}}},
                {"name": "bad_enum", "arguments": {"mode": "fast"}},
                {"name": "bad_type_union", "arguments": {"flag": True}},
            ],
            extra_request_body={"tools": malformed_tools},
        )
        .build()
    )
    rep = validate_tool_contracts(cas)
    assert rep.passed is False
    assert [(i.kind, i.tool_name) for i in rep.issues] == [
        ("malformed_tool_schema", "bad_type"),
        ("malformed_tool_schema", "bad_pattern"),
        ("malformed_tool_schema", "bad_ref"),
        ("malformed_tool_schema", "bad_enum"),
        ("malformed_tool_schema", "bad_type_union"),
    ]


def test_tool_contracts_json_string_tool_call_arguments(tmp_path: Path) -> None:
    req = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={"content-type": "application/json"},
        body={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Order 2 gizmos"}],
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
                                "qty": {"type": "integer"},
                            },
                        },
                    },
                }
            ],
        },
        fingerprint="fp-json-str-args",
    )
    resp = RecordedResponse(status_code=200, headers={}, body={})

    valid_inter = Interaction(
        request=req,
        response=resp,
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o",
            tool_calls=(
                ToolCall(name="create_order", arguments='{"sku": "GZ1", "qty": 2}', call_id="c1"),
            ),
        ),
    )
    assert isinstance(valid_inter.llm.tool_calls[0].arguments, str)
    valid_cas = Cassette(path=tmp_path / "str_args_valid.tape.json", interactions=[valid_inter])
    valid_rep = validate_tool_contracts(valid_cas, strict_schema=True)
    assert valid_rep.passed is True
    assert valid_rep.issues == ()

    bad_inter = Interaction(
        request=req,
        response=resp,
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o",
            tool_calls=(
                ToolCall(name="create_order", arguments='{"qty": ', call_id="c2"),
                ToolCall(name="create_order", arguments="[1, 2]", call_id="c3"),
                ToolCall(name="create_order", arguments='{"sku": "GZ1", "qty": NaN}', call_id="c4"),
                ToolCall(
                    name="create_order", arguments='{"sku": "GZ1", "qty": "two"}', call_id="c5"
                ),
            ),
        ),
    )
    bad_cas = Cassette(path=tmp_path / "str_args_bad.tape.json", interactions=[bad_inter])
    bad_rep = validate_tool_contracts(bad_cas, strict_schema=True)
    assert bad_rep.passed is False
    assert len(bad_rep.issues) == 4
    assert all(i.kind == "argument_schema_violation" for i in bad_rep.issues)

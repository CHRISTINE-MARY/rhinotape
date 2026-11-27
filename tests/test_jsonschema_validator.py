"""Tests for Wave 12 zero-dep JSON Schema validator, session assertions, and eval runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    SchemaValidationIssue,
    TapeAssertionError,
    TapeError,
    TapeNotFoundError,
    extract_declared_response_schema,
    load_json_schema,
    run_eval_suite,
    tape,
    validate_json_schema,
)


def test_validate_json_schema_types_numbers_arrays_objects_and_refs() -> None:
    schema: dict[str, Any] = {
        "$defs": {
            "Item": {
                "type": "OBJECT",
                "required": ["name", "price"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "STRING", "minLength": 2, "pattern": r"^[A-Za-z ]+$"},
                    "price": {"type": "NUMBER", "minimum": 0, "multipleOf": 0.1},
                    "qty": {"type": "INTEGER", "exclusiveMinimum": 0},
                    "note": {"type": "string", "nullable": True},
                },
            },
            "Node": {
                "type": "object",
                "properties": {"val": {"type": "integer"}, "next": {"$ref": "#/$defs/Node"}},
            },
        },
        "type": "object",
        "required": ["items", "tags"],
        "properties": {
            "items": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Item"}},
            "tags": {"type": "array", "uniqueItems": True, "prefixItems": [{"const": "v1"}]},
            "head": {"$ref": "#/$defs/Node"},
            "email": {"type": "string", "format": "email"},
        },
    }

    valid_payload = {
        "items": [{"name": "Widget", "price": 0.3, "qty": 2, "note": None}],
        "tags": ["v1", "prod"],
        "head": {"val": 1, "next": {"val": 2}},
        "email": "ops@example.com",
    }
    assert validate_json_schema(valid_payload, schema, check_formats=True) == []

    # Reject bool masquerading as int/number in Python, additionalProperties, enum/unique/multipleOf
    invalid_payload = {
        "items": [
            {"name": "X", "price": 0.35, "qty": True, "extra": 1},
            {"name": "Valid Name", "price": 0.2, "qty": 0},
        ],
        "tags": ["v1", "v1"],
        "email": "not-an-email",
    }
    issues = validate_json_schema(invalid_payload, schema, check_formats=True)
    assert all(isinstance(i, SchemaValidationIssue) for i in issues)
    keywords = {i.keyword for i in issues}
    assert {
        "minLength",
        "multipleOf",
        "type",
        "exclusiveMinimum",
        "additionalProperties",
        "uniqueItems",
        "format",
    } <= keywords
    assert issues[0].to_dict()["keyword"] in keywords

    # Combinators: oneOf, anyOf, allOf, not, patternProperties
    comb_schema: dict[str, Any] = {
        "allOf": [{"type": "object"}],
        "oneOf": [
            {"required": ["a"]},
            {"required": ["b"]},
        ],
        "not": {"required": ["forbidden"]},
        "patternProperties": {r"^x_": {"type": "integer"}},
    }
    assert validate_json_schema({"a": 1, "x_id": 5}, comb_schema) == []
    bad_comb = validate_json_schema({"a": 1, "b": 2, "forbidden": True, "x_id": "bad"}, comb_schema)
    assert {i.keyword for i in bad_comb} >= {"oneOf", "not", "type"}


def test_session_assert_json_schema_auto_declared_tool_args_and_eval(tmp_path: Path) -> None:
    req_schema = {
        "type": "object",
        "required": ["answer", "confidence"],
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    assert (
        extract_declared_response_schema(
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "out", "schema": req_schema},
                }
            }
        )
        == req_schema
    )
    assert (
        extract_declared_response_schema(
            {"text": {"format": {"type": "json_schema", "schema": req_schema}}}
        )
        == req_schema
    )
    assert (
        extract_declared_response_schema({"generationConfig": {"responseSchema": req_schema}})
        == req_schema
    )

    cas_path = tmp_path / "contract.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Return JSON",
        reply='```json\n{"answer": "Tokyo", "confidence": 0.95}\n```',
        tool_calls=[{"name": "lookup_city", "arguments": {"city": "Tokyo", "limit": 5}}],
        extra_request_body={
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "CityResult", "schema": req_schema},
            }
        },
    ).save(cas_path)

    tool_schema = {
        "type": "object",
        "required": ["city", "limit"],
        "properties": {"city": {"type": "string"}, "limit": {"type": "integer", "minimum": 1}},
    }

    with tape(cas_path, mode="replay") as sess:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Return JSON"}],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "CityResult", "schema": req_schema},
                    },
                },
            )
        parsed = sess.assert_json_schema()  # auto-extracted from request response_format
        assert parsed == {"answer": "Tokyo", "confidence": 0.95}
        tool_args = sess.assert_tool_args_schema("lookup_city", tool_schema)
        assert tool_args == [{"city": "Tokyo", "limit": 5}]

        with pytest.raises(TapeAssertionError, match="violates maximum"):
            sess.assert_json_schema(
                {"type": "object", "properties": {"confidence": {"type": "number", "maximum": 0.5}}}
            )
        with pytest.raises(TapeAssertionError, match="missing_tool"):
            sess.assert_tool_args_schema("missing_tool", tool_schema)

    # Eval runner json_schema file reference + failure detection
    schema_file = tmp_path / "out.schema.json"
    schema_file.write_text(json.dumps(req_schema), encoding="utf-8")
    report_ok = run_eval_suite(
        {
            "name": "schema_suite",
            "cases": [
                {"name": "ok_case", "cassette": cas_path.name, "json_schema": "out.schema.json"}
            ],
        },
        base_dir=tmp_path,
    )
    assert report_ok.passed_cases == 1

    report_fail = run_eval_suite(
        {
            "name": "schema_fail_suite",
            "cases": [
                {
                    "name": "bad_case",
                    "cassette": cas_path.name,
                    "json_schema": {"type": "object", "required": ["nonexistent"]},
                }
            ],
        },
        base_dir=tmp_path,
    )
    assert report_fail.failed_cases == 1
    assert any("json_schema" in msg for msg in report_fail.results[0].failures)

    # Schema loader errors
    assert load_json_schema(True) is True
    with pytest.raises(TapeNotFoundError):
        load_json_schema(tmp_path / "no_such.schema.json")
    with pytest.raises(TapeError):
        bad_json_file = tmp_path / "bad.schema.json"
        bad_json_file.write_text("{", encoding="utf-8")
        load_json_schema(bad_json_file)

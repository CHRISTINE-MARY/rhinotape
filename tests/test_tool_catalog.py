"""Tests for tool catalog bloat, schema token-tax, and duplicate-capability auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_tool_catalog,
    render_tool_catalog_markdown,
    render_tool_catalog_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _openai_tool(name: str, desc: str, props: dict[str, dict[str, object]]) -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props},
        },
    }


def test_clean_openai_and_anthropic_tool_catalogs_pass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Check customer order status and generate a shipping label.",
            extra_request_body={
                "tools": [
                    _openai_tool(
                        "get_order_status",
                        "Fetch current fulfillment state and carrier tracking for one order ID.",
                        {
                            "order_id": {
                                "type": "string",
                                "description": "Unique order identifier.",
                            },
                            "include_items": {
                                "type": "boolean",
                                "description": "Return line items.",
                            },
                        },
                    ),
                    _openai_tool(
                        "create_shipping_label",
                        "Purchase and print a domestic parcel label for a fulfilled warehouse box.",
                        {
                            "shipment_id": {"type": "string", "description": "Warehouse shipment."},
                            "carrier": {"type": "string", "enum": ["ups", "fedex"]},
                        },
                    ),
                ]
            },
        )
        .add_anthropic_message(
            "Summarize support policy.",
            extra_request_body={
                "tools": [
                    {
                        "name": "lookup_policy",
                        "description": "Retrieve store return policy guidelines by country code.",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "country": {"type": "string", "description": "ISO country code."},
                                "category": {"type": "string", "enum": ["retail", "digital"]},
                            },
                        },
                    }
                ]
            },
        )
        .build()
    )
    rep = audit_tool_catalog(cas, strict_token_tax=True)
    assert rep.passed is True
    assert rep.turns_with_tools == 2
    assert rep.issues == []


def test_cat001_detects_oversized_tool_catalog() -> None:
    tools = [
        _openai_tool(
            f"action_tool_{idx}",
            f"Perform distinct backend operation number {idx} for billing.",
            {"item_id": {"type": "string", "description": "Target item ID."}},
        )
        for idx in range(5)
    ]
    cas = (
        CassetteBuilder()
        .add_openai_chat("Run operation.", extra_request_body={"tools": tools})
        .build()
    )
    rep = audit_tool_catalog(cas, max_tools_per_turn=3)
    assert rep.passed is False
    assert rep.max_tools_observed == 5
    assert any(i.rule_id == "CAT001" for i in rep.issues)


def test_cat002_detects_missing_tool_and_parameter_descriptions() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Do work.",
            extra_request_body={
                "tools": [
                    _openai_tool("tiny", "short", {}),
                    _openai_tool(
                        "query_metrics",
                        "Query time-series telemetry counters over an explicit window.",
                        {
                            "metric": {"type": "string"},
                            "window": {"type": "string", "description": "Aggregation span."},
                        },
                    ),
                ]
            },
        )
        .build()
    )
    rep = audit_tool_catalog(cas)
    assert rep.passed is False
    cat002 = [i for i in rep.issues if i.rule_id == "CAT002"]
    assert len(cat002) == 2


def test_cat003_detects_near_duplicate_capabilities() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Find customer",
            extra_request_body={
                "tools": [
                    _openai_tool(
                        "search_customer_records",
                        "Search customer records matching query filters and return profile rows.",
                        {"query": {"type": "string", "description": "Search filter text."}},
                    ),
                    _openai_tool(
                        "find_customer_records",
                        "Find customer records matching query filters and return profile rows.",
                        {"query": {"type": "string", "description": "Search filter text."}},
                    ),
                ]
            },
        )
        .build()
    )
    rep = audit_tool_catalog(cas, duplicate_similarity=0.75)
    assert rep.passed is False
    assert rep.duplicate_pairs == 1
    assert any(i.rule_id == "CAT003" for i in rep.issues)


def test_cat004_excessive_schema_token_tax_warning_vs_strict() -> None:
    filler = "Detailed domain constraint explaining permissible values and edge behavior. " * 20
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Hi",
            extra_request_body={
                "tools": [
                    _openai_tool(
                        "alpha_op",
                        f"Execute alpha operation carefully. {filler}",
                        {"id": {"type": "string", "description": "Identifier"}},
                    )
                ]
            },
        )
        .build()
    )
    rep_warn = audit_tool_catalog(cas)
    assert rep_warn.passed is True
    assert any(i.rule_id == "CAT004" and i.severity == "warning" for i in rep_warn.issues)

    rep_strict = audit_tool_catalog(cas, strict_token_tax=True)
    assert rep_strict.passed is False
    assert any(i.rule_id == "CAT004" and i.severity == "error" for i in rep_strict.issues)


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "cat.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat("Run", extra_request_body={"tools": [_openai_tool("bad", "", {})]})
        .save(path)
    )
    rep = audit_tool_catalog(tmp_path)
    assert rep.passed is False
    assert "CAT002" in render_tool_catalog_text(rep)
    assert "| `CAT002`" in render_tool_catalog_markdown(rep)
    assert audit_tool_catalog(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_tool_catalog(tmp_path / "missing.tape.json")


def test_cli_tool_catalog_flags_validation_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_cat.tape.json"
    specs = [
        ("create_invoice", "Generate a PDF billing invoice document for completed subscriptions."),
        ("ship_parcel", "Dispatch warehouse fulfillment boxes with carrier tracking labels."),
        ("emit_telemetry", "Publish structured observability metrics to monitoring pipelines."),
        ("send_receipt", "Email finalized payment confirmation receipts to registered buyers."),
    ]
    tools = [
        _openai_tool(name, desc, {"id": {"type": "string", "description": "Record ID"}})
        for name, desc in specs
    ]
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Run batch", extra_request_body={"tools": tools})
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["tool-catalog", str(cas_path), "--max-tools", "2", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "cat.md"
    assert cli_main(["tool-catalog", str(cas_path), "--markdown", "-o", str(out_md)]) == 0
    assert "## Tool Catalog Bloat & Capability Audit: `PASS`" in out_md.read_text(encoding="utf-8")

    # Invalid parameter thresholds exit cleanly with rc=1
    assert cli_main(["tool-catalog", str(cas_path), "--max-tools", "0"]) == 1
    assert cli_main(["tool-catalog", str(cas_path), "--duplicate-similarity", "1.5"]) == 1


def test_tape_session_assert_lean_tool_catalog(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_cat.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat("Run", extra_request_body={"tools": [_openai_tool("nop", "bad", {})]})
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Run"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="CAT002"):
            session.assert_lean_tool_catalog()


def test_gemini_function_declarations_extraction() -> None:
    cas = (
        CassetteBuilder()
        .add_gemini_generate(
            "Check weather.",
            extra_request_body={
                "tools": [
                    {
                        "functionDeclarations": [
                            {
                                "name": "get_weather",
                                "description": "Get live forecast conditions for a named city.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "city": {"type": "string", "description": "City name."}
                                    },
                                },
                            }
                        ]
                    }
                ]
            },
        )
        .build()
    )
    rep = audit_tool_catalog(cas)
    assert rep.passed is True
    assert rep.turns_with_tools == 1

"""Tests for tool data-dependency DAG and parallelization critical-path optimizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    analyze_tool_dag,
    render_tool_dag_markdown,
    render_tool_dag_mermaid,
    render_tool_dag_text,
)
from rhinotape.cli import main


def test_independent_sequential_tools_collapse_to_single_stage(tmp_path: Path) -> None:
    cas = tmp_path / "indep.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Check weather in Tokyo, Paris, and Oslo.",
        reply="",
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
        latency_ms=100.0,
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Next weather."},
            {
                "role": "tool",
                "tool_call_id": "call_synth_1",
                "content": json.dumps({"city": "Tokyo", "temp_c": 18}),
            },
        ],
        reply="",
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}],
        latency_ms=100.0,
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Last weather."},
            {
                "role": "tool",
                "tool_call_id": "call_synth_2",
                "content": json.dumps({"city": "Paris", "temp_c": 14}),
            },
        ],
        reply="",
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Oslo"}}],
        latency_ms=100.0,
    )
    b.save(cas)

    rep = analyze_tool_dag(cas)
    assert rep.total_tool_calls == 3
    assert rep.actual_sequential_rounds == 3
    assert rep.critical_path_rounds == 1
    assert rep.parallelizable_calls == 2
    assert rep.estimated_latency_saved_ms == 200.0
    assert all(n.parallel_stage == 0 for n in rep.nodes)
    assert "Tool Dependency DAG:" in render_tool_dag_text(rep)


def test_data_dependent_chain_preserves_critical_path(tmp_path: Path) -> None:
    cas = tmp_path / "chain.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Look up Alice's recent orders.",
        reply="",
        tool_calls=[{"name": "lookup_user", "arguments": {"email": "alice@example.com"}}],
        latency_ms=80.0,
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Continue."},
            {
                "role": "tool",
                "tool_call_id": "call_synth_1",
                "content": json.dumps({"user_id": "usr_98765"}),
            },
        ],
        reply="",
        tool_calls=[{"name": "list_orders", "arguments": {"user_id": "usr_98765"}}],
        latency_ms=90.0,
    )
    b.save(cas)

    rep = analyze_tool_dag(cas)
    assert rep.total_tool_calls == 2
    assert rep.actual_sequential_rounds == 2
    assert rep.critical_path_rounds == 2
    assert rep.parallelizable_calls == 0
    assert rep.estimated_latency_saved_ms == 0.0
    assert rep.nodes[1].depends_on == (rep.nodes[0].node_id,)


def test_diamond_dependency_dag_and_mermaid_graph(tmp_path: Path) -> None:
    cas = tmp_path / "diamond.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Find user and invoice",
        reply="",
        tool_calls=[{"name": "fetch_account", "arguments": {"slug": "acme"}}],
        latency_ms=100.0,
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Get invoice id"},
            {
                "role": "tool",
                "tool_call_id": "call_synth_1",
                "content": json.dumps({"account_id": "acct_551"}),
            },
        ],
        reply="",
        tool_calls=[{"name": "fetch_invoices", "arguments": {"account_id": "acct_551"}}],
        latency_ms=100.0,
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Also fetch contacts"},
            {
                "role": "tool",
                "tool_call_id": "call_synth_2",
                "content": json.dumps({"invoice_id": "inv_772"}),
            },
        ],
        reply="",
        tool_calls=[{"name": "fetch_contacts", "arguments": {"account_id": "acct_551"}}],
        latency_ms=100.0,
    )
    b.add_openai_chat(
        [
            {"role": "user", "content": "Send summary"},
            {
                "role": "tool",
                "tool_call_id": "call_synth_3",
                "content": json.dumps({"email": "billing@acme.test"}),
            },
        ],
        reply="",
        tool_calls=[
            {
                "name": "send_receipt",
                "arguments": {"invoice_id": "inv_772", "to": "billing@acme.test"},
            }
        ],
        latency_ms=100.0,
    )
    b.save(cas)

    rep = analyze_tool_dag(cas)
    assert rep.actual_sequential_rounds == 4
    assert rep.critical_path_rounds == 3
    assert rep.parallelizable_calls == 2
    assert rep.estimated_latency_saved_ms == 100.0

    mermaid = render_tool_dag_mermaid(rep)
    assert mermaid.startswith("graph LR")
    assert "-->" in mermaid
    assert "## Tool Dependency DAG & Parallelization Plan" in render_tool_dag_markdown(rep)


def test_tool_dag_cli_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "cli_dag.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat("Step 1", reply="", tool_calls=[{"name": "t1", "arguments": {"k": 1}}])
    b.add_openai_chat("Step 2", reply="", tool_calls=[{"name": "t2", "arguments": {"k": 2}}])
    b.save(cas)

    assert main(["tool-dag", str(cas), "--format", "mermaid"]) == 0
    assert "graph LR" in capsys.readouterr().out

    assert main(["tool-dag", str(cas), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["critical_path_rounds"] == 1
    assert payload["parallelizable_calls"] == 1


def test_tool_dag_exports_in_all() -> None:
    for sym in (
        "ToolDAGNode",
        "ToolDAGReport",
        "analyze_tool_dag",
        "render_tool_dag_markdown",
        "render_tool_dag_mermaid",
        "render_tool_dag_text",
    ):
        assert sym in rhinotape.__all__

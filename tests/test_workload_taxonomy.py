"""Tests for workload intent taxonomy classification and model-tier rightsizing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    classify_workload,
    render_taxonomy_markdown,
    render_taxonomy_text,
)
from rhinotape.cli import main


def test_taxonomy_rightsizes_light_classification_from_gpt4o_to_mini(tmp_path: Path) -> None:
    cas = tmp_path / "classify.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Classify sentiment of: I love this workflow tool!",
        reply="positive",
        model="gpt-4o",
        input_tokens=1000,
        output_tokens=20,
    )
    b.add_openai_chat(
        "Extract entities into JSON from: Alice visited Berlin.",
        reply='{"person": "Alice", "city": "Berlin"}',
        model="gpt-4o",
        input_tokens=1200,
        output_tokens=40,
    )
    b.save(cas)

    report = classify_workload(cas)
    assert report.total_turns == 2
    assert report.category_counts["classification"] == 1
    assert report.category_counts["extraction"] == 1
    assert report.rightsizing_candidates == 2
    assert all(t.complexity_tier == "light" for t in report.turns)
    assert all(t.recommended_model == "gpt-4o-mini" for t in report.turns)
    assert report.estimated_savings_usd > 0.0
    assert report.projected_total_cost_usd < report.current_total_cost_usd


def test_taxonomy_preserves_frontier_and_standard_tools_and_code(tmp_path: Path) -> None:
    cas = tmp_path / "complex.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        "Look up customer record 42",
        reply="",
        model="gpt-4o",
        tool_calls=[{"name": "get_customer", "arguments": {"id": 42}}],
        input_tokens=800,
        output_tokens=60,
    )
    b.add_openai_chat(
        "Write a python helper to deduplicate sorted items",
        reply="```python\ndef dedupe(xs):\n    return list(dict.fromkeys(xs))\n```",
        model="gpt-4o",
        input_tokens=500,
        output_tokens=120,
    )
    b.add_openai_chat(
        "Prove why this invariant holds step by step",
        reply="Step by step analysis...",
        model="o3",
        input_tokens=600,
        output_tokens=300,
        reasoning_tokens=150,
    )
    b.save(cas)

    report = classify_workload(cas)
    assert report.turns[0].category == "tool_orchestration"
    assert report.turns[1].category == "code_generation"
    assert report.turns[2].category == "reasoning"
    assert report.turns[2].complexity_tier == "frontier"
    assert report.rightsizing_candidates == 0
    assert report.estimated_savings_usd == 0.0
    assert all(t.recommended_model == t.model for t in report.turns)


def test_taxonomy_anthropic_provider_native_and_custom_light_model(tmp_path: Path) -> None:
    cas = tmp_path / "anthropic.tape.json"
    b = CassetteBuilder()
    b.add_anthropic_message(
        "Translate into Spanish: Good morning, welcome aboard.",
        reply="Buenos días, bienvenido a bordo.",
        model="claude-3-5-sonnet",
        input_tokens=900,
        output_tokens=50,
    )
    b.save(cas)

    rep_native = classify_workload(cas)
    assert rep_native.turns[0].category == "translation"
    assert rep_native.turns[0].recommended_model == "claude-3-5-haiku"
    assert rep_native.estimated_savings_usd > 0.0

    rep_custom = classify_workload(cas, light_model="gpt-4.1-nano")
    assert rep_custom.turns[0].recommended_model == "gpt-4.1-nano"
    assert rep_custom.estimated_savings_usd > rep_native.estimated_savings_usd


def test_taxonomy_directory_scan_and_renderers(tmp_path: Path) -> None:
    d = tmp_path / "suite"
    d.mkdir()
    CassetteBuilder().add_openai_chat(
        "Summarize these release notes quickly",
        reply="Added caching, fixed retry race.",
        model="gpt-4o",
        input_tokens=1500,
        output_tokens=100,
    ).save(d / "one.tape.json")
    CassetteBuilder().add_openai_chat(
        "What is 2 + 2?",
        reply="4",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=10,
    ).save(d / "two.tape.json")

    rep = classify_workload(d)
    assert rep.total_turns == 2
    assert "summarization" in rep.category_counts
    assert "Workload Taxonomy & Rightsizing" in render_taxonomy_text(rep)
    md = render_taxonomy_markdown(rep)
    assert "## Workload Taxonomy & Model Rightsizing" in md
    assert "Rightsizing Recommendations" in md


def test_taxonomy_cli_json_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli.tape.json"
    CassetteBuilder().add_openai_chat(
        "Categorize this ticket: Cannot reset my password.",
        reply="account_access",
        model="gpt-4o",
        input_tokens=600,
        output_tokens=15,
    ).save(cas)

    rc = main(["taxonomy", str(cas), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rightsizing_candidates"] == 1
    assert payload["turns"][0]["recommended_model"] == "gpt-4o-mini"

    for sym in (
        "WORKLOAD_CATEGORIES",
        "TurnClassification",
        "WorkloadTaxonomyReport",
        "classify_workload",
        "render_taxonomy_markdown",
        "render_taxonomy_text",
    ):
        assert sym in rhinotape.__all__

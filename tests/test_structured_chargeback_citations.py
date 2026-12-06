"""Tests for prose-prefixed fenced JSON repair (#138), repriced chargeback (#140), and citations."""

from __future__ import annotations

from pathlib import Path

from rhinotape import (
    CassetteBuilder,
    ModelPrice,
    build_chargeback_report,
    repair_json_text,
    verify_citations,
)


def test_repair_json_text_handles_prose_before_closed_and_truncated_markdown_fences() -> None:
    raw_closed = 'Sure, here is your JSON:\n```json\n{"active": True, "items": [1, 2,\n```'
    parsed, steps = repair_json_text(raw_closed)
    assert parsed == {"active": True, "items": [1, 2]}
    assert "strip_prose_wrapper" in steps
    assert "strip_markdown_fence" in steps
    assert "close_truncated_delimiters" in steps

    raw_complete = 'Here is the payload:\n```json\n{"ok": true}\n```\nHope that helps!'
    parsed_ok, steps_ok = repair_json_text(raw_complete)
    assert parsed_ok == {"ok": True}
    assert steps_ok == ("strip_prose_wrapper", "strip_markdown_fence")

    raw_open = 'Output:\n```json\n{"items": ["a", "b"'
    parsed_open, steps_open = repair_json_text(raw_open)
    assert parsed_open == {"items": ["a", "b"]}
    assert "strip_prose_wrapper" in steps_open
    assert "strip_markdown_fence" in steps_open


def test_chargeback_preserves_repriced_costs_and_negative_cache_write_surcharges(
    tmp_path: Path,
) -> None:
    cas = (
        CassetteBuilder(tmp_path / "custom.tape.json", metadata={"tenant_id": "team_ent"})
        .add_openai_chat(
            "Work", reply="Done", model="gpt-4o", input_tokens=100_000, output_tokens=0
        )
        .build()
        .reprice({"gpt-4o": ModelPrice(input_per_million=20.0, output_per_million=60.0)})
    )
    rep = build_chargeback_report(cas, budgets={"team_ent": 1.00})
    assert rep.total_cost_usd == 2.0
    assert rep.passed is False

    # Anthropic cache-creation surcharge (negative cache savings) must not be clamped to 0.0
    anth_cas = (
        CassetteBuilder(tmp_path / "anth_cw.tape.json", metadata={"tenant_id": "team_anth"})
        .add_anthropic_message(
            "Seed cache",
            reply="Cached",
            model="claude-3-5-sonnet-20241022",
            input_tokens=10_000,
            output_tokens=100,
            cache_creation_tokens=10_000,
        )
        .build()
    )
    rep_anth = build_chargeback_report(anth_cas)
    assert rep_anth.total_cache_savings_usd < 0.0


def test_verify_citations_catches_non_contiguous_doc_id_gaps(tmp_path: Path) -> None:
    cas_path = tmp_path / "non_contig.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        '<doc id="10">Only document ten exists here.</doc>\nAnswer and cite.',
        reply="Supported by [10] and hallucinated [2] plus [doc_3].",
    ).save()

    rep = verify_citations(cas_path)
    assert rep.sources_detected == 1
    assert rep.passed is False
    phantom_cites = {iss.citation for iss in rep.issues if iss.rule_id == "CIT002"}
    assert phantom_cites == {"[2]", "[doc_3]"}

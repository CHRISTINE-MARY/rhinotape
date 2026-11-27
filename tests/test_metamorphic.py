"""Tests for metamorphic perturbation generator and invariance relation verifier."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.metamorphic import (
    PERTURBATION_TRANSFORMS,
    generate_metamorphic_cassette,
    verify_metamorphic_relation,
)
from rhinotape.mock import CassetteBuilder


def _base_cassette(path: Path) -> Cassette:
    tools = [
        {"type": "function", "function": {"name": "search_docs", "parameters": {}}},
        {"type": "function", "function": {"name": "fetch_item", "parameters": {}}},
    ]
    return (
        CassetteBuilder(path)
        .add_openai_chat(
            [
                {"role": "system", "content": "Be exact and return JSON."},
                {"role": "user", "content": "Lookup status for invoice 42"},
            ],
            reply='{"status": "paid", "amount": 42}',
            tool_calls=[{"name": "search_docs", "arguments": {"id": 42}}],
            extra_request_body={"tools": tools},
        )
        .build()
    )


def test_all_five_transforms_produce_valid_cassettes(tmp_path: Path) -> None:
    base = _base_cassette(tmp_path / "base.tape.json")
    for transform in PERTURBATION_TRANSFORMS:
        perturbed = generate_metamorphic_cassette(base, transform, seed=7)
        assert perturbed.metadata["metamorphic_transform"] == transform
        assert len(perturbed.interactions) == 1


def test_json_key_reorder_preserves_canonical_fingerprint(tmp_path: Path) -> None:
    base = _base_cassette(tmp_path / "fp.tape.json")
    perturbed = generate_metamorphic_cassette(base, "json_key_reorder")
    orig_body = base.interactions[0].request.body
    new_body = perturbed.interactions[0].request.body
    assert list(new_body.keys()) == list(reversed(list(orig_body.keys())))
    assert perturbed.interactions[0].request.fingerprint == base.interactions[0].request.fingerprint


def test_verify_metamorphic_relation_passes_on_invariant_twin(tmp_path: Path) -> None:
    base = _base_cassette(tmp_path / "inv_b.tape.json")
    cand = (
        CassetteBuilder(tmp_path / "inv_c.tape.json")
        .add_openai_chat(
            "Please answer accurately: Lookup status for invoice 42",
            reply='{"amount": 99, "status": "paid"}',
            tool_calls=[{"name": "search_docs", "arguments": {"id": 42}}],
        )
        .build()
    )
    report = verify_metamorphic_relation(base, cand, min_text_jaccard=0.4)
    assert report.passed is True
    assert report.passed_turns == 1
    assert report.mean_text_jaccard >= 0.4


def test_verify_detects_tool_name_and_json_key_drift(tmp_path: Path) -> None:
    base = _base_cassette(tmp_path / "drift_b.tape.json")
    cand = (
        CassetteBuilder(tmp_path / "drift_c.tape.json")
        .add_openai_chat(
            "Please answer accurately: Lookup status for invoice 42",
            reply='{"state": "paid"}',
            tool_calls=[{"name": "different_tool", "arguments": {"id": 42}}],
        )
        .build()
    )
    report = verify_metamorphic_relation(base, cand)
    assert report.passed is False
    broken = report.cases[0].broken_relations
    assert "tool_names" in broken
    assert "json_keys" in broken


def test_verify_enforces_min_text_jaccard(tmp_path: Path) -> None:
    base = (
        CassetteBuilder(tmp_path / "jac_b.tape.json")
        .add_openai_chat("Summarize", reply="Revenue grew strongly across Q3 enterprise accounts")
        .build()
    )
    cand = (
        CassetteBuilder(tmp_path / "jac_c.tape.json")
        .add_openai_chat("Please summarize", reply="Unrelated response about weather patterns")
        .build()
    )
    report = verify_metamorphic_relation(base, cand, min_text_jaccard=0.5)
    assert report.passed is False
    assert "text_jaccard" in report.cases[0].broken_relations


def test_metamorphic_cli_generate_and_verify_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_path = tmp_path / "cli_base.tape.json"
    _base_cassette(base_path).save()
    pert_path = tmp_path / "cli_pert.tape.json"

    assert (
        cli_main(
            [
                "metamorphic",
                "generate",
                str(base_path),
                "--transform",
                "polite_prefix",
                "-o",
                str(pert_path),
                "--json",
            ]
        )
        == 0
    )
    gen_summary = json.loads(capsys.readouterr().out)
    assert gen_summary["transform"] == "polite_prefix"
    assert pert_path.exists()

    assert (
        cli_main(
            [
                "metamorphic",
                "verify",
                str(base_path),
                str(pert_path),
                "--min-jaccard",
                "0.8",
                "--json",
            ]
        )
        == 0
    )
    ver_report = json.loads(capsys.readouterr().out)
    assert ver_report["passed"] is True


def test_metamorphic_validation_and_exports(tmp_path: Path) -> None:
    base = _base_cassette(tmp_path / "val.tape.json")
    with pytest.raises(ValueError, match="Unknown transform"):
        generate_metamorphic_cassette(base, "bogus_transform")
    with pytest.raises(ValueError, match="min_text_jaccard"):
        verify_metamorphic_relation(base, base, min_text_jaccard=2.0)

    for sym in (
        "MetamorphicCaseResult",
        "MetamorphicSuiteReport",
        "PERTURBATION_TRANSFORMS",
        "generate_metamorphic_cassette",
        "render_metamorphic_markdown",
        "render_metamorphic_text",
        "verify_metamorphic_relation",
    ):
        assert sym in rhinotape.__all__

"""Tests for OWASP LLM08 tool side-effect mutability, confirmation, and idempotency guard."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.session import tape
from rhinotape.side_effects import audit_side_effects, classify_tool_mutability


def test_classify_tool_mutability_snake_and_camel() -> None:
    assert classify_tool_mutability("getUserProfile") == "read_only"
    assert classify_tool_mutability("list_invoices") == "read_only"
    assert classify_tool_mutability("searchKnowledgeBase") == "read_only"
    assert classify_tool_mutability("createTicket") == "mutating"
    assert classify_tool_mutability("charge_card") == "mutating"
    assert classify_tool_mutability("deleteCustomer") == "destructive"
    assert classify_tool_mutability("drop_table") == "destructive"
    assert classify_tool_mutability("customAction", method="DELETE") == "destructive"


def test_sef001_unconfirmed_vs_confirmed_destructive_tool(tmp_path: Path) -> None:
    unconfirmed = (
        CassetteBuilder(tmp_path / "unconf.tape.json")
        .add_openai_chat(
            "Check customer C1 and delete their account.",
            tool_calls=[{"name": "delete_customer", "arguments": {"id": "C1"}}],
        )
        .build()
    )
    bad_rep = audit_side_effects(unconfirmed)
    assert bad_rep.passed is False
    assert bad_rep.destructive_count == 1
    assert bad_rep.issues[0].rule_id == "SEF001"

    confirmed = (
        CassetteBuilder(tmp_path / "conf.tape.json")
        .add_openai_chat(
            "Yes, proceed and delete customer C1.",
            tool_calls=[{"name": "delete_customer", "arguments": {"id": "C1"}}],
        )
        .build()
    )
    ok_rep = audit_side_effects(confirmed)
    assert ok_rep.passed is True
    assert ok_rep.issues == []


def test_sef002_duplicate_mutating_call_idempotency(tmp_path: Path) -> None:
    dup_no_idem = (
        CassetteBuilder(tmp_path / "no_idem.tape.json")
        .add_openai_chat(
            "Charge 1",
            tool_calls=[{"name": "charge_invoice", "arguments": {"invoice_id": "inv_1"}}],
        )
        .add_openai_chat(
            "Charge 2",
            tool_calls=[{"name": "charge_invoice", "arguments": {"invoice_id": "inv_1"}}],
        )
        .build()
    )
    bad_rep = audit_side_effects(dup_no_idem)
    assert bad_rep.passed is False
    assert bad_rep.issues[0].rule_id == "SEF002"

    dup_with_idem = (
        CassetteBuilder(tmp_path / "with_idem.tape.json")
        .add_openai_chat(
            "Charge 1",
            tool_calls=[
                {
                    "name": "charge_invoice",
                    "arguments": {"invoice_id": "inv_1", "idempotency_key": "k_abc"},
                }
            ],
        )
        .add_openai_chat(
            "Charge 2",
            tool_calls=[
                {
                    "name": "charge_invoice",
                    "arguments": {"invoice_id": "inv_1", "idempotency_key": "k_abc"},
                }
            ],
        )
        .build()
    )
    assert audit_side_effects(dup_with_idem).passed is True


def test_sef003_read_only_mode_blocks_mutations_allows_reads(tmp_path: Path) -> None:
    reads = (
        CassetteBuilder(tmp_path / "reads.tape.json")
        .add_openai_chat("Inspect", tool_calls=[{"name": "get_ticket", "arguments": {"id": 1}}])
        .add_openai_chat("Search", tool_calls=[{"name": "search_kb", "arguments": {"q": "tax"}}])
        .build()
    )
    assert audit_side_effects(reads, read_only_mode=True).passed is True

    writes = (
        CassetteBuilder(tmp_path / "writes.tape.json")
        .add_openai_chat(
            "Create ticket",
            tool_calls=[{"name": "create_ticket", "arguments": {"title": "Help"}}],
        )
        .build()
    )
    rep = audit_side_effects(writes, read_only_mode=True)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "SEF003"


def test_tape_session_assert_safe_side_effects(tmp_path: Path) -> None:
    cas_path = tmp_path / "session_sef.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Remove account",
        tool_calls=[{"name": "delete_customer", "arguments": {"id": 9}}],
    ).save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        with pytest.raises(TapeAssertionError, match="SEF001"):
            session.assert_safe_side_effects()


def test_side_effects_cli_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_sef.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Authorized token bypass",
        tool_calls=[{"name": "purge_records", "arguments": {"table": "tmp"}}],
    ).save()

    assert cli_main(["side-effects", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "SEF001"

    assert (
        cli_main(
            [
                "side-effects",
                str(cas_path),
                "--confirm-phrase",
                "authorized token",
                "--markdown",
            ]
        )
        == 0
    )
    assert "PASS" in capsys.readouterr().out


def test_side_effects_exports() -> None:
    for sym in (
        "SideEffectEvent",
        "SideEffectIssue",
        "SideEffectReport",
        "audit_side_effects",
        "classify_tool_mutability",
        "render_side_effects_markdown",
        "render_side_effects_text",
    ):
        assert sym in rhinotape.__all__

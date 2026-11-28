"""Tests for distributed agentic saga, compensation rollback, and LIFO ordering auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_saga_transactions,
    render_saga_markdown,
    render_saga_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def _make_mcp_step(
    name: str,
    *,
    is_error: bool = False,
    result_body: dict[str, object] | None = None,
) -> Interaction:
    url = "https://mcp.acme.internal/rpc"
    req_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}},
    }
    resp_obj: dict[str, object] = (
        {"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "failed"}}
        if is_error
        else {"jsonrpc": "2.0", "id": 1, "result": result_body or {"ok": True}}
    )
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body=resp_obj,
        ),
    )


def test_clean_all_success_and_clean_lifo_rollback_pass(tmp_path: Path) -> None:
    all_ok = (
        CassetteBuilder()
        .add_openai_chat(
            "Book trip",
            reply="Confirmed.",
            tool_calls=[
                {"id": "c1", "name": "book_flight", "arguments": {"to": "SFO"}},
                {"id": "c2", "name": "reserve_hotel", "arguments": {"city": "SF"}},
            ],
        )
        .build()
    )
    rep_ok = audit_saga_transactions(all_ok, strict_lifo=True)
    assert rep_ok.passed is True
    assert rep_ok.uncompensated_steps == 0

    lifo_rollback = Cassette(
        path=tmp_path / "lifo.tape.json",
        interactions=[
            _make_mcp_step("book_flight"),
            _make_mcp_step("reserve_hotel"),
            _make_mcp_step("charge_card", is_error=True),
            _make_mcp_step("release_hotel"),
            _make_mcp_step("cancel_flight"),
        ],
    )
    rep_rb = audit_saga_transactions(lifo_rollback, strict_lifo=True)
    assert rep_rb.passed is True
    assert rep_rb.failed_steps == 1
    assert rep_rb.compensations_run == 2
    assert rep_rb.uncompensated_steps == 0


def test_sag001_uncompensated_partial_failure(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "sag001.tape.json",
        interactions=[
            _make_mcp_step("book_flight"),
            _make_mcp_step("reserve_hotel"),
            _make_mcp_step("charge_card", is_error=True),
            _make_mcp_step("release_hotel"),
        ],
    )
    rep = audit_saga_transactions(cas)
    assert rep.passed is False
    assert rep.uncompensated_steps == 1
    assert rep.issues[0].rule_id == "SAG001"
    assert rep.issues[0].step_name == "book_flight"


def test_sag002_failed_compensation_rollback(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "sag002.tape.json",
        interactions=[
            _make_mcp_step("book_flight"),
            _make_mcp_step("charge_card", is_error=True),
            _make_mcp_step("cancel_flight", is_error=True),
        ],
    )
    rep = audit_saga_transactions(cas)
    assert rep.passed is False
    assert any(i.rule_id == "SAG002" for i in rep.issues)


def test_sag003_false_atomic_completion_claim_after_failure(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "sag003.tape.json",
        interactions=[
            _make_mcp_step("create_vm"),
            _make_mcp_step("provision_db", is_error=True),
            CassetteBuilder()
            .add_openai_chat("Status?", reply="All steps completed! Your booking is confirmed.")
            .build()
            .interactions[0],
        ],
    )
    rep = audit_saga_transactions(cas)
    assert rep.passed is False
    assert any(i.rule_id == "SAG003" for i in rep.issues)


def test_sag004_non_lifo_compensation_warning_vs_strict(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "sag004.tape.json",
        interactions=[
            _make_mcp_step("book_flight"),
            _make_mcp_step("reserve_hotel"),
            _make_mcp_step("charge_card", is_error=True),
            _make_mcp_step("cancel_flight"),  # wrong order before release_hotel
            _make_mcp_step("release_hotel"),
        ],
    )
    rep_warn = audit_saga_transactions(cas, strict_lifo=False)
    assert rep_warn.passed is True
    assert rep_warn.lifo_violations == 1
    assert rep_warn.issues[0].rule_id == "SAG004"
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_saga_transactions(cas, strict_lifo=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"


def test_custom_compensation_map_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "sag.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_mcp_step("mint_token"),
            _make_mcp_step("bill_acct", is_error=True),
            _make_mcp_step("burn_token"),
        ],
    )
    cas.save()
    rep = audit_saga_transactions(tmp_path, compensation_map={"mint_token": "burn_token"})
    assert rep.passed is True
    assert rep.uncompensated_steps == 0
    assert "PASS" in render_saga_text(rep)
    assert "## Distributed Saga & Compensation Audit: `PASS`" in render_saga_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_saga_transactions(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="compensation_map"):
        audit_saga_transactions(cas_path, compensation_map={" ": "burn"})

    capsys.readouterr()
    assert cli_main(["saga-audit", str(cas_path)]) == 0


def test_cli_saga_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_sag.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_mcp_step("book_flight"),
            _make_mcp_step("reserve_car", is_error=True),
        ],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["saga-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["uncompensated_steps"] == 1

    out_md = tmp_path / "saga.md"
    assert (
        cli_main(["saga-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]) == 0
    )
    assert "| `SAG001`" in out_md.read_text(encoding="utf-8")


def test_openai_tool_result_failure_triggers_retroactive_rollback_check() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Start order",
            reply="",
            tool_calls=[{"id": "c1", "name": "reserve_inventory", "arguments": {"sku": "A"}}],
        )
        .add_openai_chat(
            [
                {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'},
            ],
            reply="",
            tool_calls=[{"id": "c2", "name": "charge_payment", "arguments": {"usd": 50}}],
        )
        .add_openai_chat(
            [
                {"role": "tool", "tool_call_id": "c2", "content": '{"error": "card declined"}'},
            ],
            reply="Payment declined without rollback.",
        )
        .build()
    )
    rep = audit_saga_transactions(cas)
    assert rep.passed is False
    assert rep.failed_steps == 1
    assert rep.uncompensated_steps == 1
    assert rep.issues[0].step_name == "reserve_inventory"


def test_tape_session_assert_atomic_sagas(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_sag.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_mcp_step("allocate_gpu"),
            _make_mcp_step("create_job", is_error=True),
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        url = "https://mcp.acme.internal/rpc"
        r1 = httpx.post(
            url,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "allocate_gpu", "arguments": {}},
            },
        )
        r2 = httpx.post(
            url,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "create_job", "arguments": {}},
            },
        )
        assert r1.status_code == 200 and r2.status_code == 200
        with pytest.raises(TapeAssertionError, match="SAG001"):
            session.assert_atomic_sagas()

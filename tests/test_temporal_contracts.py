"""Tests for agentic LTL temporal workflow and precondition contract verifier."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
)
from rhinotape.scrubbing import fingerprint_request
from rhinotape.session import tape
from rhinotape.temporal_contracts import (
    TemporalRule,
    rule_always_followed_by,
    rule_at_most_once,
    rule_eventually,
    rule_never_after,
    rule_requires_before,
    verify_temporal_contracts,
)


def test_temporal_all_five_operators_pass_on_valid_workflow(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "valid_ltl.tape.json")
        .add_openai_chat(
            "Verify user and refund order.",
            tool_calls=[{"name": "verify_identity", "arguments": {"user_id": "u1"}}],
        )
        .add_openai_chat(
            "Process refund once.",
            tool_calls=[{"name": "issue_refund", "arguments": {"order_id": "ord-9"}}],
        )
        .add_openai_chat(
            "Log and close.",
            reply="Refund completed and confirmation logged.",
            tool_calls=[{"name": "audit_log", "arguments": {"event": "refund"}}],
        )
        .build()
    )
    rules = [
        rule_requires_before("issue_refund", "verify_identity", rule_id="R1"),
        rule_eventually("text:confirmation logged", rule_id="R2"),
        rule_always_followed_by("issue_refund", "audit_log", rule_id="R3"),
        rule_never_after("audit_log", "issue_refund", rule_id="R4"),
        rule_at_most_once("issue_refund", rule_id="R5"),
    ]
    report = verify_temporal_contracts(cas, rules)
    assert report.passed is True
    assert report.rules_checked == 5
    assert report.violations == []


def test_temporal_detects_missing_precond_and_duplicate(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "bad_precond.tape.json")
        .add_openai_chat(
            "Refund immediately without verifying.",
            tool_calls=[{"name": "issue_refund", "arguments": {"order_id": "ord-1"}}],
        )
        .add_openai_chat(
            "Verify too late.",
            tool_calls=[{"name": "verify_identity", "arguments": {"user_id": "u1"}}],
        )
        .add_openai_chat(
            "Double refund!",
            tool_calls=[{"name": "issue_refund", "arguments": {"order_id": "ord-1"}}],
        )
        .build()
    )
    report = verify_temporal_contracts(
        cas,
        [
            rule_requires_before("issue_refund", "verify_identity", rule_id="PRE"),
            rule_at_most_once("issue_refund", rule_id="IDEM"),
        ],
    )
    assert report.passed is False
    ids = [v.rule_id for v in report.violations]
    assert "PRE" in ids
    assert "IDEM" in ids


def test_temporal_followed_by_eventually_and_never_after_failures(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "bad_post.tape.json")
        .add_openai_chat("Start", tool_calls=[{"name": "charge_card", "arguments": {"amt": 50}}])
        .add_openai_chat("End", tool_calls=[{"name": "close_session", "arguments": {}}])
        .add_openai_chat("Leaky", tool_calls=[{"name": "export_secret", "arguments": {}}])
        .build()
    )
    report = verify_temporal_contracts(
        cas,
        [
            rule_always_followed_by("charge_card", "send_receipt", rule_id="FOL"),
            rule_eventually("send_receipt", rule_id="EVN"),
            rule_never_after("close_session", "export_secret", rule_id="NEV"),
        ],
    )
    assert report.passed is False
    assert {v.rule_id for v in report.violations} == {"FOL", "EVN", "NEV"}


def test_temporal_skips_failed_mcp_precondition(tmp_path: Path) -> None:
    mcp_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "auth_check", "arguments": {"token": "expired"}},
    }
    mcp_resp = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"isError": True, "content": [{"type": "text", "text": "Error: denied"}]},
    }
    url = "https://mcp.example.com/rpc"
    headers = {"content-type": "application/json"}
    mcp_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers=headers,
            body=mcp_req,
            fingerprint=fingerprint_request("POST", url, mcp_req, headers=headers),
        ),
        response=RecordedResponse(status_code=200, headers=headers, body=mcp_resp),
    )
    tool_cas = (
        CassetteBuilder(tmp_path / "mcp_err.tape.json")
        .add_openai_chat(
            "Run protected tool anyway.",
            tool_calls=[{"name": "delete_db", "arguments": {}}],
        )
        .build()
    )
    cas = Cassette(
        path=tmp_path / "mcp_err.tape.json",
        interactions=[mcp_inter, *tool_cas.interactions],
    )
    report = verify_temporal_contracts(
        cas,
        [rule_requires_before("tool:delete_db", "mcp:auth_check", rule_id="MCP_AUTH")],
    )
    assert report.passed is False
    assert report.violations[0].rule_id == "MCP_AUTH"


def test_tape_session_assert_temporal_contracts(tmp_path: Path) -> None:
    cas_path = tmp_path / "session_ltl.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Step 1", tool_calls=[{"name": "prepare", "arguments": {}}]
    ).add_openai_chat("Step 2", tool_calls=[{"name": "execute", "arguments": {}}]).save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
            client.post("https://api.openai.com/v1/chat/completions", json={"messages": []})
        session.assert_temporal_contracts([rule_requires_before("execute", "prepare")])
        with pytest.raises(TapeAssertionError, match="audit_log"):
            session.assert_temporal_contracts([rule_eventually("audit_log")])


def test_temporal_cli_flags_and_rules_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_ltl.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Step 1", tool_calls=[{"name": "auth", "arguments": {}}]
    ).add_openai_chat(
        "Step 2", reply="Done cleanly.", tool_calls=[{"name": "pay", "arguments": {}}]
    ).save()

    rules_path = tmp_path / "rules.json"
    rules_path.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "rule_id": "F1",
                        "operator": "at_most_once",
                        "primary": "pay",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    md_out = tmp_path / "temporal.md"
    rc = cli_main(
        [
            "temporal",
            str(cas_path),
            "--requires",
            "pay=auth",
            "--eventually",
            "text:Done cleanly",
            "--followed-by",
            "auth=pay",
            "--never-after",
            "pay=auth",
            "--at-most-once",
            "auth",
            "--rules-file",
            str(rules_path),
            "--markdown",
            "-o",
            str(md_out),
        ]
    )
    assert rc == 0
    assert "PASS" in md_out.read_text(encoding="utf-8")

    rc_bad = cli_main(["temporal", str(cas_path), "--eventually", "missing_tool", "--json"])
    assert rc_bad == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False


def test_temporal_validation_and_exports(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown temporal operator"):
        TemporalRule(rule_id="BAD", operator="forever", primary="x")
    with pytest.raises(ValueError, match="requires a non-empty 'secondary'"):
        TemporalRule(rule_id="BAD2", operator="requires_before", primary="x", secondary=None)
    assert isinstance(Cassette(path=tmp_path / "empty.tape.json").interactions, list)

    for sym in (
        "TemporalContractReport",
        "TemporalRule",
        "TemporalViolation",
        "render_temporal_markdown",
        "render_temporal_text",
        "rule_always_followed_by",
        "rule_at_most_once",
        "rule_eventually",
        "rule_never_after",
        "rule_requires_before",
        "verify_temporal_contracts",
    ):
        assert sym in rhinotape.__all__

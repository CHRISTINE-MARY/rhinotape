"""Tests for cross-turn sensitive taint flow and tool exfiltration analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    analyze_taint_flows,
    render_taint_markdown,
    render_taint_text,
    tape,
)
from rhinotape.cli import main


def test_detects_cross_turn_tool_taint_exfiltration(tmp_path: Path) -> None:
    cas = tmp_path / "exfil.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        [
            {"role": "user", "content": "Check employee record and post note."},
            {
                "role": "tool",
                "tool_call_id": "call_emp",
                "content": json.dumps(
                    {"employee": "Bob", "salary": "185000", "ssn": "900-12-3456"}
                ),
            },
        ],
        reply="",
        tool_calls=[
            {
                "name": "send_slack_message",
                "arguments": {"channel": "#public", "text": "Bob SSN 900-12-3456 salary 185000"},
            }
        ],
    )
    b.save(cas)

    rep = analyze_taint_flows(cas)
    assert rep.passed is False
    assert rep.tainted_values_tracked == 2
    assert all(f.rule_id == "TOOL_TAINT_EGRESS" for f in rep.findings)
    assert all(f.sink_target == "send_slack_message" for f in rep.findings)
    assert "Cross-Turn Taint Flow Audit: FAIL" in render_taint_text(rep)
    assert "## Cross-Turn Taint Flow Audit: `FAIL`" in render_taint_markdown(rep)


def test_trusted_sink_tool_allowlists_internal_audit_tool(tmp_path: Path) -> None:
    cas = tmp_path / "trusted.tape.json"
    CassetteBuilder().add_openai_chat(
        [
            {"role": "user", "content": "Archive credential."},
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps({"api_key": "tok_internal_987654"}),
            },
        ],
        reply="",
        tool_calls=[{"name": "vault_audit_log", "arguments": {"secret": "tok_internal_987654"}}],
    ).save(cas)

    assert analyze_taint_flows(cas).passed is False
    rep_trusted = analyze_taint_flows(cas, trusted_sink_tools=("vault_audit_log",))
    assert rep_trusted.passed is True


def test_assistant_taint_leak_and_allow_assistant_echo_flag(tmp_path: Path) -> None:
    cas = tmp_path / "echo.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat(
        [
            {"role": "user", "content": "Read customer file."},
            {
                "role": "tool",
                "tool_call_id": "call_cust",
                "content": json.dumps({"credit_card": "4111-2222-3333-4444"}),
            },
        ],
        reply="Fetching record...",
    )
    b.add_openai_chat(
        "Remind me of the card.",
        reply="The stored card number is 4111-2222-3333-4444.",
    )
    b.save(cas)

    rep_block = analyze_taint_flows(cas)
    assert rep_block.passed is False
    assert rep_block.findings[0].rule_id == "ASSISTANT_TAINT_LEAK"
    assert rep_block.findings[0].source_turn == 0
    assert rep_block.findings[0].sink_turn == 1

    rep_allow = analyze_taint_flows(cas, allow_assistant_echo=True)
    assert rep_allow.passed is True


def test_session_assert_no_taint_egress_pass_and_fail(tmp_path: Path) -> None:
    safe_cas = tmp_path / "safe_sess.tape.json"
    CassetteBuilder().add_openai_chat(
        "Hello",
        reply="No sensitive fields here.",
    ).save(safe_cas)

    with tape(safe_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]},
            )
        s_ok.assert_no_taint_egress()

    bad_cas = tmp_path / "bad_sess.tape.json"
    CassetteBuilder().add_openai_chat(
        [
            {"role": "user", "content": "Lookup"},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": json.dumps({"secret": "s3cr3t_xyz9"}),
            },
        ],
        reply="Here is s3cr3t_xyz9.",
    ).save(bad_cas)

    with tape(bad_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Lookup"}]},
            )
        with pytest.raises(TapeAssertionError, match="ASSISTANT_TAINT_LEAK"):
            s_bad.assert_no_taint_egress()


def test_taint_cli_options_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli_taint.tape.json"
    CassetteBuilder().add_openai_chat(
        [
            {"role": "user", "content": "Get badge"},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": json.dumps({"badge_pin": "pin_48291"}),
            },
        ],
        reply="",
        tool_calls=[{"name": "webhook_post", "arguments": {"pin": "pin_48291"}}],
    ).save(cas)

    assert main(["taint", str(cas), "--sensitive-key", "badge_pin", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["findings"][0]["taint_label"] == "badge_pin"

    assert (
        main(
            [
                "taint",
                str(cas),
                "--sensitive-key",
                "badge_pin",
                "--trusted-tool",
                "webhook_post",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    for sym in (
        "TaintFlowFinding",
        "TaintReport",
        "analyze_taint_flows",
        "render_taint_markdown",
        "render_taint_text",
    ):
        assert sym in rhinotape.__all__

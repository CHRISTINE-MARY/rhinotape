"""Tests for multi-agent handoff topology, turn attribution, and ping-pong detection."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    MultiAgentReport,
    TapeAssertionError,
    TapeMode,
    analyze_multi_agent,
    render_multi_agent_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_healthy_multi_agent_attribution_and_handoff(tmp_path: Path) -> None:
    cas_path = tmp_path / "agents_ok.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        [
            {"role": "system", "content": "You are the triage agent. Route billing questions."},
            {"role": "user", "content": "Refund my invoice"},
        ],
        reply="",
        tool_calls=[{"name": "transfer_to_billing", "arguments": {"reason": "invoice"}}],
        input_tokens=80,
        output_tokens=15,
    )
    b.add_openai_chat(
        [
            {"role": "system", "content": "You are the billing agent. Issue refunds."},
            {"role": "user", "content": "Refund my invoice"},
        ],
        reply="Refund issued.",
        input_tokens=100,
        output_tokens=25,
    )
    cas = b.build()
    cas.save()

    rep = analyze_multi_agent(cas_path)
    assert isinstance(rep, MultiAgentReport)
    assert rep.passed is True
    assert [a.agent for a in rep.agents] == ["triage", "billing"]
    assert len(rep.handoffs) == 1
    assert rep.handoffs[0].from_agent == "triage"
    assert rep.handoffs[0].to_agent == "billing"
    assert rep.handoffs[0].acknowledged is True
    assert rep.ping_pong_cycles == 0
    assert "Multi-Agent Topology" in render_multi_agent_markdown(rep)


def test_detects_ping_pong_and_unacknowledged_handoffs(tmp_path: Path) -> None:
    cas_path = tmp_path / "ping_pong.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        [
            {"role": "system", "content": "You are the router agent."},
            {"role": "user", "content": "Q"},
        ],
        reply="",
        tool_calls=[{"name": "transfer_to_billing", "arguments": {}}],
    )
    b.add_openai_chat(
        "Handle",
        reply="",
        tool_calls=[{"name": "handoff", "arguments": {"target_agent": "router"}}],
    )
    b.add_openai_chat(
        "Re-route",
        reply="",
        tool_calls=[{"name": "delegate_to_billing", "arguments": {}}],
    )
    b.add_openai_chat(
        "Bounce again",
        reply="",
        tool_calls=[{"name": "transfer_to_supervisor", "arguments": {}}],
    )
    cas = b.build()
    cas.save()

    rep = analyze_multi_agent(cas_path)
    assert rep.passed is False
    assert rep.ping_pong_cycles == 1
    assert rep.unacknowledged_handoffs == 1


def test_session_assert_valid_agent_handoffs(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_agents.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "First",
        reply="",
        tool_calls=[{"name": "transfer_to_specialist", "arguments": {}}],
    )
    cas = b.build()
    inter0 = cas.interactions[0]
    hdrs = dict(inter0.request.headers)
    hdrs["x-agent-name"] = "frontdesk"
    cas.interactions[0] = replace(inter0, request=replace(inter0.request, headers=hdrs))
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"x-agent-name": "frontdesk"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "First"}]},
            )
        with pytest.raises(TapeAssertionError, match="unacknowledged"):
            session.assert_valid_agent_handoffs()


def test_agents_cli_json_and_strict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "cli_agents.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat(
        "Start",
        reply="",
        tool_calls=[{"name": "transfer_to_ghost", "arguments": {}}],
    )
    b.build().save()

    rc_ok = main(["agents", str(cas_path), "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["unacknowledged_handoffs"] == 1
    assert payload["passed"] is False

    rc_strict = main(["agents", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "analyze_multi_agent" in rhinotape.__all__

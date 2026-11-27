"""Tests for corpus invariant miner generating policy configs and pytest assertions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    TapeMode,
    evaluate_policy,
    export_mined_policy_dict,
    mine_suite_invariants,
    render_invariants_markdown,
    render_invariants_text,
    render_mined_pytest_assertions,
    tape,
)
from rhinotape.cli import main


def test_mined_policy_roundtrips_with_evaluate_policy(tmp_path: Path) -> None:
    suite = tmp_path / "corpus"
    suite.mkdir()
    CassetteBuilder().add_openai_chat(
        "Hello",
        reply='{"ok": true}',
        model="gpt-4o-mini",
        input_tokens=100,
        output_tokens=20,
        latency_ms=40.0,
    ).save(suite / "a.tape.json")
    CassetteBuilder().add_openai_chat(
        "Status",
        reply='{"status": "green"}',
        model="gpt-4o-mini",
        input_tokens=150,
        output_tokens=30,
        latency_ms=50.0,
    ).save(suite / "b.tape.json")

    inv = mine_suite_invariants(suite, headroom_pct=20.0)
    assert inv.cassettes_mined == 2
    assert inv.total_calls == 2
    assert inv.allowed_providers == ("openai",)
    assert inv.all_http_2xx is True
    assert inv.all_valid_json_outputs is True
    assert inv.max_call_tokens == 216

    policy = export_mined_policy_dict(inv)
    assert evaluate_policy(suite, policy).passed is True

    CassetteBuilder().add_anthropic_message(
        "Bad provider & huge cost",
        reply="Not json",
        model="claude-opus-4",
        input_tokens=50000,
        output_tokens=20000,
        latency_ms=900.0,
    ).save(suite / "anomaly.tape.json")
    assert evaluate_policy(suite, policy).passed is False


def test_render_mined_pytest_assertions_executes_against_session(tmp_path: Path) -> None:
    cas = tmp_path / "sess.tape.json"
    CassetteBuilder().add_openai_chat(
        "JSON ping",
        reply='{"pong": 1}',
        model="gpt-4o-mini",
        input_tokens=50,
        output_tokens=10,
        latency_ms=20.0,
    ).save(cas)

    inv = mine_suite_invariants(cas)
    code_str = render_mined_pytest_assertions(inv)
    compiled = compile(code_str, "<mined_pytest>", "exec")
    ns: dict[str, Any] = {}
    exec(compiled, ns)
    assert_fn = ns["assert_suite_invariants"]

    with tape(cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "x"}]},
            )
        assert_fn(session)


def test_detects_non_json_mixed_corpus_and_tools(tmp_path: Path) -> None:
    cas = tmp_path / "mixed.tape.json"
    CassetteBuilder().add_openai_chat(
        "Call tool",
        reply="Plain prose output",
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Hanoi"}}],
        input_tokens=200,
        output_tokens=40,
    ).save(cas)

    inv = mine_suite_invariants(cas)
    assert inv.all_valid_json_outputs is False
    assert inv.allowed_tools == ("get_weather",)
    assert "Mined Suite Invariants:" in render_invariants_text(inv)
    assert "## Mined Suite Invariants" in render_invariants_markdown(inv)


def test_mine_invariants_cli_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "cli_mine.tape.json"
    CassetteBuilder().add_openai_chat("Hi", reply='{"a": 1}', input_tokens=40).save(cas)

    pol_path = tmp_path / "policy.json"
    assert main(["mine-invariants", str(cas), "--format", "policy-json", "-o", str(pol_path)]) == 0
    pol_data = json.loads(pol_path.read_text(encoding="utf-8"))
    assert pol_data["allowed_providers"] == ["openai"]

    assert main(["mine-invariants", str(cas), "--format", "pytest"]) == 0
    py_out = capsys.readouterr().out
    assert "def assert_suite_invariants(" in py_out

    assert main(["mine-invariants", str(cas), "--format", "json"]) == 0
    rep_data = json.loads(capsys.readouterr().out)
    assert rep_data["all_valid_json_outputs"] is True


def test_invariant_miner_exports_in_all() -> None:
    for sym in (
        "MinedSuiteInvariants",
        "export_mined_policy_dict",
        "mine_suite_invariants",
        "render_invariants_markdown",
        "render_invariants_text",
        "render_mined_pytest_assertions",
    ):
        assert sym in rhinotape.__all__

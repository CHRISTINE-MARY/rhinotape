"""Tests for LLM sampling hyperparameter and determinism hygiene auditor."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_sampling_hygiene,
    render_sampling_markdown,
    render_sampling_text,
    tape,
)
from rhinotape.cli import main


def test_clean_deterministic_sampling_passes(tmp_path: Path) -> None:
    cas = tmp_path / "clean.tape.json"
    CassetteBuilder().add_openai_chat(
        "Return structured status",
        reply='{"status": "ok"}',
        extra_request_body={
            "temperature": 0.0,
            "max_tokens": 256,
            "seed": 42,
            "response_format": {"type": "json_object"},
        },
    ).save(cas)

    rep = audit_sampling_hygiene(cas, require_seed=True)
    assert rep.passed is True
    assert rep.turns_checked == 1
    assert rep.issues == ()
    assert "Sampling Hygiene Audit: PASS" in render_sampling_text(rep)


def test_detects_dual_tuning_and_high_temp_structured_call(tmp_path: Path) -> None:
    cas = tmp_path / "structured.tape.json"
    CassetteBuilder().add_openai_chat(
        "Extract fields",
        reply="{}",
        tool_calls=[{"name": "emit", "arguments": {"x": 1}}],
        extra_request_body={
            "temperature": 0.8,
            "top_p": 0.9,
            "max_tokens": 128,
            "tools": [{"type": "function", "function": {"name": "emit", "parameters": {}}}],
            "response_format": {"type": "json_object"},
        },
    ).save(cas)

    rep = audit_sampling_hygiene(cas)
    assert rep.passed is False
    by_rule = {i.rule_id: i for i in rep.issues}
    assert by_rule["SMP001"].severity == "warning"
    assert by_rule["SMP002"].severity == "error"
    md = render_sampling_markdown(rep)
    assert "## Sampling Hygiene Audit: `FAIL`" in md


def test_detects_reasoning_model_params_truncation_and_seed_gate(tmp_path: Path) -> None:
    cas_path = tmp_path / "reasoning_and_trunc.tape.json"
    CassetteBuilder().add_openai_chat(
        "Solve equation",
        reply="42",
        model="o3-mini",
        extra_request_body={"temperature": 0.5},
    ).save(cas_path)
    cas = Cassette.load(cas_path)
    inter = cas.interactions[0]
    resp_body = dict(inter.response.body)
    resp_body["choices"] = [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "x"},
            "finish_reason": "length",
        }
    ]
    cas.interactions[0] = replace(inter, response=replace(inter.response, body=resp_body))
    cas.save()

    rep = audit_sampling_hygiene(cas_path, require_seed=True)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert {"SMP003", "SMP004", "SMP005"}.issubset(rules)


def test_session_assert_sampling_hygiene_pass_and_fail(tmp_path: Path) -> None:
    ok_path = tmp_path / "ok_sess.tape.json"
    CassetteBuilder().add_openai_chat(
        "Ping",
        reply="Pong",
        extra_request_body={"temperature": 0, "max_tokens": 64},
    ).save(ok_path)

    with tape(ok_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as sess_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Ping"}]},
            )
        sess_ok.assert_sampling_hygiene(require_seed=True)

    bad_path = tmp_path / "bad_sess.tape.json"
    CassetteBuilder().add_openai_chat(
        "Tool",
        reply="",
        tool_calls=[{"name": "run", "arguments": {}}],
        extra_request_body={"temperature": 0.9, "max_tokens": 64},
    ).save(bad_path)

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as sess_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Tool"}]},
            )
        with pytest.raises(TapeAssertionError, match="SMP002"):
            sess_bad.assert_sampling_hygiene()


def test_sampling_cli_strict_json_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    warn_only_cas = tmp_path / "unbounded.tape.json"
    CassetteBuilder().add_openai_chat("Hello", reply="Hi").save(warn_only_cas)

    assert main(["sampling", str(warn_only_cas), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["warning_count"] == 1

    assert main(["sampling", str(warn_only_cas), "--strict"]) == 1
    assert main(["sampling", str(warn_only_cas), "--strict", "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "SamplingHygieneReport",
        "SamplingIssue",
        "audit_sampling_hygiene",
        "render_sampling_markdown",
        "render_sampling_text",
    ):
        assert sym in rhinotape.__all__

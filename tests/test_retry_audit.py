"""Tests for client retry-storm, non-retryable 4xx, and idempotency auditor."""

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
    audit_retry_behavior,
    render_retry_audit_markdown,
    render_retry_audit_text,
    tape,
)
from rhinotape.cli import main


def test_clean_single_retry_recovery_with_idempotency_passes(tmp_path: Path) -> None:
    cas_path = tmp_path / "healthy_retry.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat("Call 1", reply="ok1")
    b.add_openai_chat("Call 2", reply="rate limited", status_code=429)
    b.add_openai_chat("Call 2", reply="ok2", status_code=200)
    b.add_openai_chat("Call 3", reply="ok3")
    b.save(cas_path)

    cas = Cassette.load(cas_path)
    for idx in (1, 2):
        inter = cas.interactions[idx]
        hdrs = {**inter.request.headers, "Idempotency-Key": "idem-call-2"}
        cas.interactions[idx] = replace(inter, request=replace(inter.request, headers=hdrs))
    cas.save()

    rep = audit_retry_behavior(cas_path, max_amplification=1.5)
    assert rep.passed is True
    assert rep.total_requests == 4
    assert rep.logical_requests == 3
    assert rep.retry_attempts == 1
    assert rep.amplification_factor <= 1.5
    assert "Retry & Idempotency Audit: PASS" in render_retry_audit_text(rep)


def test_detects_non_retryable_4xx_retries(tmp_path: Path) -> None:
    cas = tmp_path / "bad_400.tape.json"
    b = CassetteBuilder()
    b.add_openai_chat("Bad prompt", reply="invalid param", status_code=400)
    b.add_openai_chat("Bad prompt", reply="ok after change", status_code=200)
    b.save(cas)

    cas_obj = Cassette.load(cas)
    for idx in (0, 1):
        inter = cas_obj.interactions[idx]
        hdrs = {**inter.request.headers, "Idempotency-Key": "idem-400"}
        cas_obj.interactions[idx] = replace(inter, request=replace(inter.request, headers=hdrs))
    cas_obj.save()

    rep = audit_retry_behavior(cas, max_amplification=3.0)
    assert rep.passed is False
    assert [a.rule_id for a in rep.anomalies] == ["RTY001"]
    assert rep.anomalies[0].status_code == 400


def test_detects_retry_storm_missing_idempotency_and_unrecovered_chain(
    tmp_path: Path,
) -> None:
    cas = tmp_path / "storm.tape.json"
    b = CassetteBuilder()
    for _ in range(5):
        b.add_openai_chat("Timeout query", reply="upstream unavailable", status_code=503)
    b.save(cas)

    rep = audit_retry_behavior(cas)
    assert rep.passed is False
    assert rep.retry_attempts == 4
    assert rep.amplification_factor == 5.0
    rules = {a.rule_id for a in rep.anomalies}
    assert rules == {"RTY002", "RTY003", "RTY004"}
    assert "## Retry & Idempotency Audit: `FAIL`" in render_retry_audit_markdown(rep)


def test_session_assert_healthy_retries_pass_and_fail(tmp_path: Path) -> None:
    ok_cas = tmp_path / "ok_session.tape.json"
    CassetteBuilder().add_openai_chat("A", reply="1").add_openai_chat("B", reply="2").save(ok_cas)

    with tape(ok_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "A"}]},
            )
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "B"}]},
            )
        s_ok.assert_healthy_retries()

    fail_cas = tmp_path / "fail_session.tape.json"
    CassetteBuilder().add_openai_chat("Unauth", reply="denied", status_code=401).add_openai_chat(
        "Unauth", reply="denied again", status_code=401
    ).save(fail_cas)

    with tape(fail_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Unauth"}]},
            )
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Unauth"}]},
            )
        with pytest.raises(TapeAssertionError, match="RTY001"):
            s_bad.assert_healthy_retries()


def test_retry_audit_cli_and_all_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli_rty.tape.json"
    CassetteBuilder().add_openai_chat("Ping", reply="fail", status_code=503).add_openai_chat(
        "Ping", reply="fail", status_code=503
    ).save(cas)

    assert main(["retry-audit", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["retry_attempts"] == 1

    assert main(["retry-audit", str(cas), "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "RetryAnomaly",
        "RetryAuditReport",
        "audit_retry_behavior",
        "render_retry_audit_markdown",
        "render_retry_audit_text",
    ):
        assert sym in rhinotape.__all__

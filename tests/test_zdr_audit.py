"""Tests for Zero-Data-Retention (ZDR) and sovereign residency compliance auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import TapeAssertionError, TapeMode
from rhinotape.session import tape
from rhinotape.zdr_audit import audit_zdr_compliance


def _make_clean_zdr_cassette(path: Path) -> Cassette:
    cas = (
        CassetteBuilder(path)
        .add_openai_chat(
            "Summarize quarterly risk report.",
            reply="All risk controls passed.",
            url="https://my-eu.westeurope.openai.azure.com/openai/deployments/gpt4o/chat/completions",
            extra_request_body={"store": False},
        )
        .build()
    )
    cas.interactions[0].request.headers["x-zdr-tenant"] = "eu-bank-1"
    return cas


def test_zdr_clean_eu_cassette_passes(tmp_path: Path) -> None:
    cas = _make_clean_zdr_cassette(tmp_path / "clean_zdr.tape.json")
    report = audit_zdr_compliance(
        cas,
        allowed_hosts=["*.westeurope.openai.azure.com"],
        required_region="eu",
        required_headers={"x-zdr-tenant": "eu-bank-1"},
    )
    assert report.passed is True
    assert report.total_interactions == 1
    assert report.llm_interactions == 1
    assert report.observed_hosts == ["my-eu.westeurope.openai.azure.com"]
    assert report.issues == []


def test_zdr001_detects_missing_or_true_store_flag(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "store_flags.tape.json")
        .add_openai_chat(
            "missing store false",
            reply="ok",
            url="https://api.openai.com/v1/chat/completions",
        )
        .add_openai_chat(
            "explicit store true",
            reply="ok",
            url="https://api.openai.com/v1/responses",
            extra_request_body={"store": True},
        )
        .build()
    )
    report = audit_zdr_compliance(cas)
    assert report.passed is False
    assert [issue.rule_id for issue in report.issues] == ["ZDR001", "ZDR001"]
    assert "store" in report.issues[0].detail


def test_zdr002_detects_stateful_threads_and_previous_response_id(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "stateful.tape.json")
        .add_openai_chat(
            "chained response",
            reply="ok",
            url="https://api.openai.com/v1/responses",
            extra_request_body={"store": False, "previous_response_id": "resp_abc123"},
        )
        .add_openai_chat(
            "thread endpoint",
            reply="ok",
            url="https://api.openai.com/v1/threads/thr_1/runs",
            extra_request_body={"store": False},
        )
        .build()
    )
    report = audit_zdr_compliance(cas)
    assert report.passed is False
    rule_ids = [issue.rule_id for issue in report.issues]
    assert rule_ids.count("ZDR002") == 2


def test_zdr003_enforces_allowed_hosts_and_sovereign_region(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "residency.tape.json")
        .add_openai_chat(
            "US host call",
            reply="ok",
            url="https://api.openai.com/v1/chat/completions",
            extra_request_body={"store": False},
        )
        .build()
    )
    region_report = audit_zdr_compliance(cas, required_region="eu")
    assert region_report.passed is False
    assert region_report.issues[0].rule_id == "ZDR003"

    host_report = audit_zdr_compliance(cas, allowed_hosts=["*.openai.azure.com"])
    assert host_report.passed is False
    assert host_report.issues[0].rule_id == "ZDR003"

    with pytest.raises(ValueError, match="Unknown required_region"):
        audit_zdr_compliance(cas, required_region="apac")


def test_zdr004_detects_training_opt_in_and_missing_required_headers(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "opt_in.tape.json")
        .add_openai_chat(
            "bad headers",
            reply="ok",
            url="https://eu.api.openai.com/v1/chat/completions",
            extra_request_body={"store": False, "metadata": {"allow_training": True}},
        )
        .build()
    )
    cas.interactions[0].request.headers["x-openai-opt-in"] = "true"
    report = audit_zdr_compliance(
        cas,
        required_headers={"x-data-residency": "eu", "x-org-id": "*"},
    )
    assert report.passed is False
    zdr4 = [issue for issue in report.issues if issue.rule_id == "ZDR004"]
    assert len(zdr4) == 4


def test_tape_session_assert_zdr_compliant(tmp_path: Path) -> None:
    clean_path = tmp_path / "session_clean.tape.json"
    _make_clean_zdr_cassette(clean_path).save()

    with tape(clean_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://my-eu.westeurope.openai.azure.com/openai/deployments/gpt4o/chat/completions",
                headers={"x-zdr-tenant": "eu-bank-1"},
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "store": False,
                },
            )
        session.assert_zdr_compliant(
            allowed_hosts=["*.westeurope.openai.azure.com"],
            required_region="eu",
            required_headers={"x-zdr-tenant": "eu-bank-1"},
        )

    bad_path = tmp_path / "session_bad.tape.json"
    CassetteBuilder(bad_path).add_openai_chat(
        "unsafe",
        reply="ok",
        url="https://api.openai.com/v1/chat/completions",
    ).save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as bad_session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "unsafe"}]},
            )
        with pytest.raises(TapeAssertionError, match="ZDR001"):
            bad_session.assert_zdr_compliant()


def test_zdr_audit_cli_json_markdown_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_path = tmp_path / "cli_clean.tape.json"
    _make_clean_zdr_cassette(clean_path).save()

    rc_ok = cli_main(
        [
            "zdr-audit",
            str(clean_path),
            "--allowed-host",
            "*.westeurope.openai.azure.com",
            "--required-region",
            "eu",
            "--require-header",
            "x-zdr-tenant=eu-bank-1",
            "--json",
        ]
    )
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["issues"] == []

    bad_path = tmp_path / "cli_bad.tape.json"
    CassetteBuilder(bad_path).add_openai_chat(
        "no store flag",
        reply="ok",
        url="https://api.openai.com/v1/chat/completions",
    ).save()
    md_out = tmp_path / "zdr_report.md"
    rc_fail = cli_main(
        [
            "zdr-audit",
            str(bad_path),
            "--markdown",
            "-o",
            str(md_out),
        ]
    )
    assert rc_fail == 1
    assert "ZDR001" in md_out.read_text(encoding="utf-8")

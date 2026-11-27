"""Tests for multi-tenant FinOps cost attribution and CSV/Markdown showback ledger."""

from __future__ import annotations

import csv
import io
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
    build_chargeback_report,
    render_chargeback_csv,
    render_chargeback_markdown,
    render_chargeback_text,
    tape,
)
from rhinotape.cli import main


def test_chargeback_attributes_headers_body_and_cassette_metadata(tmp_path: Path) -> None:
    suite = tmp_path / "tenants"
    suite.mkdir()

    # Header-attributed call with cached input tokens
    cas1_path = suite / "t1.tape.json"
    CassetteBuilder().add_openai_chat(
        "Summarize Q1",
        reply="Done",
        model="gpt-4o",
        input_tokens=10000,
        output_tokens=2000,
        cached_input_tokens=4000,
    ).save(cas1_path)
    cas1 = Cassette.load(cas1_path)
    i1 = cas1.interactions[0]
    cas1.interactions[0] = replace(
        i1,
        request=replace(i1.request, headers={**i1.request.headers, "X-Tenant-Id": "team_alpha"}),
    )
    cas1.save()

    # Request body metadata & cassette metadata
    cas2_path = suite / "t2.tape.json"
    CassetteBuilder(metadata={"team": "team_beta"}).add_openai_chat(
        "Translate",
        reply="Hola",
        model="gpt-4o-mini",
        input_tokens=2000,
        output_tokens=500,
    ).add_openai_chat(
        "Extract",
        reply="{}",
        model="gpt-4o-mini",
        input_tokens=3000,
        output_tokens=500,
        extra_request_body={"metadata": {"tenant_id": "team_gamma"}},
    ).save(cas2_path)

    rep = build_chargeback_report(suite)
    assert rep.passed is True
    assert rep.total_calls == 3
    assert rep.unattributed_cost_usd == 0.0
    by_tenant = {row.tenant: row for row in rep.tenants}
    assert set(by_tenant.keys()) == {"team_alpha", "team_beta", "team_gamma"}
    assert by_tenant["team_alpha"].cache_savings_usd > 0.0
    assert by_tenant["team_alpha"].cost_share_pct > by_tenant["team_beta"].cost_share_pct
    assert "Multi-Tenant FinOps Chargeback:" in render_chargeback_text(rep)


def test_chargeback_budget_breach_and_forbid_unattributed(tmp_path: Path) -> None:
    cas = tmp_path / "unattr.tape.json"
    CassetteBuilder().add_openai_chat(
        "Big call",
        reply="Report",
        model="gpt-4o",
        input_tokens=100_000,
        output_tokens=20_000,
        extra_request_body={"metadata": {"team": "growth"}},
    ).add_openai_chat("Orphan", reply="ok", model="gpt-4o-mini").save(cas)

    rep_budget = build_chargeback_report(cas, budgets={"growth": 0.05})
    assert rep_budget.passed is False
    by_t = {r.tenant: r for r in rep_budget.tenants}
    assert by_t["growth"].budget_exceeded is True
    assert by_t["unattributed"].calls == 1

    rep_strict = build_chargeback_report(cas, forbid_unattributed=True)
    assert rep_strict.passed is False


def test_chargeback_csv_and_markdown_roundtrip(tmp_path: Path) -> None:
    cas = tmp_path / "showback.tape.json"
    CassetteBuilder().add_openai_chat(
        "Hello",
        reply="World",
        model="gpt-4o",
        input_tokens=500,
        output_tokens=100,
        extra_request_body={"user": "org_acme"},
    ).save(cas)

    rep = build_chargeback_report(cas, budgets={"org_acme": 1.0})
    csv_text = render_chargeback_csv(rep)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["tenant"] == "org_acme"
    assert rows[0]["calls"] == "1"
    assert rows[0]["budget_exceeded"] == "false"

    md = render_chargeback_markdown(rep)
    assert "## Multi-Tenant FinOps Chargeback:" in md
    assert "`org_acme`" in md


def test_session_assert_tenant_budgets_pass_and_fail(tmp_path: Path) -> None:
    cas = tmp_path / "sess_chg.tape.json"
    CassetteBuilder().add_openai_chat(
        "Compute",
        reply="Result",
        model="gpt-4o",
        input_tokens=40_000,
        output_tokens=10_000,
        extra_request_body={"metadata": {"tenant_id": "ml_infra"}},
    ).save(cas)

    with tape(cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Compute"}]},
            )
        session.assert_tenant_budgets({"ml_infra": 5.0}, forbid_unattributed=True)
        with pytest.raises(TapeAssertionError, match="ml_infra"):
            session.assert_tenant_budgets({"ml_infra": 0.001})


def test_chargeback_cli_budgets_csv_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "cli_chg.tape.json"
    CassetteBuilder().add_openai_chat(
        "Work",
        reply="Done",
        model="gpt-4o",
        input_tokens=20_000,
        output_tokens=5_000,
        extra_request_body={"metadata": {"tenant_id": "team_a"}},
    ).save(cas)

    out_csv = tmp_path / "ledger.csv"
    rc_fail = main(
        ["chargeback", str(cas), "--budget", "team_a=0.01", "--format", "csv", "-o", str(out_csv)]
    )
    assert rc_fail == 1
    assert "team_a" in out_csv.read_text(encoding="utf-8")

    rc_warn = main(
        [
            "chargeback",
            str(cas),
            "--budget",
            "team_a=0.01",
            "--warn-only",
            "--format",
            "json",
        ]
    )
    assert rc_warn == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    for sym in (
        "ChargebackReport",
        "TenantChargebackRow",
        "build_chargeback_report",
        "render_chargeback_csv",
        "render_chargeback_markdown",
        "render_chargeback_text",
    ):
        assert sym in rhinotape.__all__

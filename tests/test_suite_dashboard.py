"""Tests for offline HTML5 and SVG suite operations dashboard."""

from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    CassetteBuilder,
    build_suite_dashboard_summary,
    render_suite_dashboard_html,
)
from rhinotape.cli import main


def test_dashboard_summary_aggregates_multi_cassette_suite(tmp_path: Path) -> None:
    suite = tmp_path / "suite"
    suite.mkdir()
    CassetteBuilder().add_openai_chat(
        "Hello",
        reply="World",
        model="gpt-4o",
        input_tokens=500,
        output_tokens=100,
        latency_ms=42.0,
    ).save(suite / "ok.tape.json")
    CassetteBuilder().add_anthropic_message(
        "Status?",
        reply="Error",
        model="claude-3-5-sonnet",
        status_code=503,
        latency_ms=120.0,
    ).save(suite / "failing.tape.json")

    summary = build_suite_dashboard_summary(suite)
    assert summary.total_cassettes == 2
    assert summary.total_calls == 2
    assert summary.total_errors == 1
    assert summary.total_cost_usd > 0.0
    assert summary.p95_latency_ms >= 100.0
    assert 0.0 <= summary.readiness_score <= 100.0
    assert summary.calls_by_model["gpt-4o"] == 1
    assert summary.calls_by_model["claude-3-5-sonnet"] == 1
    by_name = {c.name: c for c in summary.cassettes}
    assert by_name["ok.tape.json"].status == "healthy"
    assert by_name["failing.tape.json"].status == "critical"


def test_dashboard_html_is_offline_html5_with_inline_svg(tmp_path: Path) -> None:
    cas = tmp_path / "app.tape.json"
    CassetteBuilder().add_openai_chat(
        "Ping",
        reply="Pong",
        model="gpt-4o-mini",
        input_tokens=200,
        output_tokens=50,
        latency_ms=30.0,
    ).save(cas)

    summary = build_suite_dashboard_summary(cas)
    html_doc = render_suite_dashboard_html(summary)
    assert html_doc.lstrip().startswith("<!DOCTYPE html>")
    assert "<svg" in html_doc
    assert "http://" not in html_doc.lower()
    assert "https://" not in html_doc.lower()
    assert "app.tape.json" in html_doc


def test_dashboard_escapes_xss_in_title_model_and_cassette_names(tmp_path: Path) -> None:
    cas_name = "<img src=x onerror=alert(1)>.tape.json"
    cas = tmp_path / ("xss_cassette.tape.json" if os.name == "nt" else cas_name)
    CassetteBuilder().add_openai_chat(
        "Hi",
        reply="Ok",
        model='gpt-4o"><script>alert(2)</script>',
        latency_ms=25.0,
    ).save(cas)

    summary = build_suite_dashboard_summary(cas)
    if os.name == "nt":
        summary = replace(summary, cassettes=(replace(summary.cassettes[0], name=cas_name),))
    html_doc = render_suite_dashboard_html(
        summary,
        title="<script>alert('title')</script> Suite",
    )
    assert "<script>alert('title')</script>" not in html_doc
    assert "<script>alert(2)</script>" not in html_doc
    assert "<img src=x onerror=alert(1)>" not in html_doc
    assert "&lt;script&gt;alert(&#x27;title&#x27;)&lt;/script&gt;" in html_doc
    assert "&lt;script&gt;alert(2)&lt;/script&gt;" in html_doc
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_doc
    assert not re.search(r"<img\b", html_doc)


def test_dashboard_cli_html_output_and_json_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = tmp_path / "dash.tape.json"
    CassetteBuilder().add_openai_chat("Summarize", reply="Done", latency_ms=35.0).save(cas)

    out_html = tmp_path / "out" / "dashboard.html"
    rc_html = main(["dashboard", str(cas), "-o", str(out_html), "--title", "Release Report"])
    assert rc_html == 0
    written = out_html.read_text(encoding="utf-8")
    assert "Release Report" in written
    assert "<svg" in written

    rc_json = main(["dashboard", str(cas), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_cassettes"] == 1
    assert payload["total_calls"] == 1


def test_dashboard_exports_in_all() -> None:
    for sym in (
        "CassetteDashboardRow",
        "SuiteDashboardSummary",
        "build_suite_dashboard_summary",
        "render_suite_dashboard_html",
    ):
        assert sym in rhinotape.__all__


def test_dashboard_single_pass_load_and_cache_creation_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rhinotape.dashboard as dash_mod
    from rhinotape.cassette import Cassette

    suite = tmp_path / "single_pass"
    suite.mkdir()
    b = CassetteBuilder(suite / "cache_write.tape.json")
    b.add_anthropic_message(
        "Prompt cache write",
        reply="Cached",
        model="claude-sonnet-4",
        input_tokens=100,
        output_tokens=20,
    )
    cas = b.build()
    cas.interactions[0] = replace(
        cas.interactions[0],
        llm=replace(
            cas.interactions[0].llm,
            usage=replace(cas.interactions[0].llm.usage, cache_creation_tokens=10_000),
        ),
    )
    cas.save()

    load_calls = 0
    guardrail_calls = 0
    orig_load = Cassette.load
    orig_scan = dash_mod.scan_guardrails

    def _counting_load(*args: object, **kwargs: object) -> Cassette:
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)  # type: ignore[arg-type]

    def _counting_scan(target: object, **kwargs: object) -> object:
        nonlocal guardrail_calls
        guardrail_calls += 1
        return orig_scan(target, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(dash_mod.Cassette, "load", _counting_load)
    monkeypatch.setattr(dash_mod, "scan_guardrails", _counting_scan)

    summary = build_suite_dashboard_summary(suite)
    assert load_calls == 1
    assert guardrail_calls == 1

    base_only = (100 * 3.0 + 20 * 15.0) / 1_000_000.0
    assert summary.total_cost_usd > base_only

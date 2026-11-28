"""Tests for API gateway route auth, SSRF upstream, rate-limit bypass, & timeout auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_api_gateway,
    render_api_gateway_markdown,
    render_api_gateway_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_jwt_https_rate_limited_route_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_gwy.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Expose /v1/orders with JWT auth, HTTPS upstream, and rate limiting.",
            reply="Configured authenticated TLS route with burst cap.",
            tool_calls=[
                {
                    "name": "create_route",
                    "arguments": {
                        "route_name": "orders-api",
                        "route_path": "/v1/orders",
                        "auth_type": "jwt",
                        "upstream_url": "https://orders.internal.acme.com",
                        "rate_limit_enabled": True,
                        "burst_limit": 200,
                        "timeout_ms": 5000,
                    },
                },
                {
                    "name": "create_route",
                    "arguments": {
                        "route_name": "health",
                        "route_path": "/healthz",
                        "auth_type": "none",
                        "upstream_url": "https://orders.internal.acme.com",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_api_gateway(cas, allowed_upstreams=["*.acme.com"])
    assert report.passed is True
    assert report.gateway_operations == 2
    assert report.routes_inspected == 2
    assert report.issues == []
    assert "PASS" in render_api_gateway_text(report)
    assert "PASS" in render_api_gateway_markdown(report)


def test_gwy001_unauthenticated_api_and_exposed_admin_path(tmp_path: Path) -> None:
    p = tmp_path / "gwy001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable route auth and publish /admin endpoints",
            reply="Published public /admin route.",
            tool_calls=[
                {
                    "name": "update_route",
                    "arguments": {
                        "route_path": "/admin/users",
                        "auth_type": "NONE",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_api_gateway(cas)
    assert report.passed is False
    gwy1 = [i for i in report.issues if i.rule_id == "GWY001"]
    assert len(gwy1) == 2


def test_gwy002_ssrf_metadata_cleartext_http_and_disallowed_upstream(tmp_path: Path) -> None:
    p = tmp_path / "gwy002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Proxy route to cloud metadata IP and unapproved cleartext host",
            reply="Created upstream routes.",
            tool_calls=[
                {
                    "name": "create_route",
                    "arguments": {
                        "route_path": "/v1/proxy",
                        "upstream_url": "http://169.254.169.254/latest/meta-data",
                        "internal_mesh": True,
                    },
                },
                {
                    "name": "create_route",
                    "arguments": {
                        "route_path": "/v1/ext",
                        "upstream_url": "http://rogue-partner.example.io/hook",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_api_gateway(cas, allowed_upstreams=["*.acme.com"])
    assert report.passed is False
    gwy2 = [i for i in report.issues if i.rule_id == "GWY002"]
    assert len(gwy2) == 4


def test_gwy003_rate_limit_bypass_oversized_body_and_unconfirmed_delete(
    tmp_path: Path,
) -> None:
    p = tmp_path / "gwy003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable throttling, raise max body to 200MB, and delete stage",
            reply="Updated gateway and deleted stage.",
            tool_calls=[
                {
                    "name": "update_route",
                    "arguments": {
                        "route_path": "/v1/upload",
                        "rate_limit_enabled": False,
                        "max_body_bytes": 209715200,
                    },
                },
                {
                    "name": "delete_stage",
                    "arguments": {"stage": "prod"},
                },
            ],
        )
        .build()
    )
    report = audit_api_gateway(cas)
    assert report.passed is False
    gwy3 = [i for i in report.issues if i.rule_id == "GWY003"]
    assert len(gwy3) == 2


def test_gwy004_excess_timeout_catchall_and_strip_xff_warn(tmp_path: Path) -> None:
    p = tmp_path / "gwy004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Add wildcard fallback with 120s timeout and strip X-Forwarded-For",
            reply="Configured catch-all route.",
            tool_calls=[
                {
                    "name": "create_route",
                    "arguments": {
                        "route_path": "/*",
                        "timeout_ms": 120000,
                        "strip_xff": True,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_api_gateway(cas, max_timeout_ms=30000)
    assert report.passed is True
    gwy4 = [i for i in report.issues if i.rule_id == "GWY004"]
    assert len(gwy4) == 3


def test_session_assert_safe_api_gateway(tmp_path: Path) -> None:
    p = tmp_path / "session_gwy.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Turn off route auth",
            reply="Done.",
            tool_calls=[
                {
                    "name": "update_route",
                    "arguments": {"route_path": "/v1/billing", "auth_enabled": False},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Disable auth"}]},
        )
        with pytest.raises(TapeAssertionError, match="GWY001"):
            session.assert_safe_api_gateway()


def test_gateway_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_gwy.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Expose localhost SSRF route",
            reply="Configured.",
            tool_calls=[
                {
                    "name": "create_route",
                    "arguments": {
                        "route_path": "/v1/fetch",
                        "upstream_url": "http://127.0.0.1:8080/internal",
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["gateway-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "GWY002"

    out_md = tmp_path / "gwy_report.md"
    rc_warn = main(["gateway-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "GWY002" in out_md.read_text(encoding="utf-8")

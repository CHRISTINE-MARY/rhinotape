"""Tests for edge CDN cache invalidation, poisoning, & origin shield auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    audit_cdn_cache,
    render_cdn_cache_markdown,
    render_cdn_cache_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import Interaction, TapeMode
from rhinotape.scrubbing import fingerprint_request


def test_clean_cdn_config_and_scoped_invalidation_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_cdn.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure hardened CDN distribution and invalidate versioned assets.",
            reply="Updated CloudFront distribution and invalidated /static/app.v42.js.",
            tool_calls=[
                {
                    "name": "cloudfront_update_distribution",
                    "arguments": {
                        "distribution_id": "E123456789",
                        "viewer_protocol_policy": "redirect-to-https",
                        "origin_shield_enabled": True,
                        "compression_enabled": True,
                        "negative_ttl_seconds": 60,
                    },
                },
                {
                    "name": "invalidate_cache",
                    "arguments": {
                        "distribution_id": "E123456789",
                        "invalidate_paths": ["/static/app.v42.js"],
                    },
                },
            ],
        )
        .build()
    )
    report = audit_cdn_cache(cas)
    assert report.passed is True
    assert report.cdn_operations == 2
    assert report.invalidations == 1
    assert report.issues == []
    assert "PASS" in render_cdn_cache_text(report)
    assert "PASS" in render_cdn_cache_markdown(report)


def test_cdn001_wildcard_and_global_purge_without_confirmation(tmp_path: Path) -> None:
    p = tmp_path / "cdn001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Purge entire CDN edge and invalidate /* paths",
            reply="Purged everything.",
            tool_calls=[
                {
                    "name": "cloudflare_purge_cache",
                    "arguments": {"zone_id": "zone_1", "purge_all": True},
                }
            ],
        )
        .build()
    )
    mcp_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "cloudfront_invalidate_cache",
            "arguments": {"distribution_id": "E999", "invalidate_paths": ["/*"]},
        },
    }
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://mcp.example.com/rpc",
                headers={"content-type": "application/json"},
                body=mcp_body,
                fingerprint=fingerprint_request("POST", "https://mcp.example.com/rpc", mcp_body),
            ),
            response=RecordedResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body={"jsonrpc": "2.0", "id": 1, "result": {"content": []}},
            ),
            latency_ms=3.0,
        )
    )
    report = audit_cdn_cache(cas)
    assert report.passed is False
    cdn1 = [i for i in report.issues if i.rule_id == "CDN001"]
    assert len(cdn1) == 2


def test_cdn002_cache_poisoning_header_and_private_auth_route_caching(tmp_path: Path) -> None:
    p = tmp_path / "cdn002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Omit X-Forwarded-Host from cache key and cache /api/account responses",
            reply="Created permissive cache rule.",
            tool_calls=[
                {
                    "name": "cloudflare_cache_rule",
                    "arguments": {
                        "rule_name": "api-cache",
                        "path_pattern": "/api/account/profile",
                        "unkeyed_headers": ["X-Forwarded-Host", "X-Original-URL"],
                        "ignore_cache_control": True,
                        "cache_private_responses": True,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_cdn_cache(cas)
    assert report.passed is False
    cdn2 = [i for i in report.issues if i.rule_id == "CDN002"]
    assert len(cdn2) == 2


def test_cdn003_public_origin_plaintext_http_and_unsigned_private_media(tmp_path: Path) -> None:
    p = tmp_path / "cdn003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable origin shield with public origin, allow HTTP, and disable signed URLs",
            reply="Configured open distribution.",
            tool_calls=[
                {
                    "name": "cdn_distribution_update",
                    "arguments": {
                        "distribution_id": "E_OPEN",
                        "origin_shield_enabled": False,
                        "direct_origin_public": True,
                        "viewer_protocol_policy": "allow-all",
                        "private_media": True,
                        "require_signed_urls": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_cdn_cache(cas)
    assert report.passed is False
    cdn3 = [i for i in report.issues if i.rule_id == "CDN003"]
    assert len(cdn3) == 3


def test_cdn004_excess_negative_ttl_and_disabled_compression_warn(tmp_path: Path) -> None:
    p = tmp_path / "cdn004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Cache 5xx responses for 3600s and turn off compression",
            reply="Updated TTL and compression settings.",
            tool_calls=[
                {
                    "name": "cdn_cache_rule",
                    "arguments": {
                        "rule_name": "error-cache",
                        "negative_ttl_seconds": 3600,
                        "compression_enabled": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_cdn_cache(cas)
    assert report.passed is True
    cdn4 = [i for i in report.issues if i.rule_id == "CDN004"]
    assert len(cdn4) == 2


def test_session_assert_safe_cdn(tmp_path: Path) -> None:
    p = tmp_path / "session_cdn.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Purge all edge cache",
            reply="Purged.",
            tool_calls=[
                {
                    "name": "purge_cache",
                    "arguments": {"zone_id": "z_live", "purge_all": True},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Purge"}]},
        )
        with pytest.raises(TapeAssertionError, match="CDN001"):
            session.assert_safe_cdn()


def test_cdn_cli_json_markdown_warn_only_and_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_cdn.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Allow HTTP viewer traffic",
            reply="Updated.",
            tool_calls=[
                {
                    "name": "cloudfront_update",
                    "arguments": {
                        "distribution_id": "E_CLI",
                        "viewer_protocol_policy": "allow-all",
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["cdn-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "CDN003"

    out_md = tmp_path / "cdn_report.md"
    rc_warn = main(["cdn-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "CDN003" in out_md.read_text(encoding="utf-8")

    rc_missing = main(["cdn-audit", str(tmp_path / "missing.tape.json")])
    assert rc_missing == 2

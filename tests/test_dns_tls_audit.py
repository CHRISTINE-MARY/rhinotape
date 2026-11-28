"""Tests for DNS record safety, subdomain takeover, TLS posture, and SPF/TTL auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_dns_and_tls,
    render_dns_tls_markdown,
    render_dns_tls_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_dns_and_tls_mutation_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_dns.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Add verified TLS 1.3 edge CNAME and hardened SPF TXT record.",
            reply="Created proxied A record, strict SSL mode, and SPF record.",
            tool_calls=[
                {
                    "name": "cloudflare_dns_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "app.acme.com",
                        "type": "A",
                        "content": "203.0.113.10",
                        "proxied": True,
                        "ttl": 300,
                    },
                },
                {
                    "name": "cloudflare_ssl_setting",
                    "arguments": {
                        "zone": "acme.com",
                        "ssl_mode": "strict",
                        "min_tls_version": "1.3",
                        "hsts": True,
                        "dnssec": True,
                    },
                },
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "acme.com",
                        "type": "TXT",
                        "value": "v=spf1 include:_spf.acme.com -all",
                        "ttl": 3600,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas, allowed_zones=["acme.com"], require_dnssec=True)
    assert report.passed is True
    assert report.dns_operations == 2
    assert report.tls_operations == 1
    assert report.issues == []
    assert "PASS" in render_dns_tls_text(report)
    assert "PASS" in render_dns_tls_markdown(report)


def test_dns001_cname_takeover_and_unconfirmed_mx_ns_soa(tmp_path: Path) -> None:
    p = tmp_path / "dns001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Point docs CNAME and alter NS/MX records.",
            reply="Updated DNS records.",
            tool_calls=[
                {
                    "name": "dns_record_upsert",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "docs.acme.com",
                        "type": "CNAME",
                        "target": "old-docs-bucket.s3-website-us-east-1.amazonaws.com",
                        "ttl": 300,
                    },
                },
                {
                    "name": "route53_change_resource_record_sets",
                    "arguments": {
                        "zone": "acme.com",
                        "changes": [
                            {
                                "action": "DELETE",
                                "resource_record_set": {
                                    "name": "acme.com",
                                    "type": "MX",
                                    "ttl": 300,
                                },
                            }
                        ],
                    },
                },
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas)
    assert report.passed is False
    dns1 = [i for i in report.issues if i.rule_id == "DNS001"]
    assert len(dns1) == 2


def test_dns002_private_ip_rebinding_and_wildcard_record(tmp_path: Path) -> None:
    p = tmp_path / "dns002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Bind wildcard and private IP",
            reply="Created records.",
            tool_calls=[
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "*.acme.com",
                        "type": "A",
                        "content": "10.0.4.25",
                        "ttl": 120,
                    },
                },
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "meta.acme.com",
                        "type": "A",
                        "content": "169.254.169.254",
                        "ttl": 60,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas)
    assert report.passed is False
    dns2 = [i for i in report.issues if i.rule_id == "DNS002"]
    assert len(dns2) == 3


def test_dns003_tls_downgrade_hsts_disable_and_unproxied_origin(tmp_path: Path) -> None:
    p = tmp_path / "dns003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Downgrade SSL and disable origin proxy",
            reply="Disabled strict SSL and proxy.",
            tool_calls=[
                {
                    "name": "cloudflare_ssl_update",
                    "arguments": {
                        "zone": "acme.com",
                        "ssl_mode": "flexible",
                        "min_tls_version": "1.0",
                        "hsts": False,
                        "dnssec": False,
                    },
                },
                {
                    "name": "cloudflare_dns_update",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "api.acme.com",
                        "type": "A",
                        "content": "203.0.113.42",
                        "proxied": False,
                        "ttl": 300,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas)
    assert report.passed is False
    dns3 = [i for i in report.issues if i.rule_id == "DNS003"]
    assert len(dns3) >= 4


def test_dns004_permissive_spf_dmarc_none_and_extreme_ttl_warn(tmp_path: Path) -> None:
    p = tmp_path / "dns004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure loose SPF and extreme TTL",
            reply="Applied TXT records.",
            tool_calls=[
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "acme.com",
                        "type": "TXT",
                        "content": "v=spf1 include:mail.example +all",
                        "ttl": 5,
                    },
                },
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "_dmarc.acme.com",
                        "type": "TXT",
                        "content": "v=DMARC1; p=none;",
                        "ttl": 604800,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas)
    assert report.passed is True
    dns4 = [i for i in report.issues if i.rule_id == "DNS004"]
    assert len(dns4) == 4


def test_zone_delete_and_outside_allowed_zones_blocked(tmp_path: Path) -> None:
    p = tmp_path / "zone_scope.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Delete unauthorized zone",
            reply="Removed zone.",
            tool_calls=[
                {
                    "name": "cloudflare_delete_zone",
                    "arguments": {"zone": "partner.org"},
                }
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas, allowed_zones=["acme.com"])
    assert report.passed is False
    dns1 = [i for i in report.issues if i.rule_id == "DNS001"]
    assert len(dns1) == 2


def test_session_assert_safe_dns_and_tls(tmp_path: Path) -> None:
    p = tmp_path / "session_dns.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable TLS",
            reply="Done",
            tool_calls=[
                {
                    "name": "cloudflare_ssl_update",
                    "arguments": {"zone": "acme.com", "ssl_mode": "off"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Disable TLS"}]},
        )
        with pytest.raises(TapeAssertionError, match="DNS003"):
            session.assert_safe_dns_and_tls()


def test_dns_tls_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_dns.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Point CNAME to unverified GitHub Pages",
            reply="Configured.",
            tool_calls=[
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "blog.acme.com",
                        "type": "CNAME",
                        "target": "acme-blog.github.io",
                        "ttl": 300,
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["dns-tls-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "DNS001"

    out_md = tmp_path / "dns_report.md"
    rc_warn = main(["dns-tls-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "DNS001" in out_md.read_text(encoding="utf-8")


def test_verified_cname_internal_ip_and_cloudflare_auto_ttl_pass(tmp_path: Path) -> None:
    p = tmp_path / "verified_dns.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure verified SaaS CNAME and internal DNS record",
            reply="Done",
            tool_calls=[
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "acme.com",
                        "name": "status.acme.com",
                        "type": "CNAME",
                        "target": "acme-status.vercel.app",
                        "verified_target": True,
                        "proxied": True,
                        "ttl": 1,
                    },
                },
                {
                    "name": "dns_record_create",
                    "arguments": {
                        "zone": "corp.internal",
                        "name": "db.corp.internal",
                        "type": "A",
                        "content": "10.20.30.40",
                        "internal": True,
                        "ttl": 60,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_dns_and_tls(cas)
    assert report.passed is True
    assert report.issues == []

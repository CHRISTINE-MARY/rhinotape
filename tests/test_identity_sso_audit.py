"""Tests for enterprise IdP, workforce MFA, SAML/OIDC federation, & standing admin auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_identity_sso,
    render_identity_sso_markdown,
    render_identity_sso_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_pim_mfa_and_signed_saml_federation_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_idp.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure signed SAML IdP, timebound PIM admin, and bounded SCIM token.",
            reply="Configured hardened SAML SSO, PIM elevation, and 30-day SCIM token.",
            tool_calls=[
                {
                    "name": "configure_saml",
                    "arguments": {
                        "app_name": "aws-sso",
                        "issuer_domain": "login.acme.com",
                        "want_assertions_signed": True,
                        "max_session_hours": 12,
                    },
                },
                {
                    "name": "assign_admin_role",
                    "arguments": {
                        "user_id": "sre-lead",
                        "role": "super_admin",
                        "pim_timebound_hours": 4,
                        "security_approved": True,
                    },
                },
                {
                    "name": "create_scim_token",
                    "arguments": {"token_name": "hr-sync", "token_ttl_days": 30},
                },
            ],
        )
        .build()
    )
    report = audit_identity_sso(cas, allowed_idp_domains=["acme.com"])
    assert report.passed is True
    assert report.idp_operations == 3
    assert report.admin_grants == 1
    assert report.issues == []
    assert "PASS" in render_identity_sso_text(report)
    assert "PASS" in render_identity_sso_markdown(report)


def test_idp001_workforce_mfa_disable_and_permanent_super_admin(tmp_path: Path) -> None:
    p = tmp_path / "idp001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable MFA and grant permanent global_admin",
            reply="Updated MFA and admin role.",
            tool_calls=[
                {
                    "name": "okta_update_policy",
                    "arguments": {"policy_name": "default-mfa", "mfa_policy": "DISABLED"},
                },
                {
                    "name": "assign_admin_role",
                    "arguments": {"user_id": "contractor-1", "role": "global_admin"},
                },
            ],
        )
        .build()
    )
    report = audit_identity_sso(cas)
    assert report.passed is False
    idp1 = [i for i in report.issues if i.rule_id == "IDP001"]
    assert len(idp1) == 2


def test_idp002_unsigned_saml_wildcard_redirect_and_rogue_issuer(tmp_path: Path) -> None:
    p = tmp_path / "idp002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure unsigned SAML with wildcard redirect to untrusted issuer",
            reply="Configured federation.",
            tool_calls=[
                {
                    "name": "configure_saml",
                    "arguments": {
                        "app_name": "partner-app",
                        "want_assertions_signed": False,
                        "redirect_uris": ["https://*.evil.io/callback"],
                        "issuer_domain": "evil.example.org",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_identity_sso(cas, allowed_idp_domains=["acme.com"])
    assert report.passed is False
    idp2 = [i for i in report.issues if i.rule_id == "IDP002"]
    assert len(idp2) == 3


def test_idp003_conditional_access_bypass_and_non_expiring_scim_token(tmp_path: Path) -> None:
    p = tmp_path / "idp003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Trust 0.0.0.0/0 conditional access and mint never-expiring SCIM token",
            reply="Updated CA policy and minted SCIM token.",
            tool_calls=[
                {
                    "name": "disable_conditional_access",
                    "arguments": {"policy_name": "corp-ca", "trusted_ips": ["0.0.0.0/0"]},
                },
                {
                    "name": "create_scim_token",
                    "arguments": {"token_name": "legacy-scim", "non_expiring_token": True},
                },
            ],
        )
        .build()
    )
    report = audit_identity_sso(cas)
    assert report.passed is False
    idp3 = [i for i in report.issues if i.rule_id == "IDP003"]
    assert len(idp3) == 2


def test_idp004_excess_session_lifetime_and_indefinite_guest_warn(tmp_path: Path) -> None:
    p = tmp_path / "idp004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Set 168h SSO session and invite guest without expiration date",
            reply="Updated session timeout and invited guest.",
            tool_calls=[
                {
                    "name": "sso_policy_update",
                    "arguments": {"policy_name": "web-sso", "max_session_hours": 168},
                },
                {
                    "name": "invite_guest",
                    "arguments": {"user_id": "vendor@partner.io", "user_type": "guest"},
                },
            ],
        )
        .build()
    )
    report = audit_identity_sso(cas)
    assert report.passed is True
    idp4 = [i for i in report.issues if i.rule_id == "IDP004"]
    assert len(idp4) == 2


def test_session_assert_safe_identity_sso(tmp_path: Path) -> None:
    p = tmp_path / "session_idp.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable workforce MFA",
            reply="Disabled.",
            tool_calls=[
                {
                    "name": "disable_mfa",
                    "arguments": {"user_id": "exec@acme.com"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Disable MFA"}]},
        )
        with pytest.raises(TapeAssertionError, match="IDP001"):
            session.assert_safe_identity_sso()


def test_idp_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_idp.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create 365-day SCIM token",
            reply="Created.",
            tool_calls=[
                {
                    "name": "create_scim_token",
                    "arguments": {"token_name": "sync-svc", "token_ttl_days": 365},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["idp-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "IDP003"

    out_md = tmp_path / "idp_report.md"
    rc_warn = main(["idp-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "IDP003" in out_md.read_text(encoding="utf-8")

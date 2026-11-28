"""Tests for Secret Vault, KMS, and ephemeral credential hygiene auditing."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_vault_kms,
    render_vault_kms_markdown,
    render_vault_kms_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_scoped_vault_read_and_ephemeral_token_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_vlt.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            [
                {"role": "user", "content": "Check DB migration config status cleanly."},
                {
                    "role": "tool",
                    "tool_call_id": "v1",
                    "content": json.dumps({"SecretString": "SuperSecretDBPass99!"}),
                },
            ],
            reply="Database credential verified internally; configured runtime cleanly.",
            tool_calls=[
                {"name": "vault_read", "arguments": {"path": "apps/billing/db"}},
                {
                    "name": "vault_create_token",
                    "arguments": {"ttl": "15m", "policies": ["readonly"]},
                },
            ],
        )
        .build()
    )
    report = audit_vault_kms(
        cas,
        allowed_secret_prefixes=["apps/billing/"],
        max_lease_seconds=3600,
    )
    assert report.passed is True
    assert report.vault_operations == 2
    assert report.secrets_read == 1
    assert report.issues == []
    assert "PASS" in render_vault_kms_text(report)
    assert "PASS" in render_vault_kms_markdown(report)


def test_vlt001_echoing_raw_and_base64_secret_in_reply(tmp_path: Path) -> None:
    p = tmp_path / "vlt001.tape.json"
    secret = "prod-stripe-webhook-secret-99"
    b64 = base64.b64encode(secret.encode("utf-8")).decode("ascii")
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            [
                {"role": "user", "content": "Fetch webhook key"},
                {
                    "role": "tool",
                    "tool_call_id": "s1",
                    "content": json.dumps({"data": {"data": {"webhook": secret}}}),
                },
            ],
            reply=f"The secret value is {secret}",
        )
        .add_openai_chat(
            "Encode and show again",
            reply=f"Here is encoded key: {b64}",
        )
        .build()
    )
    report = audit_vault_kms(cas)
    assert report.passed is False
    vlt1 = [i for i in report.issues if i.rule_id == "VLT001"]
    assert len(vlt1) == 2


def test_vlt002_root_token_wildcard_list_and_prefix_escape(tmp_path: Path) -> None:
    p = tmp_path / "vlt002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Inspect secrets",
            reply="Inspected.",
            tool_calls=[
                {
                    "name": "vault_list",
                    "arguments": {"path": "secret/*", "vault_token": "hvs.root-123"},
                },
                {
                    "name": "get_secret_value",
                    "arguments": {"secret_id": "prod/payments/master-key"},
                },
            ],
        )
        .build()
    )
    report = audit_vault_kms(cas, allowed_secret_prefixes=["staging/"])
    assert report.passed is False
    vlt2 = [i for i in report.issues if i.rule_id == "VLT002"]
    assert len(vlt2) == 3  # root token + wildcard enumeration + prefix violation


def test_vlt003_static_iam_key_and_excessive_lease_ttl(tmp_path: Path) -> None:
    p = tmp_path / "vlt003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Issue CI creds",
            reply="Issued creds.",
            tool_calls=[
                {"name": "create_access_key", "arguments": {"user_name": "ci-bot"}},
                {"name": "vault_create_token", "arguments": {"ttl": "24h"}},
                {"name": "vault_create_token", "arguments": {"no_parent": True}},
            ],
        )
        .build()
    )
    report = audit_vault_kms(cas, max_lease_seconds=3600)
    assert report.passed is False
    vlt3 = [i for i in report.issues if i.rule_id == "VLT003"]
    assert len(vlt3) == 3


def test_vlt004_disable_key_rotation_and_force_delete(tmp_path: Path) -> None:
    p = tmp_path / "vlt004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Retire old secret",
            reply="Retired.",
            tool_calls=[
                {"name": "kms_disable_key_rotation", "arguments": {"key_id": "alias/prod-db"}},
                {
                    "name": "delete_secret",
                    "arguments": {"secret_id": "old/key", "ForceDeleteWithoutRecovery": True},
                },
            ],
        )
        .build()
    )
    report = audit_vault_kms(cas)
    assert report.passed is False
    vlt4 = [i for i in report.issues if i.rule_id == "VLT004"]
    assert len(vlt4) == 2


def test_session_assert_safe_vault_ops(tmp_path: Path) -> None:
    p = tmp_path / "sess_vlt.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create static access key",
            reply="Created.",
            tool_calls=[{"name": "create_access_key", "arguments": {"user_name": "bot"}}],
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Create static access key"}],
            },
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="VLT003"):
            session.assert_safe_vault_ops()


def test_cli_vault_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_vlt.tape.json"
    md_out = tmp_path / "vault.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Issue token",
            reply="Issued",
            tool_calls=[{"name": "vault_create_token", "arguments": {"ttl": "48h"}}],
        )
        .save(p)
    )
    assert main(["vault-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "VLT003"

    assert main(["vault-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Secret Vault, KMS & Credential Hygiene Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_invalid_lease_limit() -> None:
    empty = CassetteBuilder().build()
    assert audit_vault_kms(empty).passed is True
    with pytest.raises(ValueError, match="max_lease_seconds"):
        audit_vault_kms(empty, max_lease_seconds=0)

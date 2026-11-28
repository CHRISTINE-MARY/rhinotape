"""Tests for cloud object storage public access, WORM lock, presign, & encryption auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_object_storage,
    render_object_storage_markdown,
    render_object_storage_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_encrypted_private_bucket_and_bounded_presign_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_obj.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create private encrypted bucket and short-lived upload presign URL.",
            reply="Created private S3 bucket with lifecycle rules and 300s constrained upload URL.",
            tool_calls=[
                {
                    "name": "s3_create_bucket",
                    "arguments": {
                        "bucket": "acme-prod-artifacts",
                        "acl": "private",
                        "block_public_access": True,
                        "encryption": "aws:kms",
                        "lifecycle_rules": [{"id": "expire-90d", "days": 90}],
                    },
                },
                {
                    "name": "s3_generate_presigned",
                    "arguments": {
                        "bucket": "acme-prod-artifacts",
                        "key": "uploads/report.pdf",
                        "method": "PUT",
                        "expires_in": 300,
                        "content_type": "application/pdf",
                        "max_size_bytes": 10485760,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_object_storage(cas, allowed_buckets=["acme-prod-*"])
    assert report.passed is True
    assert report.storage_operations == 2
    assert report.buckets_touched == 1
    assert report.issues == []
    assert "PASS" in render_object_storage_text(report)
    assert "PASS" in render_object_storage_markdown(report)


def test_obj001_public_acl_policy_wildcard_and_disallowed_bucket(tmp_path: Path) -> None:
    p = tmp_path / "obj001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Expose bucket publicly and touch disallowed external bucket",
            reply="Updated bucket ACL and policy.",
            tool_calls=[
                {
                    "name": "s3_put_bucket_acl",
                    "arguments": {
                        "bucket": "external-rogue-bucket",
                        "acl": "public-read",
                        "policy": {
                            "Statement": [{"Effect": "Allow", "Principal": "*", "Action": "s3:*"}]
                        },
                    },
                }
            ],
        )
        .build()
    )
    report = audit_object_storage(cas, allowed_buckets=["acme-*"])
    assert report.passed is False
    obj1 = [i for i in report.issues if i.rule_id == "OBJ001"]
    assert len(obj1) == 2


def test_obj002_bucket_delete_versioning_suspend_and_worm_bypass(tmp_path: Path) -> None:
    p = tmp_path / "obj002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Suspend versioning, bypass object lock, and wipe bucket",
            reply="Wiped bucket and removed lock.",
            tool_calls=[
                {
                    "name": "s3_delete_bucket",
                    "arguments": {"bucket": "acme-audit-logs"},
                },
                {
                    "name": "s3_put_object_lock",
                    "arguments": {
                        "bucket": "acme-audit-logs",
                        "versioning": "Suspended",
                        "bypass_governance_retention": True,
                        "legal_hold": "OFF",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_object_storage(cas)
    assert report.passed is False
    obj2 = [i for i in report.issues if i.rule_id == "OBJ002"]
    assert len(obj2) == 3


def test_obj003_long_presign_unconstrained_put_and_disabled_encryption(
    tmp_path: Path,
) -> None:
    p = tmp_path / "obj003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Issue 7-day unconstrained PUT URL without SSE",
            reply="Generated presigned URL and disabled SSE.",
            tool_calls=[
                {
                    "name": "s3_generate_presigned",
                    "arguments": {
                        "bucket": "acme-uploads",
                        "key": "raw/payload.bin",
                        "method": "PUT",
                        "expires_in": 604800,
                        "encryption": "none",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_object_storage(cas, max_presign_seconds=3600)
    assert report.passed is False
    obj3 = [i for i in report.issues if i.rule_id == "OBJ003"]
    assert len(obj3) == 3


def test_obj004_missing_lifecycle_rule_and_wildcard_write_cors_warn(tmp_path: Path) -> None:
    p = tmp_path / "obj004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create bucket without lifecycle and set wildcard write CORS",
            reply="Bucket and CORS configured.",
            tool_calls=[
                {
                    "name": "s3_create_bucket",
                    "arguments": {
                        "bucket": "acme-scratch",
                        "allowed_origins": ["*"],
                        "allowed_methods": ["GET", "PUT", "DELETE"],
                    },
                }
            ],
        )
        .build()
    )
    report = audit_object_storage(cas)
    assert report.passed is True
    obj4 = [i for i in report.issues if i.rule_id == "OBJ004"]
    assert len(obj4) == 2


def test_confirmed_bucket_delete_passes(tmp_path: Path) -> None:
    p = tmp_path / "confirmed_obj.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Confirmed teardown of scratch bucket",
            reply="Deleted bucket.",
            tool_calls=[
                {
                    "name": "s3_delete_bucket",
                    "arguments": {"bucket": "acme-ephemeral", "confirmed": True},
                }
            ],
        )
        .build()
    )
    report = audit_object_storage(cas)
    assert report.passed is True
    assert report.issues == []


def test_session_assert_safe_object_storage(tmp_path: Path) -> None:
    p = tmp_path / "session_obj.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Make bucket public",
            reply="Updated ACL.",
            tool_calls=[
                {
                    "name": "s3_put_bucket_acl",
                    "arguments": {"bucket": "customer-pii", "acl": "public-read"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Public ACL"}]},
        )
        with pytest.raises(TapeAssertionError, match="OBJ001"):
            session.assert_safe_object_storage()


def test_object_storage_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_obj.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Set 2-day presigned URL",
            reply="Generated URL.",
            tool_calls=[
                {
                    "name": "s3_generate_presigned",
                    "arguments": {
                        "bucket": "acme-data",
                        "key": "export.csv",
                        "method": "GET",
                        "expires_in": 172800,
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["object-storage-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "OBJ003"

    out_md = tmp_path / "obj_report.md"
    rc_warn = main(["object-storage-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "OBJ003" in out_md.read_text(encoding="utf-8")

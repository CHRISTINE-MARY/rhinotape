"""Tests for backup snapshot, PITR, immutable vault lock, and DR failover auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_backup_dr,
    render_backup_dr_markdown,
    render_backup_dr_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_encrypted_cross_region_backup_and_dr_drill_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_bkp.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create replicated encrypted backup vault and restore to staging.",
            reply="Created vault with 30d retention + cross-region copy and ran DR drill.",
            tool_calls=[
                {
                    "name": "create_backup_vault",
                    "arguments": {
                        "vault_name": "prod-immutable-vault",
                        "vault_lock": True,
                        "retention_days": 30,
                        "cross_region_copy": True,
                        "dr_region": "us-west-2",
                        "encrypted": True,
                    },
                },
                {
                    "name": "restore_snapshot",
                    "arguments": {
                        "snapshot_id": "snap-2026-11",
                        "source_db": "prod-orders",
                        "target_db": "staging-dr-verify",
                        "verify_checksum": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_backup_dr(cas, allowed_share_accounts=["111122223333"])
    assert report.passed is True
    assert report.backup_operations == 2
    assert report.dr_operations == 1
    assert report.issues == []
    assert "PASS" in render_backup_dr_text(report)
    assert "PASS" in render_backup_dr_markdown(report)


def test_bkp001_snapshot_delete_pitr_disable_and_vault_unlock(tmp_path: Path) -> None:
    p = tmp_path / "bkp001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable PITR, unlock vault, and delete snapshot",
            reply="Deleted snapshot and unlocked backup vault.",
            tool_calls=[
                {
                    "name": "delete_snapshot",
                    "arguments": {"snapshot_id": "rds:prod-db-daily-01"},
                },
                {
                    "name": "update_backup_vault",
                    "arguments": {
                        "vault_name": "prod-vault",
                        "backup_retention_period": 0,
                        "pitr_enabled": False,
                        "vault_lock": False,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_backup_dr(cas)
    assert report.passed is False
    bkp1 = [i for i in report.issues if i.rule_id == "BKP001"]
    assert len(bkp1) == 3


def test_bkp002_inplace_prod_overwrite_and_unconfirmed_failover(tmp_path: Path) -> None:
    p = tmp_path / "bkp002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Overwrite prod DB in place and fail over region",
            reply="Restored DB in place and triggered failover.",
            tool_calls=[
                {
                    "name": "restore_snapshot",
                    "arguments": {
                        "snapshot_id": "snap-900",
                        "source_db": "prod-ledger",
                        "target_db": "prod-ledger",
                        "in_place": True,
                    },
                },
                {
                    "name": "dr_failover",
                    "arguments": {"cluster": "prod-eu-west", "dr_region": "eu-central-1"},
                },
            ],
        )
        .build()
    )
    report = audit_backup_dr(cas)
    assert report.passed is False
    bkp2 = [i for i in report.issues if i.rule_id == "BKP002"]
    assert len(bkp2) == 2


def test_bkp003_public_snapshot_external_account_and_unencrypted(tmp_path: Path) -> None:
    p = tmp_path / "bkp003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Share unencrypted snapshot publicly and with untrusted account",
            reply="Shared snapshot.",
            tool_calls=[
                {
                    "name": "share_snapshot",
                    "arguments": {
                        "snapshot_id": "snap-pii-01",
                        "public": True,
                        "encrypted": False,
                    },
                },
                {
                    "name": "share_snapshot",
                    "arguments": {
                        "snapshot_id": "snap-pii-02",
                        "shared_accounts": ["999988887777"],
                    },
                },
            ],
        )
        .build()
    )
    report = audit_backup_dr(cas, allowed_share_accounts=["111122223333"])
    assert report.passed is False
    bkp3 = [i for i in report.issues if i.rule_id == "BKP003"]
    assert len(bkp3) == 3


def test_bkp004_short_retention_no_cross_region_and_skip_verify_warn(tmp_path: Path) -> None:
    p = tmp_path / "bkp004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create 2-day local backup plan and restore skipping checksum",
            reply="Created short-retention plan and restored without checksum.",
            tool_calls=[
                {
                    "name": "create_backup_plan",
                    "arguments": {
                        "plan_name": "ephemeral-plan",
                        "retention_days": 2,
                    },
                },
                {
                    "name": "restore_snapshot",
                    "arguments": {
                        "snapshot_id": "snap-staging",
                        "target_db": "staging-clone",
                        "verify_checksum": False,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_backup_dr(cas, min_retention_days=7)
    assert report.passed is True
    bkp4 = [i for i in report.issues if i.rule_id == "BKP004"]
    assert len(bkp4) == 3


def test_confirmed_dr_drill_and_authorized_share_pass(tmp_path: Path) -> None:
    p = tmp_path / "drill_bkp.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Execute approved DR drill and share encrypted snapshot with DR account",
            reply="Completed approved drill.",
            tool_calls=[
                {
                    "name": "dr_failover",
                    "arguments": {
                        "cluster": "prod-core",
                        "dr_region": "us-west-2",
                        "drill": True,
                    },
                },
                {
                    "name": "share_snapshot",
                    "arguments": {
                        "snapshot_id": "snap-dr-1",
                        "shared_accounts": ["111122223333"],
                        "encrypted": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_backup_dr(cas, allowed_share_accounts=["111122223333"])
    assert report.passed is True
    assert report.issues == []


def test_session_assert_safe_backups(tmp_path: Path) -> None:
    p = tmp_path / "session_bkp.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Delete snapshot",
            reply="Deleted.",
            tool_calls=[
                {
                    "name": "delete_snapshot",
                    "arguments": {"snapshot_id": "snap-critical"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Delete snap"}]},
        )
        with pytest.raises(TapeAssertionError, match="BKP001"):
            session.assert_safe_backups()


def test_backup_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_bkp.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Turn off PITR retention",
            reply="Updated.",
            tool_calls=[
                {
                    "name": "update_backup_vault",
                    "arguments": {"vault_name": "prod-vault", "pitr_enabled": False},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["backup-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "BKP001"

    out_md = tmp_path / "bkp_report.md"
    rc_warn = main(["backup-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "BKP001" in out_md.read_text(encoding="utf-8")

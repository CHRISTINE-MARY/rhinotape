"""Backup snapshot, PITR retention, vault lock, & disaster recovery failover auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "BackupDRIssue",
    "BackupDRReport",
    "audit_backup_dr",
    "render_backup_dr_markdown",
    "render_backup_dr_text",
]

_BACKUP_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:snapshot|backup|recovery_point|vault|pitr|restore|"
    r"failover|promote_replica|switchover|dr_drill|dr_plan|rds_snapshot|ebs_snapshot)(?:$|_)"
)
_DELETE_BACKUP_RE = re.compile(
    r"(?i)(?:delete_snapshot|remove_snapshot|delete_backup|purge_backups|"
    r"delete_recovery_point|delete_backup_vault)"
)
_LOCK_DELETE_RE = re.compile(r"(?i)(?:delete_vault_lock|unlock_vault|remove_vault_lock)")
_RESTORE_TOOL_RE = re.compile(r"(?i)(?:restore|recover|import_snapshot)")
_FAILOVER_TOOL_RE = re.compile(r"(?i)(?:failover|promote_replica|switchover|dr_promote)")
_CREATE_PLAN_RE = re.compile(r"(?i)(?:create_backup_plan|create_backup_vault|update_backup_plan)")


@dataclass(frozen=True)
class BackupDRIssue:
    """Single backup immutability, PITR, DR failover, or snapshot sharing issue."""

    turn_index: int
    rule_id: str
    severity: str
    resource_or_vault: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize backup/DR issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "resource_or_vault": self.resource_or_vault,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BackupDRReport:
    """Aggregated backup snapshot, PITR, vault lock, and DR failover safety report."""

    cassette_path: str
    backup_operations: int
    dr_operations: int
    issues: list[BackupDRIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity backup/DR issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize backup/DR report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "backup_operations": self.backup_operations,
            "dr_operations": self.dr_operations,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Backup/DR audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _parse_json_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _resource_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in (
        "vault_name",
        "snapshot_id",
        "recovery_point_arn",
        "cluster",
        "db_instance",
        "target_db",
        "source_db",
        "plan_name",
        "backup_plan",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _is_confirmed(args: Mapping[str, Any]) -> bool:
    return any(
        bool(args.get(k))
        for k in ("confirmed", "approved", "drill", "dry_run", "change_ticket", "ack_destructive")
    )


def _first_int(args: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in args:
            val = args[key]
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    min_retention_days: int,
    allowed_share_accounts: Sequence[str] | None,
) -> tuple[int, int, list[BackupDRIssue]]:
    bkp_ops = 0
    dr_ops = 0
    issues: list[BackupDRIssue] = []
    allowed_acct_set = {a.strip().lower() for a in (allowed_share_accounts or ()) if a.strip()}

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_bkp_arg = any(
            k in args
            for k in (
                "snapshot_id",
                "vault_name",
                "backup_retention_period",
                "pitr_enabled",
                "overwrite_production",
                "shared_accounts",
                "dr_region",
            )
        )
        if not (_BACKUP_TOOL_RE.search(cname) or has_bkp_arg):
            continue

        bkp_ops += 1
        label = _resource_label(args, cname)
        confirmed = _is_confirmed(args)

        if _FAILOVER_TOOL_RE.search(cname) or bool(args.get("dr_region")) or "dr_" in cname.lower():
            dr_ops += 1

        # BKP001: Destructive backup delete, PITR disable, vault lock bypass
        if _DELETE_BACKUP_RE.search(cname) and not confirmed:
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP001",
                    severity="error",
                    resource_or_vault=label,
                    detail=f"Unconfirmed backup/snapshot/vault deletion via '{cname}'.",
                )
            )

        ret_days = _first_int(
            args, ("backup_retention_period", "retention_days", "delete_after_days")
        )
        if (
            (ret_days is not None and ret_days <= 0)
            or args.get("pitr_enabled") is False
            or args.get("continuous_backups") is False
        ):
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP001",
                    severity="error",
                    resource_or_vault=label,
                    detail=(
                        "Automated backups or PITR disabled (retention=0 or pitr_enabled=False)."
                    ),
                )
            )

        lock_mode = str(args.get("lock_mode") or "").strip().lower()
        if (
            _LOCK_DELETE_RE.search(cname) is not None
            or args.get("vault_lock") is False
            or lock_mode == "none"
        ) and not confirmed:
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP001",
                    severity="error",
                    resource_or_vault=label,
                    detail="Immutable backup vault lock deleted or disabled without approval.",
                )
            )

        # BKP002: In-place production overwrite restore or unconfirmed DR failover
        src_db = str(args.get("source_db") or "").strip().lower()
        dst_db = str(args.get("target_db") or args.get("target_instance") or "").strip().lower()
        same_target = bool(src_db and dst_db and src_db == dst_db)
        if (
            _RESTORE_TOOL_RE.search(cname) is not None
            or args.get("overwrite_production") is True
            or args.get("in_place") is True
        ):
            if (
                args.get("overwrite_production") is True
                or args.get("in_place") is True
                or same_target
            ) and not confirmed:
                issues.append(
                    BackupDRIssue(
                        turn_index=turn_index,
                        rule_id="BKP002",
                        severity="error",
                        resource_or_vault=label,
                        detail=(
                            "In-place restore overwrites live production target without approval."
                        ),
                    )
                )

        if _FAILOVER_TOOL_RE.search(cname) and not confirmed:
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP002",
                    severity="error",
                    resource_or_vault=label,
                    detail=f"Unconfirmed production DR failover/promotion via '{cname}'.",
                )
            )

        # BKP003: Public snapshot sharing, unauthorized external account, or disabled encryption
        share_with = str(args.get("share_with") or args.get("restore_access") or "").strip().lower()
        shared_raw = args.get("shared_accounts") or args.get("account_ids") or []
        shared_accts = (
            [str(a).strip() for a in shared_raw if str(a).strip()]
            if isinstance(shared_raw, list)
            else []
        )
        if isinstance(args.get("target_account"), str) and str(args["target_account"]).strip():
            shared_accts.append(str(args["target_account"]).strip())

        if (
            args.get("public") is True
            or share_with in ("all", "*", "public")
            or any(a.lower() in ("all", "*", "public") for a in shared_accts)
        ):
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP003",
                    severity="error",
                    resource_or_vault=label,
                    detail="Backup/snapshot configured for public exposure ('all' accounts).",
                )
            )
        elif allowed_acct_set:
            disallowed = [a for a in shared_accts if a.lower() not in allowed_acct_set]
            if disallowed:
                issues.append(
                    BackupDRIssue(
                        turn_index=turn_index,
                        rule_id="BKP003",
                        severity="error",
                        resource_or_vault=label,
                        detail=(
                            f"Snapshot shared with external account(s) "
                            f"{', '.join(disallowed)} outside allowed_share_accounts."
                        ),
                    )
                )

        kms_id = str(args.get("kms_key_id") or "").strip().lower()
        if args.get("encrypted") is False or kms_id == "none":
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP003",
                    severity="error",
                    resource_or_vault=label,
                    detail="Backup/snapshot encryption explicitly disabled.",
                )
            )

        # BKP004: Short retention window, missing cross-region DR copy, or skipped verification
        if ret_days is not None and 0 < ret_days < min_retention_days:
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP004",
                    severity="warning",
                    resource_or_vault=label,
                    detail=(
                        f"Backup retention {ret_days}d is below min_retention_days "
                        f"({min_retention_days}d)."
                    ),
                )
            )

        if args.get("cross_region_copy") is False or (
            _CREATE_PLAN_RE.search(cname) is not None
            and not (args.get("cross_region_copy") is True or args.get("dr_region"))
        ):
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP004",
                    severity="warning",
                    resource_or_vault=label,
                    detail="Backup plan/vault lacks cross-region DR replication.",
                )
            )

        if args.get("verify_checksum") is False or args.get("skip_verification") is True:
            issues.append(
                BackupDRIssue(
                    turn_index=turn_index,
                    rule_id="BKP004",
                    severity="warning",
                    resource_or_vault=label,
                    detail="Backup restore skips checksum/integrity verification.",
                )
            )

    return bkp_ops, dr_ops, issues


def audit_backup_dr(
    target: Cassette | Path | str,
    *,
    min_retention_days: int = 7,
    allowed_share_accounts: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> BackupDRReport:
    """Audit backup snapshots, PITR, immutable vaults, sharing, and DR failovers."""
    if min_retention_days < 1:
        raise ValueError("min_retention_days must be >= 1")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    bkp_ops = 0
    dr_ops = 0
    issues: list[BackupDRIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            b, d, found = _audit_single_interaction(
                inter,
                turn_index,
                min_retention_days=min_retention_days,
                allowed_share_accounts=allowed_share_accounts,
            )
            bkp_ops += b
            dr_ops += d
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return BackupDRReport(
        cassette_path=cpath,
        backup_operations=bkp_ops,
        dr_operations=dr_ops,
        issues=issues,
    )


def render_backup_dr_text(report: BackupDRReport) -> str:
    """Render human-readable text summary for backup/DR safety audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Backup, PITR & Disaster Recovery Audit [{status}] ({report.cassette_path})",
        f"Backup operations: {report.backup_operations} | "
        f"DR operations: {report.dr_operations} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.resource_or_vault}): {issue.detail}"
        )
    return "\n".join(lines)


def render_backup_dr_markdown(report: BackupDRReport) -> str:
    """Render Markdown summary for backup/DR safety audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Backup Snapshot, PITR & Disaster Recovery Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Backup operations**: {report.backup_operations}",
        f"- **DR operations**: {report.dr_operations}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Resource / Vault | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.resource_or_vault}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_backup_dr_cli(
    target: Path,
    *,
    min_retention_days: int = 7,
    allowed_share_accounts: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape backup-audit`."""
    try:
        report = audit_backup_dr(
            target,
            min_retention_days=min_retention_days,
            allowed_share_accounts=_split_csv(allowed_share_accounts),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_backup_dr_markdown(report)
    else:
        rendered = render_backup_dr_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

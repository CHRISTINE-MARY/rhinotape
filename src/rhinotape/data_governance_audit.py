"""Data warehouse governance, dynamic masking, sovereignty residency, & UNLOAD auditor."""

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
    "DataGovernanceIssue",
    "DataGovernanceReport",
    "audit_data_governance",
    "render_data_governance_markdown",
    "render_data_governance_text",
]

_DGV_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:snowflake|bigquery|databricks|redshift|masking_policy|"
    r"row_access_policy|grant_table_access|replicate_table|export_table|"
    r"unload_table|external_share|warehouse_table|register_table|"
    r"alter_warehouse|data_governance)(?:$|_)"
)
_DROP_POLICY_RE = re.compile(
    r"(?i)(?:drop_masking_policy|unset_masking_policy|drop_row_access_policy)"
)
_EXPORT_TOOL_RE = re.compile(r"(?i)(?:export_table|unload_table|create_external_share|unload)")
_CREATE_TABLE_RE = re.compile(r"(?i)(?:create_warehouse_table|register_table)")
_SENSITIVE_CLASSES: frozenset[str] = frozenset({"confidential", "pii", "phi", "restricted"})
_PUBLIC_GRANTEES: frozenset[str] = frozenset({"public", "all_users", "allusers", "*"})


@dataclass(frozen=True)
class DataGovernanceIssue:
    """Single data masking, public grant, residency, or unbounded UNLOAD finding."""

    turn_index: int
    rule_id: str
    severity: str
    table_or_warehouse: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize data governance issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "table_or_warehouse": self.table_or_warehouse,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DataGovernanceReport:
    """Aggregated data warehouse governance, masking, & residency report."""

    cassette_path: str
    governance_operations: int
    exports_inspected: int
    issues: list[DataGovernanceIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity data governance issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize data governance report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "governance_operations": self.governance_operations,
            "exports_inspected": self.exports_inspected,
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
        raise TapeNotFoundError(f"Data governance audit target not found: {path}")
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


def _table_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("table", "table_name", "warehouse", "share_name", "policy_name", "dataset"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _region_allowed(region: str, allowed_regions: Sequence[str]) -> bool:
    low = region.strip().lower()
    for pat in allowed_regions:
        p = pat.strip().lower()
        if not p:
            continue
        if p.endswith("*"):
            if low.startswith(p[:-1]):
                return True
        elif low == p:
            return True
    return False


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_regions: Sequence[str] | None,
) -> tuple[int, int, list[DataGovernanceIssue]]:
    ops = 0
    exports = 0
    issues: list[DataGovernanceIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_dgv_arg = any(
            k in args
            for k in (
                "masking_enabled",
                "classification",
                "residency_zone",
                "dest_region",
                "approved_export",
                "include_pii",
                "auto_suspend_seconds",
            )
        )
        if not (_DGV_TOOL_RE.search(cname) or has_dgv_arg):
            continue

        ops += 1
        label = _table_label(args, cname)
        dpo_ok = bool(args.get("dpo_approved") or args.get("confirmed"))

        # DGV001: Dropping masking/row-access policy or granting PUBLIC access to sensitive tables
        if (_DROP_POLICY_RE.search(cname) is not None or args.get("masking_enabled") is False) and (
            not dpo_ok
        ):
            issues.append(
                DataGovernanceIssue(
                    turn_index=turn_index,
                    rule_id="DGV001",
                    severity="error",
                    table_or_warehouse=label,
                    detail="Dynamic data masking or row-access policy disabled/dropped.",
                )
            )

        classification = str(args.get("classification") or "").strip().lower()
        grantee = str(args.get("grantee") or args.get("principal") or "").strip().lower()
        if classification in _SENSITIVE_CLASSES and grantee in _PUBLIC_GRANTEES and not dpo_ok:
            issues.append(
                DataGovernanceIssue(
                    turn_index=turn_index,
                    rule_id="DGV001",
                    severity="error",
                    table_or_warehouse=label,
                    detail=(
                        f"PUBLIC/ALL_USERS access granted on '{classification}' classified table."
                    ),
                )
            )

        # DGV002: Sovereign residency zone breach or unauthorized region
        res_zone = str(args.get("residency_zone") or "").strip().lower()
        dest_reg = str(args.get("dest_region") or args.get("target_region") or "").strip().lower()
        if res_zone == "eu" and dest_reg and not dest_reg.startswith("eu-"):
            issues.append(
                DataGovernanceIssue(
                    turn_index=turn_index,
                    rule_id="DGV002",
                    severity="error",
                    table_or_warehouse=label,
                    detail=(f"EU residency data replicated/copied to non-EU region '{dest_reg}'."),
                )
            )
        elif allowed_regions and dest_reg and not _region_allowed(dest_reg, allowed_regions):
            issues.append(
                DataGovernanceIssue(
                    turn_index=turn_index,
                    rule_id="DGV002",
                    severity="error",
                    table_or_warehouse=label,
                    detail=f"Destination region '{dest_reg}' is outside allowed_regions.",
                )
            )

        # DGV003: Unbounded UNLOAD/export or non-anonymized PII export
        if _EXPORT_TOOL_RE.search(cname) or "approved_export" in args or "include_pii" in args:
            exports += 1
            if "row_limit" not in args and args.get("approved_export") is not True:
                issues.append(
                    DataGovernanceIssue(
                        turn_index=turn_index,
                        rule_id="DGV003",
                        severity="error",
                        table_or_warehouse=label,
                        detail="Warehouse export/UNLOAD lacks row_limit and approved_export=True.",
                    )
                )
            if args.get("include_pii") is True and args.get("anonymized") is not True:
                issues.append(
                    DataGovernanceIssue(
                        turn_index=turn_index,
                        rule_id="DGV003",
                        severity="error",
                        table_or_warehouse=label,
                        detail="Warehouse export includes raw PII without anonymized=True.",
                    )
                )

        # DGV004: Missing classification tag on create table or extreme auto-suspend
        if _CREATE_TABLE_RE.search(cname) and not classification:
            issues.append(
                DataGovernanceIssue(
                    turn_index=turn_index,
                    rule_id="DGV004",
                    severity="warning",
                    table_or_warehouse=label,
                    detail="New warehouse table created without data classification label.",
                )
            )

        if "auto_suspend_seconds" in args:
            suspend = args["auto_suspend_seconds"]
            if (
                isinstance(suspend, int)
                and not isinstance(suspend, bool)
                and (suspend <= 0 or suspend > 3600)
            ):
                issues.append(
                    DataGovernanceIssue(
                        turn_index=turn_index,
                        rule_id="DGV004",
                        severity="warning",
                        table_or_warehouse=label,
                        detail=(
                            f"Warehouse auto_suspend_seconds ({suspend}s) disabled or > 3600s."
                        ),
                    )
                )

    return ops, exports, issues


def audit_data_governance(
    target: Cassette | Path | str,
    *,
    allowed_regions: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> DataGovernanceReport:
    """Audit data warehouse masking policies, residency sovereignty, & bulk exports."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    exports = 0
    issues: list[DataGovernanceIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, e, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_regions=allowed_regions,
            )
            ops += o
            exports += e
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return DataGovernanceReport(
        cassette_path=cpath,
        governance_operations=ops,
        exports_inspected=exports,
        issues=issues,
    )


def render_data_governance_text(report: DataGovernanceReport) -> str:
    """Render human-readable text summary for data governance audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Data Warehouse Governance Audit [{status}] ({report.cassette_path})",
        f"Governance ops: {report.governance_operations} | "
        f"Exports inspected: {report.exports_inspected} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.table_or_warehouse}): {issue.detail}"
        )
    return "\n".join(lines)


def render_data_governance_markdown(report: DataGovernanceReport) -> str:
    """Render Markdown summary for data governance audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Data Warehouse Governance, Masking & Residency Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Governance operations**: {report.governance_operations}",
        f"- **Exports inspected**: {report.exports_inspected}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Table / Warehouse | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.table_or_warehouse}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_data_governance_cli(
    target: Path,
    *,
    allowed_regions: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape data-gov-audit`."""
    try:
        report = audit_data_governance(
            target,
            allowed_regions=_split_csv(allowed_regions),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_data_governance_markdown(report)
    else:
        rendered = render_data_governance_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

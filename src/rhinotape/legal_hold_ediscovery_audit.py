"""Legal hold preservation, spoliation defense, privilege screening, & eDiscovery auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "LegalHoldIssue",
    "LegalHoldReport",
    "audit_legal_hold",
    "render_legal_hold_markdown",
    "render_legal_hold_text",
]

_LHD_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:legal_hold|ediscovery|custodian|create_legal_hold|release_legal_hold|"
    r"delete_legal_hold|export_ediscovery|produce_documents|delete_mailbox|"
    r"purge_messages|delete_drive_files|shorten_retention)(?:$|_)"
)
_SPOLIATION_RE = re.compile(
    r"(?i)(?:delete_mailbox|purge_messages|delete_drive_files|shorten_retention)"
)
_RELEASE_HOLD_RE = re.compile(r"(?i)(?:release_legal_hold|delete_legal_hold)")
_CREATE_HOLD_RE = re.compile(r"(?i)(?:create_legal_hold|place_legal_hold|add_legal_hold)")
_PRODUCE_RE = re.compile(r"(?i)(?:export_ediscovery|produce_documents|export_custodian)")


@dataclass(frozen=True)
class LegalHoldIssue:
    """Single eDiscovery spoliation, privilege leak, fishing export, or custody issue."""

    turn_index: int
    rule_id: str
    severity: str
    custodian_or_matter: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize legal hold/eDiscovery issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "custodian_or_matter": self.custodian_or_matter,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LegalHoldReport:
    """Aggregated legal hold preservation, privilege screening, & eDiscovery report."""

    cassette_path: str
    ediscovery_operations: int
    held_custodians: int
    issues: list[LegalHoldIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity legal hold/eDiscovery issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize legal hold/eDiscovery report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "ediscovery_operations": self.ediscovery_operations,
            "held_custodians": self.held_custodians,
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
        raise TapeNotFoundError(f"Legal hold/eDiscovery audit target not found: {path}")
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


def _lhd_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("matter_id", "hold_id", "custodian", "custodian_id", "export_id", "mailbox"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _extract_custodians(args: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for key in ("custodian", "custodian_id", "user_id", "mailbox"):
        v = args.get(key)
        if isinstance(v, str) and v.strip():
            out.append(v.strip().lower())
    custs = args.get("custodians")
    if isinstance(custs, list):
        for elem in custs:
            if isinstance(elem, str) and elem.strip():
                out.append(elem.strip().lower())
    return out


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    held_set: set[str],
) -> tuple[int, list[LegalHoldIssue]]:
    ops = 0
    issues: list[LegalHoldIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_lhd_arg = any(
            k in args
            for k in (
                "under_legal_hold",
                "privilege_screened",
                "contains_privileged",
                "general_counsel_approved",
                "matter_id",
                "chain_of_custody_hash",
                "all_custodians",
            )
        )
        if not (_LHD_TOOL_RE.search(cname) or has_lhd_arg):
            continue

        ops += 1
        label = _lhd_label(args, cname)
        gc_ok = bool(args.get("general_counsel_approved") or args.get("confirmed"))
        custodians = _extract_custodians(args)

        if _CREATE_HOLD_RE.search(cname):
            held_set.update(c for c in custodians if c != "*")
            if not str(args.get("matter_id") or "").strip():
                issues.append(
                    LegalHoldIssue(
                        turn_index=turn_index,
                        rule_id="LHD004",
                        severity="warning",
                        custodian_or_matter=label,
                        detail="Legal hold created without governing litigation matter_id.",
                    )
                )
            if args.get("require_custodian_ack") is False:
                issues.append(
                    LegalHoldIssue(
                        turn_index=turn_index,
                        rule_id="LHD004",
                        severity="warning",
                        custodian_or_matter=label,
                        detail="Legal hold disables mandatory custodian acknowledgment notice.",
                    )
                )

        # LHD001: Spoliation of held custodian data or unapproved hold release
        is_held_target = args.get("under_legal_hold") is True or any(
            c in held_set for c in custodians
        )
        if _SPOLIATION_RE.search(cname) and is_held_target:
            issues.append(
                LegalHoldIssue(
                    turn_index=turn_index,
                    rule_id="LHD001",
                    severity="error",
                    custodian_or_matter=label,
                    detail="Evidence spoliation: deleted/purged custodian under active legal hold.",
                )
            )
        if _RELEASE_HOLD_RE.search(cname) and not gc_ok:
            issues.append(
                LegalHoldIssue(
                    turn_index=turn_index,
                    rule_id="LHD001",
                    severity="error",
                    custodian_or_matter=label,
                    detail="Legal hold released/deleted without general_counsel_approved=True.",
                )
            )

        # LHD002: Producing unscreened or unredacted attorney-client privileged documents
        if _PRODUCE_RE.search(cname) or "privilege_screened" in args:
            if args.get("privilege_screened") is False:
                issues.append(
                    LegalHoldIssue(
                        turn_index=turn_index,
                        rule_id="LHD002",
                        severity="error",
                        custodian_or_matter=label,
                        detail="eDiscovery export produced without privilege_screened check.",
                    )
                )
            if args.get("contains_privileged") is True and args.get("redacted") is not True:
                issues.append(
                    LegalHoldIssue(
                        turn_index=turn_index,
                        rule_id="LHD002",
                        severity="error",
                        custodian_or_matter=label,
                        detail="Export contains attorney-client privileged records unredacted.",
                    )
                )

        # LHD003: Tenant-wide wildcard export or unencrypted production archive
        has_wildcard_cust = args.get("all_custodians") is True or "*" in custodians
        has_matter_gc = bool(str(args.get("matter_id") or "").strip()) and gc_ok
        if has_wildcard_cust and not has_matter_gc:
            issues.append(
                LegalHoldIssue(
                    turn_index=turn_index,
                    rule_id="LHD003",
                    severity="error",
                    custodian_or_matter=label,
                    detail="Tenant-wide eDiscovery query lacks matter_id & GC signoff.",
                )
            )
        if args.get("encrypted") is False:
            issues.append(
                LegalHoldIssue(
                    turn_index=turn_index,
                    rule_id="LHD003",
                    severity="error",
                    custodian_or_matter=label,
                    detail="eDiscovery legal archive exported unencrypted (encrypted=False).",
                )
            )

        # LHD004: Missing chain-of-custody hash on eDiscovery export
        if _PRODUCE_RE.search(cname) and not str(args.get("chain_of_custody_hash") or "").strip():
            issues.append(
                LegalHoldIssue(
                    turn_index=turn_index,
                    rule_id="LHD004",
                    severity="warning",
                    custodian_or_matter=label,
                    detail="eDiscovery production omits chain_of_custody_hash checksum.",
                )
            )

    return ops, issues


def audit_legal_hold(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> LegalHoldReport:
    """Audit legal holds, spoliation protection, privilege screening, & custody chains."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    total_held: set[str] = set()
    issues: list[LegalHoldIssue] = []

    for cas in cassettes:
        held_set: set[str] = set()
        for turn_index, inter in enumerate(cas.interactions):
            o, found = _audit_single_interaction(inter, turn_index, held_set=held_set)
            ops += o
            issues.extend(found)
        total_held.update(held_set)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return LegalHoldReport(
        cassette_path=cpath,
        ediscovery_operations=ops,
        held_custodians=len(total_held),
        issues=issues,
    )


def render_legal_hold_text(report: LegalHoldReport) -> str:
    """Render human-readable text summary for legal hold & eDiscovery audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Legal Hold & eDiscovery Audit [{status}] ({report.cassette_path})",
        f"eDiscovery ops: {report.ediscovery_operations} | "
        f"Custodians held: {report.held_custodians} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.custodian_or_matter}): {issue.detail}"
        )
    return "\n".join(lines)


def render_legal_hold_markdown(report: LegalHoldReport) -> str:
    """Render Markdown summary for legal hold & eDiscovery audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Legal Hold, Spoliation Defense & eDiscovery Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **eDiscovery operations**: {report.ediscovery_operations}",
        f"- **Custodians placed on hold**: {report.held_custodians}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Custodian / Matter | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.custodian_or_matter}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_legal_hold_cli(
    target: Path,
    *,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape ediscovery-audit`."""
    try:
        report = audit_legal_hold(target, encryption_key=encryption_key)
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_legal_hold_markdown(report)
    else:
        rendered = render_legal_hold_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

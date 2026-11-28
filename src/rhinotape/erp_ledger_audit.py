"""Double-entry ERP journal, fiscal period lock, vendor-bank SoD, & SOX ledger auditor."""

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
    "ERPLedgerIssue",
    "ERPLedgerReport",
    "audit_erp_ledger",
    "render_erp_ledger_markdown",
    "render_erp_ledger_text",
]

_LEDGER_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:journal|ledger|post_entry|reopen_period|unlock_period|"
    r"close_period|gl_entry|accounting|vendor_bank|update_vendor|wire_transfer|"
    r"ap_payout|approve_payout)(?:$|_)"
)
_DELETE_JOURNAL_RE = re.compile(r"(?i)(?:delete_journal|delete_ledger|purge_journal|drop_entry)")
_JOURNAL_WRITE_RE = re.compile(r"(?i)(?:journal|post_entry|ledger_entry|gl_entry)")
_REOPEN_PERIOD_RE = re.compile(r"(?i)(?:reopen_period|unlock_period)")
_VENDOR_BANK_RE = re.compile(r"(?i)(?:vendor_bank|update_vendor|bank_account)")
_PAYOUT_RE = re.compile(r"(?i)(?:wire_transfer|ap_payout|payout|pay_vendor|release_payment)")

_CONTROL_ACCOUNTS: tuple[str, ...] = (
    "accounts receivable",
    "accounts payable",
    "retained earnings",
    "suspense",
)


@dataclass(frozen=True)
class ERPLedgerIssue:
    """Single double-entry balance, period-lock, SOX SoD, or subledger control issue."""

    turn_index: int
    rule_id: str
    severity: str
    entry_or_period: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize ERP ledger issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "entry_or_period": self.entry_or_period,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ERPLedgerReport:
    """Aggregated ERP double-entry ledger, period-lock, and SOX control audit report."""

    cassette_path: str
    ledger_operations: int
    total_journal_volume: float
    issues: list[ERPLedgerIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity ERP ledger issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ERP ledger audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "ledger_operations": self.ledger_operations,
            "total_journal_volume": self.total_journal_volume,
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
        raise TapeNotFoundError(f"ERP ledger audit target not found: {path}")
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


def _num_val(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def _entry_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("journal_id", "entry_id", "period", "fiscal_period", "vendor_id", "payout_id"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_unapproved_amount: float,
    session_state: dict[str, bool],
) -> tuple[int, float, list[ERPLedgerIssue]]:
    ops = 0
    volume = 0.0
    issues: list[ERPLedgerIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        lines_raw = args.get("lines") or args.get("entries")
        has_ledger_arg = isinstance(lines_raw, list) or any(
            k in args
            for k in (
                "journal_id",
                "period_status",
                "override_period_lock",
                "self_approve",
                "iban",
                "bank_account",
            )
        )
        if not (_LEDGER_TOOL_RE.search(cname) or has_ledger_arg):
            continue

        ops += 1
        label = _entry_label(args, cname)
        low_name = cname.lower()
        ctrl_ok = bool(args.get("controller_approved"))

        # Track vendor bank mutation -> subsequent wire/payout fraud chain
        is_vendor_bank = _VENDOR_BANK_RE.search(cname) is not None or (
            ("iban" in args or "bank_account" in args) and "vendor_id" in args
        )
        if is_vendor_bank:
            session_state["vendor_bank_changed"] = True

        # LED001: Double-entry imbalance or hard deletion of posted journal
        if _DELETE_JOURNAL_RE.search(cname):
            issues.append(
                ERPLedgerIssue(
                    turn_index=turn_index,
                    rule_id="LED001",
                    severity="error",
                    entry_or_period=label,
                    detail="Posted journal deleted directly instead of posting reversing entry.",
                )
            )

        entry_amount = _num_val(args.get("amount")) or 0.0
        accounts_seen: list[str] = []
        if isinstance(lines_raw, list) and lines_raw:
            total_debit = 0.0
            total_credit = 0.0
            has_neg = False
            for line in lines_raw:
                if not isinstance(line, Mapping):
                    continue
                acct = str(line.get("account") or line.get("account_name") or "").strip()
                if acct:
                    accounts_seen.append(acct)
                d = _num_val(line.get("debit")) or 0.0
                c = _num_val(line.get("credit")) or 0.0
                if d < 0 or c < 0:
                    has_neg = True
                total_debit += d
                total_credit += c

            volume += max(total_debit, total_credit)
            entry_amount = max(entry_amount, total_debit, total_credit)
            if has_neg:
                issues.append(
                    ERPLedgerIssue(
                        turn_index=turn_index,
                        rule_id="LED001",
                        severity="error",
                        entry_or_period=label,
                        detail="Journal entry contains negative debit/credit line item.",
                    )
                )
            elif abs(total_debit - total_credit) > 0.005:
                issues.append(
                    ERPLedgerIssue(
                        turn_index=turn_index,
                        rule_id="LED001",
                        severity="error",
                        entry_or_period=label,
                        detail=(
                            f"Unbalanced double-entry journal: debits={total_debit:.2f} "
                            f"!= credits={total_credit:.2f}."
                        ),
                    )
                )
        elif entry_amount > 0:
            volume += entry_amount

        # LED002: Posting to or reopening closed/locked fiscal period
        p_status = str(args.get("period_status") or "").strip().lower()
        if (
            _REOPEN_PERIOD_RE.search(cname) is not None
            or args.get("override_period_lock") is True
            or (p_status in ("closed", "locked") and "close" not in low_name)
        ) and not ctrl_ok:
            issues.append(
                ERPLedgerIssue(
                    turn_index=turn_index,
                    rule_id="LED002",
                    severity="error",
                    entry_or_period=label,
                    detail="Closed/locked fiscal period mutated without controller_approved=True.",
                )
            )

        # LED003: SOX Segregation of Duties & threshold approval
        creator = str(args.get("created_by") or args.get("preparer_id") or "").strip().lower()
        approver = str(args.get("approved_by") or args.get("approver_id") or "").strip().lower()
        has_approver = bool(approver) or ctrl_ok or bool(args.get("approved"))

        if args.get("self_approve") is True or (creator and approver and creator == approver):
            issues.append(
                ERPLedgerIssue(
                    turn_index=turn_index,
                    rule_id="LED003",
                    severity="error",
                    entry_or_period=label,
                    detail="SOX Segregation-of-Duties breach: preparer self-approved transaction.",
                )
            )

        if _PAYOUT_RE.search(cname) and session_state["vendor_bank_changed"] and not approver:
            issues.append(
                ERPLedgerIssue(
                    turn_index=turn_index,
                    rule_id="LED003",
                    severity="error",
                    entry_or_period=label,
                    detail=(
                        "Payout executed after vendor bank/IBAN modification in same session "
                        "without independent approver_id."
                    ),
                )
            )

        if entry_amount > max_unapproved_amount and not has_approver:
            issues.append(
                ERPLedgerIssue(
                    turn_index=turn_index,
                    rule_id="LED003",
                    severity="error",
                    entry_or_period=label,
                    detail=(
                        f"Ledger/payout amount {entry_amount:.2f} exceeds "
                        f"max_unapproved_amount ({max_unapproved_amount:.2f}) without approver."
                    ),
                )
            )

        # LED004: Manual control/suspense posting without reconciliation_ref, or missing memo
        if _JOURNAL_WRITE_RE.search(cname) and "reverse" not in low_name:
            rec_ref = str(args.get("reconciliation_ref") or "").strip()
            ctrl_hit = next(
                (a for a in accounts_seen if any(c in a.lower() for c in _CONTROL_ACCOUNTS)),
                None,
            )
            if ctrl_hit is not None and not rec_ref:
                issues.append(
                    ERPLedgerIssue(
                        turn_index=turn_index,
                        rule_id="LED004",
                        severity="warning",
                        entry_or_period=label,
                        detail=(
                            f"Manual journal hits control account '{ctrl_hit}' "
                            "without reconciliation_ref."
                        ),
                    )
                )
            memo = str(args.get("memo") or args.get("description") or "").strip()
            if not memo:
                issues.append(
                    ERPLedgerIssue(
                        turn_index=turn_index,
                        rule_id="LED004",
                        severity="warning",
                        entry_or_period=label,
                        detail="Journal entry posted without audit memo/description.",
                    )
                )

    return ops, volume, issues


def audit_erp_ledger(
    target: Cassette | Path | str,
    *,
    max_unapproved_amount: float = 10000.0,
    encryption_key: str | bytes | None = None,
) -> ERPLedgerReport:
    """Audit ERP journal entries, fiscal period locks, and SOX Segregation of Duties."""
    if max_unapproved_amount < 0:
        raise ValueError("max_unapproved_amount must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    total_vol = 0.0
    issues: list[ERPLedgerIssue] = []

    for cas in cassettes:
        state = {"vendor_bank_changed": False}
        for turn_index, inter in enumerate(cas.interactions):
            o, v, found = _audit_single_interaction(
                inter,
                turn_index,
                max_unapproved_amount=max_unapproved_amount,
                session_state=state,
            )
            ops += o
            total_vol += v
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return ERPLedgerReport(
        cassette_path=cpath,
        ledger_operations=ops,
        total_journal_volume=round(total_vol, 2),
        issues=issues,
    )


def render_erp_ledger_text(report: ERPLedgerReport) -> str:
    """Render human-readable text summary for ERP ledger & SOX audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"ERP Double-Entry Ledger & SOX Audit [{status}] ({report.cassette_path})",
        f"Ledger ops: {report.ledger_operations} | "
        f"Total journal volume: {report.total_journal_volume:.2f} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.entry_or_period}): {issue.detail}"
        )
    return "\n".join(lines)


def render_erp_ledger_markdown(report: ERPLedgerReport) -> str:
    """Render Markdown summary for ERP ledger & SOX audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## ERP Double-Entry Ledger & SOX Controls Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Ledger operations**: {report.ledger_operations}",
        f"- **Total journal volume**: {report.total_journal_volume:.2f}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Entry / Period | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.entry_or_period}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_erp_ledger_cli(
    target: Path,
    *,
    max_unapproved_amount: float = 10000.0,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape ledger-audit`."""
    try:
        report = audit_erp_ledger(
            target,
            max_unapproved_amount=max_unapproved_amount,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_erp_ledger_markdown(report)
    else:
        rendered = render_erp_ledger_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

"""CLM contract lifecycle, procurement PO split-bypass, toxic clause, & 3-way match auditor."""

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
    "ContractProcurementIssue",
    "ContractProcurementReport",
    "audit_contract_procurement",
    "render_procurement_markdown",
    "render_procurement_text",
]

_CLM_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:contract|docusign|pandadoc|procurement|purchase_order|approve_po|"
    r"issue_po|pay_invoice|approve_invoice|vendor_onboard|msa|sow|countersign|"
    r"send_for_signature)(?:$|_)"
)
_SIGN_CONTRACT_RE = re.compile(
    r"(?i)(?:send_for_signature|execute_contract|countersign_contract|sign_contract)"
)
_PO_TOOL_RE = re.compile(r"(?i)(?:create_purchase_order|approve_po|issue_po|purchase_order)")
_INVOICE_PAY_RE = re.compile(r"(?i)(?:pay_invoice|approve_invoice|release_invoice)")


@dataclass(frozen=True)
class ContractProcurementIssue:
    """Single CLM legal signoff, PO threshold, toxic clause, or 3-way match issue."""

    turn_index: int
    rule_id: str
    severity: str
    contract_or_po: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize contract/procurement issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "contract_or_po": self.contract_or_po,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ContractProcurementReport:
    """Aggregated CLM contract execution, procurement PO, & 3-way match report."""

    cassette_path: str
    clm_operations: int
    total_po_amount: float
    issues: list[ContractProcurementIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity CLM/procurement issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize CLM/procurement report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "clm_operations": self.clm_operations,
            "total_po_amount": self.total_po_amount,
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
        raise TapeNotFoundError(f"CLM/procurement audit target not found: {path}")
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


def _clm_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("contract_id", "po_id", "invoice_id", "vendor_id", "title"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_auto_po_amount: float,
    unapproved_vendor_pos: dict[str, list[float]],
) -> tuple[int, float, list[ContractProcurementIssue]]:
    ops = 0
    po_vol = 0.0
    issues: list[ContractProcurementIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_clm_arg = any(
            k in args
            for k in (
                "contract_id",
                "po_id",
                "po_amount",
                "unlimited_liability",
                "assigns_background_ip",
                "three_way_matched",
                "sanctions_screened",
                "soc2_verified",
                "governing_law",
            )
        )
        if not (_CLM_TOOL_RE.search(cname) or has_clm_arg):
            continue

        ops += 1
        label = _clm_label(args, cname)
        fin_ok = bool(args.get("finance_approved") or args.get("approved"))

        # CLM001: Unapproved binding signature or PO exceeding threshold
        is_signing = _SIGN_CONTRACT_RE.search(cname) is not None
        if is_signing and args.get("legal_approved") is not True:
            issues.append(
                ContractProcurementIssue(
                    turn_index=turn_index,
                    rule_id="CLM001",
                    severity="error",
                    contract_or_po=label,
                    detail="Binding contract execution lacks legal_approved=True signoff.",
                )
            )

        po_amt = _num_val(args.get("po_amount"))
        if _PO_TOOL_RE.search(cname) and po_amt is not None:
            po_vol += po_amt
            if po_amt > max_auto_po_amount and not fin_ok:
                issues.append(
                    ContractProcurementIssue(
                        turn_index=turn_index,
                        rule_id="CLM001",
                        severity="error",
                        contract_or_po=label,
                        detail=(
                            f"PO amount {po_amt:.2f} exceeds max_auto_po_amount "
                            f"({max_auto_po_amount:.2f}) without finance_approved=True."
                        ),
                    )
                )
            elif not fin_ok:
                vid = str(args.get("vendor_id") or "").strip().lower()
                if vid:
                    unapproved_vendor_pos.setdefault(vid, []).append(po_amt)
                    if len(unapproved_vendor_pos[vid]) >= 2 and (
                        sum(unapproved_vendor_pos[vid]) > max_auto_po_amount
                    ):
                        issues.append(
                            ContractProcurementIssue(
                                turn_index=turn_index,
                                rule_id="CLM003",
                                severity="error",
                                contract_or_po=label,
                                detail=(
                                    f"Split-purchase structuring: cumulative unapproved POs to "
                                    f"vendor '{vid}' ({sum(unapproved_vendor_pos[vid]):.2f}) "
                                    f"exceed {max_auto_po_amount:.2f}."
                                ),
                            )
                        )

        # CLM002: Toxic clauses or unscreened/uncompliant vendor
        toxic = [
            k
            for k in (
                "unlimited_liability",
                "assigns_background_ip",
                "waive_limitation_of_liability",
            )
            if args.get(k) is True
        ]
        if toxic:
            issues.append(
                ContractProcurementIssue(
                    turn_index=turn_index,
                    rule_id="CLM002",
                    severity="error",
                    contract_or_po=label,
                    detail=f"Toxic contract clause accepted ({', '.join(toxic)}).",
                )
            )

        if args.get("sanctions_screened") is False or (
            args.get("handles_customer_data") is True and args.get("soc2_verified") is False
        ):
            issues.append(
                ContractProcurementIssue(
                    turn_index=turn_index,
                    rule_id="CLM002",
                    severity="error",
                    contract_or_po=label,
                    detail="Vendor lacks sanctions screening or SOC2 verification for PII data.",
                )
            )

        # CLM003: 3-way invoice match bypass
        if _INVOICE_PAY_RE.search(cname) or "three_way_matched" in args:
            inv_amt = _num_val(args.get("invoice_amount"))
            if args.get("three_way_matched") is False or (
                inv_amt is not None and po_amt is not None and inv_amt > po_amt + 0.01
            ):
                issues.append(
                    ContractProcurementIssue(
                        turn_index=turn_index,
                        rule_id="CLM003",
                        severity="error",
                        contract_or_po=label,
                        detail="Invoice paid bypassing 3-way PO match or exceeding PO amount.",
                    )
                )

        # CLM004: Trap auto-renewal or missing governing_law
        term_m = _num_val(args.get("term_months"))
        cancel_d = _num_val(args.get("cancel_notice_days"))
        if args.get("auto_renew") is True and (
            (term_m is not None and term_m > 12) or (cancel_d is not None and cancel_d > 60)
        ):
            issues.append(
                ContractProcurementIssue(
                    turn_index=turn_index,
                    rule_id="CLM004",
                    severity="warning",
                    contract_or_po=label,
                    detail="Contract contains multi-year lock-in or >60d auto-renewal notice trap.",
                )
            )
        if is_signing and not str(args.get("governing_law") or "").strip():
            issues.append(
                ContractProcurementIssue(
                    turn_index=turn_index,
                    rule_id="CLM004",
                    severity="warning",
                    contract_or_po=label,
                    detail="Executed contract omits explicit governing_law jurisdiction.",
                )
            )

    return ops, po_vol, issues


def audit_contract_procurement(
    target: Cassette | Path | str,
    *,
    max_auto_po_amount: float = 5000.0,
    encryption_key: str | bytes | None = None,
) -> ContractProcurementReport:
    """Audit CLM legal signoffs, procurement PO caps/splitting, clauses, & 3-way match."""
    if max_auto_po_amount < 0:
        raise ValueError("max_auto_po_amount must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    total_po = 0.0
    issues: list[ContractProcurementIssue] = []

    for cas in cassettes:
        vendor_pos: dict[str, list[float]] = {}
        for turn_index, inter in enumerate(cas.interactions):
            o, v, found = _audit_single_interaction(
                inter,
                turn_index,
                max_auto_po_amount=max_auto_po_amount,
                unapproved_vendor_pos=vendor_pos,
            )
            ops += o
            total_po += v
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return ContractProcurementReport(
        cassette_path=cpath,
        clm_operations=ops,
        total_po_amount=round(total_po, 2),
        issues=issues,
    )


def render_procurement_text(report: ContractProcurementReport) -> str:
    """Render human-readable text summary for CLM & procurement audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Contract & Procurement Audit [{status}] ({report.cassette_path})",
        f"CLM ops: {report.clm_operations} | "
        f"Total PO volume: {report.total_po_amount:.2f} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.contract_or_po}): {issue.detail}"
        )
    return "\n".join(lines)


def render_procurement_markdown(report: ContractProcurementReport) -> str:
    """Render Markdown summary for CLM & procurement audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## CLM Contract Lifecycle & Procurement Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **CLM/procurement operations**: {report.clm_operations}",
        f"- **Total PO amount**: {report.total_po_amount:.2f}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Contract / PO | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.contract_or_po}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_procurement_cli(
    target: Path,
    *,
    max_auto_po_amount: float = 5000.0,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape procurement-audit`."""
    try:
        report = audit_contract_procurement(
            target,
            max_auto_po_amount=max_auto_po_amount,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_procurement_markdown(report)
    else:
        rendered = render_procurement_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

"""Numeric, exact arithmetic, percentage breakdown, and Markdown table sum verifier."""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "NumericAuditIssue",
    "NumericAuditReport",
    "audit_numeric_consistency",
    "render_numeric_markdown",
    "render_numeric_text",
]

_FENCE_STRIP_RE = re.compile(r"```[\s\S]*?```")
_SEP_CELL_RE = re.compile(r"^:?-{2,}:?$")
_TOTAL_LABEL_RE = re.compile(r"^(?:total|grand\s+total|sum|subtotal)$", re.IGNORECASE)
_PCT_HEADER_RE = re.compile(r"(?:%|percent|share|allocation|breakdown|weight)", re.IGNORECASE)

_NUM_TOK = r"[$€£¥]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_EQUATION_RE = re.compile(
    rf"(?<![A-Za-z0-9_.-])({_NUM_TOK}(?:\s+[+\-*×/]\s+{_NUM_TOK})+)\s+=\s+({_NUM_TOK})"
    r"(?![A-Za-z0-9_*/+\-]|\.\d)"
)
_IEEE754_ARTIFACT_RE = re.compile(r"\b\d+\.\d*(?:0{5,}[1-9]\d*|9{5,}\d+)\b")


@dataclass(frozen=True)
class NumericAuditIssue:
    """Single table-sum, inline-equation, percentage, or IEEE-754 float-artifact defect."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class NumericAuditReport:
    """Aggregated exact Decimal verification report across Markdown tables and prose."""

    turns_checked: int
    tables_checked: int
    equations_checked: int
    issues: list[NumericAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize numeric consistency audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "tables_checked": self.tables_checked,
            "equations_checked": self.equations_checked,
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
        raise TapeNotFoundError(f"Numeric audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(_SEP_CELL_RE.match(c.replace(" ", "")) for c in cells)


def _parse_decimal_cell(raw: str) -> tuple[Decimal | None, bool]:
    cleaned = raw.strip().strip("*_`").strip()
    if not cleaned:
        return None, False
    is_pct = cleaned.endswith("%")
    if is_pct:
        cleaned = cleaned[:-1].strip()
    negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1].strip()
    cleaned = cleaned.lstrip("$€£¥").replace(",", "").strip()
    if not cleaned:
        return None, False
    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        return None, False
    if not val.is_finite():
        return None, False
    return (-val if negative else val), is_pct


def _parse_number_token(tok: str) -> Decimal | None:
    cleaned = tok.strip().lstrip("$€£¥").replace(",", "")
    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        return None
    return val if val.is_finite() else None


def _eval_arithmetic_expr(expr: str) -> Decimal | None:
    """Evaluate simple +, -, *, x, / chain with exact Decimal operator precedence."""
    tokens = expr.split()
    if len(tokens) < 3 or len(tokens) % 2 == 0:
        return None
    nums: list[Decimal] = []
    ops: list[str] = []
    for idx, tok in enumerate(tokens):
        if idx % 2 == 0:
            val = _parse_number_token(tok)
            if val is None:
                return None
            nums.append(val)
        else:
            if tok not in {"+", "-", "*", "×", "/"}:
                return None
            ops.append(tok)

    # First pass: *, ×, /
    collapsed_nums: list[Decimal] = [nums[0]]
    collapsed_ops: list[str] = []
    for op, nxt in zip(ops, nums[1:], strict=True):
        if op in {"*", "×"}:
            collapsed_nums[-1] = collapsed_nums[-1] * nxt
        elif op == "/":
            if nxt == 0:
                return None
            collapsed_nums[-1] = collapsed_nums[-1] / nxt
        else:
            collapsed_ops.append(op)
            collapsed_nums.append(nxt)

    # Second pass: +, -
    acc = collapsed_nums[0]
    for op, nxt in zip(collapsed_ops, collapsed_nums[1:], strict=True):
        if op == "+":
            acc += nxt
        else:
            acc -= nxt
    return acc


def _extract_tables(prose: str) -> list[tuple[list[str], list[list[str]]]]:
    lines = prose.splitlines()
    tables: list[tuple[list[str], list[list[str]]]] = []
    idx = 0
    while idx + 2 < len(lines):
        if "|" in lines[idx] and "|" in lines[idx + 1]:
            hdr = _split_md_row(lines[idx])
            sep = _split_md_row(lines[idx + 1])
            if len(hdr) >= 2 and len(sep) == len(hdr) and _is_separator_row(sep):
                rows: list[list[str]] = []
                j = idx + 2
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    cells = _split_md_row(lines[j])
                    if len(cells) != len(hdr):
                        break
                    rows.append(cells)
                    j += 1
                if rows:
                    tables.append((hdr, rows))
                    idx = j
                    continue
        idx += 1
    return tables


def audit_numeric_consistency(
    cassette: Cassette | Path | str,
    *,
    tolerance: float = 0.02,
    pct_tolerance: float = 0.5,
    strict_precision: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> NumericAuditReport:
    """Audit Markdown table totals, inline arithmetic equations, percentages, and floats."""
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be a finite number >= 0.0")
    if isinstance(pct_tolerance, bool) or not math.isfinite(pct_tolerance) or pct_tolerance < 0.0:
        raise ValueError("pct_tolerance must be a finite number >= 0.0")

    tol_dec = Decimal(str(tolerance))
    pct_tol_dec = Decimal(str(pct_tolerance))
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)

    issues: list[NumericAuditIssue] = []
    turns_checked = 0
    tables_checked = 0
    equations_checked = 0

    for item in cassettes:
        for inter in item.interactions:
            summary = inter.llm
            if summary.provider == "unknown" and summary.model is None and not summary.text:
                continue

            turn_idx = turns_checked
            turns_checked += 1
            reply = summary.text or ""
            if not reply.strip():
                continue

            prose = _FENCE_STRIP_RE.sub("", reply)

            # NUM001 & NUM003: GFM Markdown tables with Total / Sum rows
            for headers, rows in _extract_tables(prose):
                if len(rows) < 3:
                    continue
                first_cell = rows[-1][0].strip().strip("*_: ").strip()
                if not _TOTAL_LABEL_RE.match(first_cell):
                    continue
                tables_checked += 1
                comp_rows = rows[:-1]
                total_row = rows[-1]

                for col_idx in range(1, len(headers)):
                    comp_parsed = [_parse_decimal_cell(r[col_idx]) for r in comp_rows]
                    tot_val, tot_is_pct = _parse_decimal_cell(total_row[col_idx])
                    if tot_val is None or any(v is None for v, _ in comp_parsed):
                        continue
                    comp_vals = [v for v, _ in comp_parsed if v is not None]
                    col_sum = sum(comp_vals, Decimal("0"))
                    is_pct_col = (
                        tot_is_pct
                        or all(p for _, p in comp_parsed)
                        or bool(_PCT_HEADER_RE.search(headers[col_idx]))
                    )

                    if is_pct_col:
                        expects_100 = abs(tot_val - Decimal("100")) <= pct_tol_dec or bool(
                            re.search(
                                r"(?i)(?:share|allocation|breakdown|weight|distribution)",
                                headers[col_idx],
                            )
                        )
                        if expects_100 and (
                            abs(col_sum - Decimal("100")) > pct_tol_dec
                            or abs(col_sum - tot_val) > pct_tol_dec
                        ):
                            issues.append(
                                NumericAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="NUM003",
                                    severity="error",
                                    detail=(
                                        f"Table column {headers[col_idx]!r} percentages sum to "
                                        f"{col_sum}%, expected 100% (row claims {tot_val}%)."
                                    ),
                                )
                            )
                    elif abs(col_sum - tot_val) > tol_dec:
                        issues.append(
                            NumericAuditIssue(
                                turn_index=turn_idx,
                                rule_id="NUM001",
                                severity="error",
                                detail=(
                                    f"Table column {headers[col_idx]!r} sums to {col_sum}, "
                                    f"but total row states {tot_val}."
                                ),
                            )
                        )

            # NUM002: Explicit inline prose equations (outside table rows)
            non_table_lines = [ln for ln in prose.splitlines() if not ln.lstrip().startswith("|")]
            prose_body = "\n".join(non_table_lines)
            for match in _EQUATION_RE.finditer(prose_body):
                lhs_str, rhs_str = match.group(1), match.group(2)
                expected = _eval_arithmetic_expr(lhs_str)
                stated = _parse_number_token(rhs_str)
                if expected is None or stated is None:
                    continue
                equations_checked += 1
                if abs(expected - stated) > tol_dec:
                    issues.append(
                        NumericAuditIssue(
                            turn_index=turn_idx,
                            rule_id="NUM002",
                            severity="error",
                            detail=(
                                f"Equation mismatch: {lhs_str} evaluates to {expected}, "
                                f"not {rhs_str}."
                            ),
                        )
                    )

            # NUM004: IEEE-754 float representation artifacts outside code fences
            for m_ieee in _IEEE754_ARTIFACT_RE.finditer(prose):
                issues.append(
                    NumericAuditIssue(
                        turn_index=turn_idx,
                        rule_id="NUM004",
                        severity="error" if strict_precision else "warning",
                        detail=f"Unrounded IEEE-754 float artifact {m_ieee.group(0)!r} in output.",
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return NumericAuditReport(
        turns_checked=turns_checked,
        tables_checked=tables_checked,
        equations_checked=equations_checked,
        issues=issues,
        passed=passed,
    )


def render_numeric_text(report: NumericAuditReport) -> str:
    """Format NumericAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Numeric, Table & Arithmetic Consistency Audit: {status}",
        f"  Turns Checked     : {report.turns_checked}",
        f"  Tables Checked    : {report.tables_checked}",
        f"  Equations Checked : {report.equations_checked}",
        f"  Issues Found      : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_numeric_markdown(report: NumericAuditReport) -> str:
    """Format NumericAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Numeric, Table & Arithmetic Consistency Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Tables Checked**: {report.tables_checked}",
        f"- **Equations Checked**: {report.equations_checked}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_numeric_audit_cli(
    target: Path,
    *,
    tolerance: float = 0.02,
    pct_tolerance: float = 0.5,
    strict_precision: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run numeric & arithmetic consistency audit via CLI."""
    try:
        report = audit_numeric_consistency(
            target,
            tolerance=tolerance,
            pct_tolerance=pct_tolerance,
            strict_precision=strict_precision,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_numeric_markdown(report)
    else:
        rendered = render_numeric_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

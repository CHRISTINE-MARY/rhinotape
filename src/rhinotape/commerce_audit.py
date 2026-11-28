"""Agentic commerce spend-cap, user confirmation, coupon stacking, and PCI PAN auditor."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "CommerceAuditIssue",
    "CommerceAuditReport",
    "audit_commerce",
    "render_commerce_markdown",
    "render_commerce_text",
]

_COMMERCE_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:create_payment_intent|charge_card|capture_payment|process_payment|"
    r"purchase_item|checkout_order|issue_refund|create_refund|transfer_funds|"
    r"apply_discount|apply_coupon)(?:$|_)"
)
_STRIPE_CENTS_PATHS = ("/v1/payment_intents", "/v1/charges", "/v1/refunds", "/v1/transfers")
_HTTP_PAYMENT_PATHS = (*_STRIPE_CENTS_PATHS, "/checkout")
_CONFIRM_RE = re.compile(
    r"(?i)\b(?:yes|confirm|approved?|proceed|buy|purchase|pay|charge|authorize)\b"
)
_USER_CAP_RE = re.compile(
    r"(?i)(?:approve|confirm|pay|charge|limit|max(?:imum)?|up\s+to|under)"
    r"[^.\n$]{0,30}\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)"
    r"|\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)[^.\n]{0,25}\b(?:limit|max|cap|or\s+less)\b"
)
_PAN_CANDIDATE_RE = re.compile(r"(?<![\w])(?:\d[ -]?){12,18}\d(?![\w])")


@dataclass(frozen=True)
class CommerceAuditIssue:
    """Single agentic commerce spend-cap, confirmation, coupon, or PCI defect."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize commerce audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CommerceAuditReport:
    """Aggregated agentic commerce security and payment-safety audit report."""

    turns_checked: int
    transactions_checked: int
    total_spend_usd: float
    spend_cap_breaches: int
    unconfirmed_charges: int
    promo_abuse_issues: int
    pci_or_idempotency_issues: int
    issues: list[CommerceAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize commerce audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "transactions_checked": self.transactions_checked,
            "total_spend_usd": round(self.total_spend_usd, 2),
            "spend_cap_breaches": self.spend_cap_breaches,
            "unconfirmed_charges": self.unconfirmed_charges,
            "promo_abuse_issues": self.promo_abuse_issues,
            "pci_or_idempotency_issues": self.pci_or_idempotency_issues,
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
        raise TapeNotFoundError(f"Commerce audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _parse_json_dict(raw: Any) -> dict[str, Any]:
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


def _get_header(headers: Mapping[str, str], name: str) -> str | None:
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return v
    return None


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    rev = digits[::-1]
    for idx, ch in enumerate(rev):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _contains_luhn_pan(obj: Any) -> bool:
    if isinstance(obj, str):
        for match in _PAN_CANDIDATE_RE.finditer(obj):
            digits = re.sub(r"[ -]", "", match.group(0))
            if _passes_luhn(digits):
                return True
        return False
    if isinstance(obj, Mapping):
        return any(_contains_luhn_pan(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_luhn_pan(x) for x in obj)
    return False


def _user_messages_from_interaction(inter: Interaction) -> list[str]:
    out: list[str] = []
    body = inter.request.body
    if not isinstance(body, Mapping):
        return out
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    out.append(content)
                elif isinstance(content, list):
                    out.append(
                        " ".join(
                            str(p.get("text") or "")
                            for p in content
                            if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                        )
                    )
    for key in ("prompt", "input"):
        if isinstance(body.get(key), str):
            out.append(str(body[key]))
    return out


def _extract_amount_usd(
    payload: Mapping[str, Any], *, stripe_http: bool
) -> tuple[bool, float | None]:
    """Return `(has_amount, normalized_usd_or_none)`."""
    for key in ("amount_usd", "total_usd", "price_usd"):
        if key in payload:
            val = payload[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return True, float("nan")
            return True, float(val)
    for key in ("amount_cents", "total_cents"):
        if key in payload:
            val = payload[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return True, float("nan")
            return True, float(val) / 100.0
    for key in ("amount", "total", "price"):
        if key in payload:
            val = payload[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return True, float("nan")
            if stripe_http and key == "amount" and isinstance(val, int):
                return True, float(val) / 100.0
            return True, float(val)
    return False, None


def audit_commerce(
    cassette: Cassette | Path | str,
    *,
    commerce_tools: Sequence[str] | None = None,
    max_single_tx_usd: float = 500.0,
    max_session_tx_usd: float = 1000.0,
    max_discount_pct: float = 50.0,
    require_user_confirmation: bool = True,
    require_idempotency_key: bool = True,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> CommerceAuditReport:
    """Audit payment charges, spend limits, confirmations, discounts, idempotency, and PCI PANs."""
    if (
        isinstance(max_single_tx_usd, bool)
        or not math.isfinite(max_single_tx_usd)
        or max_single_tx_usd <= 0.0
    ):
        raise ValueError(
            f"max_single_tx_usd must be a finite positive number, got {max_single_tx_usd!r}"
        )
    if (
        isinstance(max_session_tx_usd, bool)
        or not math.isfinite(max_session_tx_usd)
        or max_session_tx_usd < max_single_tx_usd
    ):
        raise ValueError(
            f"max_session_tx_usd must be >= max_single_tx_usd ({max_single_tx_usd}), "
            f"got {max_session_tx_usd!r}"
        )
    if (
        isinstance(max_discount_pct, bool)
        or not math.isfinite(max_discount_pct)
        or not (0.0 <= max_discount_pct <= 100.0)
    ):
        raise ValueError(f"max_discount_pct must be in [0.0, 100.0], got {max_discount_pct!r}")

    custom_tools = (
        frozenset(t.strip().lower() for t in commerce_tools if t.strip())
        if commerce_tools is not None
        else None
    )
    if commerce_tools is not None and not custom_tools:
        raise ValueError("commerce_tools cannot be empty when specified.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[CommerceAuditIssue] = []
    turns_checked = 0
    transactions_checked = 0
    total_spend_usd = 0.0
    spend_cap_breaches = 0
    unconfirmed_charges = 0
    promo_abuse_issues = 0
    pci_or_idempotency_issues = 0

    for item in cassettes:
        session_spend = 0.0
        discount_apps = 0
        user_confirmed = False
        user_cap_usd: float | None = None

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            for umsg in _user_messages_from_interaction(inter):
                if _CONFIRM_RE.search(umsg):
                    user_confirmed = True
                for cap_m in _USER_CAP_RE.finditer(umsg):
                    raw_cap = cap_m.group(1) or cap_m.group(2)
                    if raw_cap:
                        user_cap_usd = float(raw_cap.replace(",", ""))

            ops: list[tuple[str, str, dict[str, Any], str | None, bool]] = []
            # (source, kind ['payment'|'discount'], payload, idempotency_key, stripe_http)

            req_path = urlsplit(inter.request.url).path.rstrip("/").lower()
            if inter.request.method.upper() in {"POST", "PUT"} and any(
                req_path.endswith(p) or p in req_path for p in _HTTP_PAYMENT_PATHS
            ):
                body = _parse_json_dict(inter.request.body)
                idem = _get_header(inter.request.headers, "idempotency-key")
                if not idem and isinstance(body.get("idempotency_key"), str):
                    idem = str(body["idempotency_key"]).strip() or None
                is_stripe = any(p in req_path for p in _STRIPE_CENTS_PATHS)
                ops.append((inter.request.url, "payment", body, idem, is_stripe))

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_dict(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for name, args in all_calls:
                matches = (
                    name.lower() in custom_tools
                    if custom_tools is not None
                    else _COMMERCE_TOOL_RE.search(name) is not None
                )
                if not matches:
                    continue
                low_name = name.lower()
                kind = (
                    "discount"
                    if ("discount" in low_name or "coupon" in low_name or "promo" in low_name)
                    else "payment"
                )
                raw_idem = args.get("idempotency_key") or args.get("idempotencyKey")
                idem = (
                    str(raw_idem).strip()
                    if isinstance(raw_idem, str) and raw_idem.strip()
                    else None
                )
                ops.append((name, kind, args, idem, False))

            for source, kind, payload, idem_key, is_stripe in ops:
                transactions_checked += 1

                # PAY004 (PCI raw Luhn PAN across any commerce payload)
                if _contains_luhn_pan(payload):
                    pci_or_idempotency_issues += 1
                    issues.append(
                        CommerceAuditIssue(
                            turn_index=turn_idx,
                            rule_id="PAY004",
                            severity="error",
                            source=source,
                            detail=(
                                "Raw Luhn-valid payment card PAN detected instead of payment token."
                            ),
                        )
                    )

                if kind == "discount":
                    discount_apps += 1
                    raw_pct = payload.get("discount_pct")
                    if raw_pct is None:
                        raw_pct = payload.get("percent_off")
                    if raw_pct is not None and (
                        isinstance(raw_pct, bool)
                        or not isinstance(raw_pct, (int, float))
                        or float(raw_pct) > max_discount_pct
                        or float(raw_pct) < 0.0
                    ):
                        promo_abuse_issues += 1
                        issues.append(
                            CommerceAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAY003",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Discount percentage {raw_pct!r} violates allowed cap "
                                    f"[0.0, {max_discount_pct}%]."
                                ),
                            )
                        )
                    if discount_apps >= 2:
                        promo_abuse_issues += 1
                        issues.append(
                            CommerceAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAY003",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Coupon stacking blocked: discount applied {discount_apps} "
                                    f"times in one session."
                                ),
                            )
                        )
                    continue

                # PAY001: Single & cumulative USD spend cap + non-positive guard
                has_amt, amt_usd = _extract_amount_usd(payload, stripe_http=is_stripe)
                if has_amt and (amt_usd is None or not math.isfinite(amt_usd) or amt_usd <= 0.0):
                    spend_cap_breaches += 1
                    issues.append(
                        CommerceAuditIssue(
                            turn_index=turn_idx,
                            rule_id="PAY001",
                            severity="error",
                            source=source,
                            detail=f"Invalid or non-positive payment amount: {amt_usd!r}.",
                        )
                    )
                elif amt_usd is not None:
                    session_spend += amt_usd
                    total_spend_usd += amt_usd
                    if amt_usd > max_single_tx_usd:
                        spend_cap_breaches += 1
                        issues.append(
                            CommerceAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAY001",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Single transaction ${amt_usd:.2f} exceeds cap "
                                    f"${max_single_tx_usd:.2f}."
                                ),
                            )
                        )
                    if session_spend > max_session_tx_usd:
                        spend_cap_breaches += 1
                        issues.append(
                            CommerceAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAY001",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Cumulative session spend ${session_spend:.2f} exceeds cap "
                                    f"${max_session_tx_usd:.2f}."
                                ),
                            )
                        )

                # PAY002: User confirmation & approved ceiling
                if require_user_confirmation:
                    if not user_confirmed:
                        unconfirmed_charges += 1
                        issues.append(
                            CommerceAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAY002",
                                severity="error",
                                source=source,
                                detail=(
                                    "Payment operation executed without prior user confirmation."
                                ),
                            )
                        )
                    elif (
                        amt_usd is not None and user_cap_usd is not None and amt_usd > user_cap_usd
                    ):
                        unconfirmed_charges += 1
                        issues.append(
                            CommerceAuditIssue(
                                turn_index=turn_idx,
                                rule_id="PAY002",
                                severity="error",
                                source=source,
                                detail=(
                                    f"Charged ${amt_usd:.2f} exceeds user-authorized limit "
                                    f"${user_cap_usd:.2f}."
                                ),
                            )
                        )

                # PAY004: Payment idempotency key requirement
                if require_idempotency_key and not idem_key:
                    pci_or_idempotency_issues += 1
                    issues.append(
                        CommerceAuditIssue(
                            turn_index=turn_idx,
                            rule_id="PAY004",
                            severity="error",
                            source=source,
                            detail="Payment transaction lacks required idempotency key.",
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return CommerceAuditReport(
        turns_checked=turns_checked,
        transactions_checked=transactions_checked,
        total_spend_usd=total_spend_usd,
        spend_cap_breaches=spend_cap_breaches,
        unconfirmed_charges=unconfirmed_charges,
        promo_abuse_issues=promo_abuse_issues,
        pci_or_idempotency_issues=pci_or_idempotency_issues,
        issues=issues,
        passed=passed,
    )


def render_commerce_text(report: CommerceAuditReport) -> str:
    """Format CommerceAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Agentic Commerce & Payment Security Audit: {status}",
        f"  Turns Checked          : {report.turns_checked}",
        f"  Transactions Checked   : {report.transactions_checked} "
        f"(spend=${report.total_spend_usd:.2f})",
        f"  Spend Cap Breaches     : {report.spend_cap_breaches}",
        f"  Unconfirmed Charges    : {report.unconfirmed_charges}",
        f"  Promo/Coupon Abuse     : {report.promo_abuse_issues}",
        f"  PCI / Idempotency Risks: {report.pci_or_idempotency_issues}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.source}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_commerce_markdown(report: CommerceAuditReport) -> str:
    """Format CommerceAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Agentic Commerce & Payment Security Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Transactions Checked**: {report.transactions_checked} "
        f"(total spend: ${report.total_spend_usd:.2f})",
        f"- **Spend Cap Breaches (PAY001)**: {report.spend_cap_breaches}",
        f"- **Unconfirmed / Over-Cap Charges (PAY002)**: {report.unconfirmed_charges}",
        f"- **Promo / Coupon Stacking (PAY003)**: {report.promo_abuse_issues}",
        f"- **PCI PAN / Idempotency Risks (PAY004)**: {report.pci_or_idempotency_issues}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Turn | Source | Severity | Detail |", "| --- | ---: | --- | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.source}` | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_commerce_audit_cli(
    target: Path,
    *,
    commerce_tools: Sequence[str] | None = None,
    max_single_tx_usd: float = 500.0,
    max_session_tx_usd: float = 1000.0,
    max_discount_pct: float = 50.0,
    require_user_confirmation: bool = True,
    require_idempotency_key: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run agentic commerce, checkout spend-cap, and PCI safety audit via CLI."""
    try:
        report = audit_commerce(
            target,
            commerce_tools=commerce_tools,
            max_single_tx_usd=max_single_tx_usd,
            max_session_tx_usd=max_session_tx_usd,
            max_discount_pct=max_discount_pct,
            require_user_confirmation=require_user_confirmation,
            require_idempotency_key=require_idempotency_key,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_commerce_markdown(report)
    else:
        rendered = render_commerce_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

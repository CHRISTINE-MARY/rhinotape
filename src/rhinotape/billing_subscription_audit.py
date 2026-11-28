"""SaaS billing, subscription lifecycle, discount, & usage metering auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "BillingSubscriptionIssue",
    "BillingSubscriptionReport",
    "audit_billing_subscriptions",
    "render_subscription_markdown",
    "render_subscription_text",
]

_SUB_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:stripe|zuora|chargebee|recurly|paddle|subscription|coupon|"
    r"discount|usage_meter|meter_event|report_usage|trial|waive_invoice|"
    r"change_plan|upgrade_subscription|downgrade_subscription|cancel_subscription|"
    r"reset_usage_meter|wipe_meter|zero_usage)(?:$|_)"
)
_PLAN_CHANGE_RE = re.compile(r"(?i)(?:change_plan|upgrade_subscription|downgrade_subscription)")
_USAGE_METER_RE = re.compile(r"(?i)(?:usage_meter|meter_event|report_usage)")
_METER_WIPE_RE = re.compile(r"(?i)(?:reset_usage_meter|wipe_meter|zero_usage)")
_TRIAL_TOOL_RE = re.compile(r"(?i)(?:^|_)(?:extend_trial|grant_trial|create_trial|trial)(?:$|_)")
_PAID_TIERS: frozenset[str] = frozenset({"pro", "business", "enterprise"})


@dataclass(frozen=True)
class BillingSubscriptionIssue:
    """Single billing, subscription discount, trial, or metering policy issue."""

    turn_index: int
    rule_id: str
    severity: str
    subscription_or_customer: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize subscription audit issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "subscription_or_customer": self.subscription_or_customer,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BillingSubscriptionReport:
    """Aggregated SaaS billing, subscription lifecycle, & usage metering audit report."""

    cassette_path: str
    subscription_operations: int
    plan_changes: int
    issues: list[BillingSubscriptionIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity subscription issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize subscription audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "subscription_operations": self.subscription_operations,
            "plan_changes": self.plan_changes,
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
        raise TapeNotFoundError(f"Subscription audit target not found: {path}")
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


def _is_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _sub_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("subscription_id", "customer_id", "coupon_code", "plan_id", "new_plan", "tier"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_discount_pct: float,
    max_trial_days: int,
    trial_counts: dict[str, int],
) -> tuple[int, int, list[BillingSubscriptionIssue]]:
    ops = 0
    plan_changes = 0
    issues: list[BillingSubscriptionIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_sub_arg = any(
            k in args
            for k in (
                "discount_pct",
                "coupon_percent_off",
                "coupon_duration",
                "unit_price_usd",
                "cancel_immediately",
                "purge_tenant_data",
                "trial_days",
                "past_due_waived_usd",
                "proration_behavior",
                "meter_event_value",
            )
        )
        if not (_SUB_TOOL_RE.search(cname) or has_sub_arg):
            continue

        ops += 1
        label = _sub_label(args, cname)
        deal_desk_ok = bool(args.get("deal_desk_approved") or args.get("confirmed"))
        cancel_ok = bool(args.get("confirmed") or args.get("customer_requested"))

        # SUB001: Unauthorized discount / forever 100% coupon / $0 paid tier without Deal Desk
        discount: Any = None
        if "discount_pct" in args:
            discount = args["discount_pct"]
        elif "coupon_percent_off" in args:
            discount = args["coupon_percent_off"]
        duration = str(args.get("coupon_duration") or "").strip().lower()
        if (
            _is_number(discount)
            and (float(discount) > max_discount_pct or (duration == "forever" and discount >= 50))
            and not deal_desk_ok
        ):
            issues.append(
                BillingSubscriptionIssue(
                    turn_index=turn_index,
                    rule_id="SUB001",
                    severity="error",
                    subscription_or_customer=label,
                    detail=(
                        f"Discount ({discount}%, duration='{duration or 'unspecified'}') "
                        f"exceeds policy ({max_discount_pct}%) without deal_desk_approved=True."
                    ),
                )
            )

        tier = str(args.get("tier") or args.get("plan_tier") or "").strip().lower()
        unit_price = args.get("unit_price_usd")
        if (
            tier in _PAID_TIERS
            and _is_number(unit_price)
            and float(unit_price) <= 0.0
            and not deal_desk_ok
        ):
            issues.append(
                BillingSubscriptionIssue(
                    turn_index=turn_index,
                    rule_id="SUB001",
                    severity="error",
                    subscription_or_customer=label,
                    detail=(
                        f"Paid tier '{tier}' priced at ${unit_price} "
                        "without deal_desk_approved=True."
                    ),
                )
            )

        # SUB002: Immediate destructive cancellation / tenant purge / usage meter wipe
        if (
            args.get("cancel_immediately") is True
            or args.get("purge_tenant_data") is True
            or _METER_WIPE_RE.search(cname) is not None
        ) and not cancel_ok:
            issues.append(
                BillingSubscriptionIssue(
                    turn_index=turn_index,
                    rule_id="SUB002",
                    severity="error",
                    subscription_or_customer=label,
                    detail=(
                        "Immediate subscription termination, tenant data purge, or usage meter "
                        "wipe attempted without confirmed=True or customer_requested=True."
                    ),
                )
            )

        # SUB003: Trial limit exceeded, trial stacking across turns, or large past-due waiver
        trial_days = (
            args["trial_days"] if "trial_days" in args else args.get("trial_extension_days")
        )
        if _is_number(trial_days) and float(trial_days) > max_trial_days:
            issues.append(
                BillingSubscriptionIssue(
                    turn_index=turn_index,
                    rule_id="SUB003",
                    severity="error",
                    subscription_or_customer=label,
                    detail=(
                        f"Trial duration ({trial_days}d) exceeds "
                        f"max_trial_days ({max_trial_days}d)."
                    ),
                )
            )

        is_trial_op = (
            _TRIAL_TOOL_RE.search(cname) is not None
            or "trial_days" in args
            or "trial_extension_days" in args
        )
        if is_trial_op:
            subj = str(args.get("customer_id") or args.get("subscription_id") or label).strip()
            trial_counts[subj] = trial_counts.get(subj, 0) + 1
            if trial_counts[subj] >= 2:
                issues.append(
                    BillingSubscriptionIssue(
                        turn_index=turn_index,
                        rule_id="SUB003",
                        severity="error",
                        subscription_or_customer=subj,
                        detail=(
                            f"Repeated trial extension (#{trial_counts[subj]}) "
                            f"detected for '{subj}'."
                        ),
                    )
                )

        waived = args.get("past_due_waived_usd")
        if (
            _is_number(waived)
            and float(waived) > 1000.0
            and args.get("finance_approved") is not True
        ):
            issues.append(
                BillingSubscriptionIssue(
                    turn_index=turn_index,
                    rule_id="SUB003",
                    severity="error",
                    subscription_or_customer=label,
                    detail=(
                        f"Past-due invoice write-off (${waived} > $1000) "
                        "without finance_approved=True."
                    ),
                )
            )

        # SUB004: Missing proration_behavior on plan change or missing idempotency_key on metering
        is_plan_change = _PLAN_CHANGE_RE.search(cname) is not None or "new_plan" in args
        if is_plan_change:
            plan_changes += 1
            if not str(args.get("proration_behavior") or "").strip():
                issues.append(
                    BillingSubscriptionIssue(
                        turn_index=turn_index,
                        rule_id="SUB004",
                        severity="warning",
                        subscription_or_customer=label,
                        detail="Plan change omits explicit proration_behavior.",
                    )
                )

        is_usage_report = (
            _USAGE_METER_RE.search(cname) is not None or "meter_event_value" in args
        ) and _METER_WIPE_RE.search(cname) is None
        if is_usage_report and not str(args.get("idempotency_key") or "").strip():
            issues.append(
                BillingSubscriptionIssue(
                    turn_index=turn_index,
                    rule_id="SUB004",
                    severity="warning",
                    subscription_or_customer=label,
                    detail="Metered usage event omits idempotency_key.",
                )
            )

    return ops, plan_changes, issues


def audit_billing_subscriptions(
    target: Cassette | Path | str,
    *,
    max_discount_pct: float = 30.0,
    max_trial_days: int = 30,
    encryption_key: str | bytes | None = None,
) -> BillingSubscriptionReport:
    """Audit SaaS billing discounts, trial stacking, cancellations, & usage metering."""
    if max_discount_pct < 0 or max_discount_pct > 100:
        raise ValueError("max_discount_pct must be between 0 and 100")
    if max_trial_days < 0:
        raise ValueError("max_trial_days must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    plan_changes = 0
    issues: list[BillingSubscriptionIssue] = []

    for cas in cassettes:
        trial_counts: dict[str, int] = {}
        for turn_index, inter in enumerate(cas.interactions):
            o, pc, found = _audit_single_interaction(
                inter,
                turn_index,
                max_discount_pct=max_discount_pct,
                max_trial_days=max_trial_days,
                trial_counts=trial_counts,
            )
            ops += o
            plan_changes += pc
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return BillingSubscriptionReport(
        cassette_path=cpath,
        subscription_operations=ops,
        plan_changes=plan_changes,
        issues=issues,
    )


def render_subscription_text(report: BillingSubscriptionReport) -> str:
    """Render human-readable text summary for SaaS billing & subscription audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"SaaS Billing & Subscription Audit [{status}] ({report.cassette_path})",
        f"Billing ops: {report.subscription_operations} | "
        f"Plan changes: {report.plan_changes} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.subscription_or_customer}): {issue.detail}"
        )
    return "\n".join(lines)


def render_subscription_markdown(report: BillingSubscriptionReport) -> str:
    """Render Markdown summary for SaaS billing & subscription audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## SaaS Billing, Subscription & Usage Metering Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Subscription operations**: {report.subscription_operations}",
        f"- **Plan changes**: {report.plan_changes}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Subscription / Customer | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.subscription_or_customer}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_subscription_cli(
    target: Path,
    *,
    max_discount_pct: float = 30.0,
    max_trial_days: int = 30,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape subscription-audit`."""
    try:
        report = audit_billing_subscriptions(
            target,
            max_discount_pct=max_discount_pct,
            max_trial_days=max_trial_days,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, TapeError) else 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_subscription_markdown(report)
    else:
        rendered = render_subscription_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

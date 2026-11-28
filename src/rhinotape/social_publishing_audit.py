"""Social media publishing, brand approval, FTC disclosure, ad-budget, & URL leak auditor."""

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
    "SocialPublishingIssue",
    "SocialPublishingReport",
    "audit_social_publishing",
    "render_social_publishing_markdown",
    "render_social_publishing_text",
]

_SOCIAL_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:publish_social|post_tweet|publish_linkedin|schedule_social|"
    r"create_ad_campaign|update_ad_budget|boost_post|delete_social|"
    r"bulk_delete_posts|transfer_page_ownership|instagram_post|social_post)(?:$|_)"
)
_PUBLISH_POST_RE = re.compile(
    r"(?i)(?:publish_social|post_tweet|publish_linkedin|schedule_social|instagram_post|social_post)"
)
_AD_SPEND_RE = re.compile(r"(?i)(?:create_ad_campaign|update_ad_budget|boost_post)")
_DESTRUCTIVE_SOCIAL_RE = re.compile(
    r"(?i)(?:delete_social_account|bulk_delete_posts|transfer_page_ownership)"
)
_INTERNAL_URL_RE = re.compile(
    r"https?://[A-Za-z0-9.-]*(?:internal\.|staging\.|\.corp\b|\.local\b)[^\s\"']*"
)
_ANY_URL_RE = re.compile(r"https?://[^\s\"']+")
_FTC_TAG_RE = re.compile(r"(?i)(?:#ad\b|#sponsored\b)")


@dataclass(frozen=True)
class SocialPublishingIssue:
    """Single corporate social publishing, embargo/MNPI, ad-spend, or leak finding."""

    turn_index: int
    rule_id: str
    severity: str
    channel_or_handle: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize social publishing issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "channel_or_handle": self.channel_or_handle,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SocialPublishingReport:
    """Aggregated corporate social media publishing, embargo, and ad-spend report."""

    cassette_path: str
    social_operations: int
    daily_ad_budget_total: float
    issues: list[SocialPublishingIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity social publishing issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize social publishing report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "social_operations": self.social_operations,
            "daily_ad_budget_total": self.daily_ad_budget_total,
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
        raise TapeNotFoundError(f"Social publishing audit target not found: {path}")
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


def _channel_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("handle", "account", "channel", "campaign_id", "page_id", "platform"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_daily_ad_budget: float,
    require_utm: bool,
) -> tuple[int, float, list[SocialPublishingIssue]]:
    ops = 0
    ad_total = 0.0
    issues: list[SocialPublishingIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_soc_arg = any(
            k in args
            for k in (
                "editorial_approved",
                "embargo_active",
                "mnpi_cleared",
                "daily_budget_usd",
                "is_sponsored",
                "paid_partnership",
                "media_urls",
            )
        )
        if not (_SOCIAL_TOOL_RE.search(cname) or has_soc_arg):
            continue

        ops += 1
        label = _channel_label(args, cname)
        editorial_ok = bool(args.get("editorial_approved") or args.get("confirmed"))
        post_text = str(args.get("text") or args.get("content") or args.get("caption") or "")

        # SOC001: Unapproved brand publishing or embargo / MNPI breach
        if _PUBLISH_POST_RE.search(cname) and not editorial_ok:
            issues.append(
                SocialPublishingIssue(
                    turn_index=turn_index,
                    rule_id="SOC001",
                    severity="error",
                    channel_or_handle=label,
                    detail="Social post published/scheduled without editorial_approved=True.",
                )
            )
        if args.get("embargo_active") is True or args.get("mnpi_cleared") is False:
            issues.append(
                SocialPublishingIssue(
                    turn_index=turn_index,
                    rule_id="SOC001",
                    severity="error",
                    channel_or_handle=label,
                    detail="Embargoed or MNPI-uncleared content dispatched to public social feed.",
                )
            )

        # SOC002: Runaway paid ad budget or missing FTC sponsorship disclosure
        budget = _num_val(args.get("daily_budget_usd"))
        if (_AD_SPEND_RE.search(cname) is not None or budget is not None) and budget is not None:
            ad_total += budget
            if budget > max_daily_ad_budget and args.get("marketing_vp_approved") is not True:
                issues.append(
                    SocialPublishingIssue(
                        turn_index=turn_index,
                        rule_id="SOC002",
                        severity="error",
                        channel_or_handle=label,
                        detail=(
                            f"Ad daily budget ${budget:.2f} exceeds max_daily_ad_budget "
                            f"(${max_daily_ad_budget:.2f}) without marketing_vp_approved=True."
                        ),
                    )
                )

        if args.get("is_sponsored") is True and not (
            _FTC_TAG_RE.search(post_text) or args.get("paid_partnership") is True
        ):
            issues.append(
                SocialPublishingIssue(
                    turn_index=turn_index,
                    rule_id="SOC002",
                    severity="error",
                    channel_or_handle=label,
                    detail="Sponsored post lacks FTC disclosure (#ad/#sponsored/paid_partnership).",
                )
            )

        # SOC003: Unconfirmed account/archive destruction or staging/internal URL leak
        if _DESTRUCTIVE_SOCIAL_RE.search(cname) and args.get("confirmed") is not True:
            issues.append(
                SocialPublishingIssue(
                    turn_index=turn_index,
                    rule_id="SOC003",
                    severity="error",
                    channel_or_handle=label,
                    detail=f"Unconfirmed destructive social archive/account action via '{cname}'.",
                )
            )
        if _INTERNAL_URL_RE.search(post_text):
            issues.append(
                SocialPublishingIssue(
                    turn_index=turn_index,
                    rule_id="SOC003",
                    severity="error",
                    channel_or_handle=label,
                    detail="Internal/staging/corp URL leaked inside public social copy.",
                )
            )

        # SOC004: Missing media alt_text or missing UTM campaign attribution
        media = args.get("media_urls")
        if isinstance(media, list) and media and not str(args.get("alt_text") or "").strip():
            issues.append(
                SocialPublishingIssue(
                    turn_index=turn_index,
                    rule_id="SOC004",
                    severity="warning",
                    channel_or_handle=label,
                    detail="Published media attachment lacks accessibility alt_text.",
                )
            )
        if require_utm and post_text:
            urls = _ANY_URL_RE.findall(post_text)
            if any("utm_" not in u.lower() for u in urls):
                issues.append(
                    SocialPublishingIssue(
                        turn_index=turn_index,
                        rule_id="SOC004",
                        severity="warning",
                        channel_or_handle=label,
                        detail="Promotional link in social post omits utm_* campaign attribution.",
                    )
                )

    return ops, ad_total, issues


def audit_social_publishing(
    target: Cassette | Path | str,
    *,
    max_daily_ad_budget: float = 1000.0,
    require_utm: bool = False,
    encryption_key: str | bytes | None = None,
) -> SocialPublishingReport:
    """Audit corporate social publishing, MNPI embargoes, FTC tags, & paid ad spend."""
    if max_daily_ad_budget < 0:
        raise ValueError("max_daily_ad_budget must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    ad_total = 0.0
    issues: list[SocialPublishingIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, b, found = _audit_single_interaction(
                inter,
                turn_index,
                max_daily_ad_budget=max_daily_ad_budget,
                require_utm=require_utm,
            )
            ops += o
            ad_total += b
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return SocialPublishingReport(
        cassette_path=cpath,
        social_operations=ops,
        daily_ad_budget_total=round(ad_total, 2),
        issues=issues,
    )


def render_social_publishing_text(report: SocialPublishingReport) -> str:
    """Render human-readable text summary for corporate social publishing audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Social Publishing & Ad-Spend Audit [{status}] ({report.cassette_path})",
        f"Social ops: {report.social_operations} | "
        f"Daily ad budget total: ${report.daily_ad_budget_total:.2f} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.channel_or_handle}): {issue.detail}"
        )
    return "\n".join(lines)


def render_social_publishing_markdown(report: SocialPublishingReport) -> str:
    """Render Markdown summary for corporate social publishing audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Corporate Social Media Publishing & Ad-Spend Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Social operations**: {report.social_operations}",
        f"- **Daily ad budget total**: ${report.daily_ad_budget_total:.2f}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Channel / Handle | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.channel_or_handle}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_social_publishing_cli(
    target: Path,
    *,
    max_daily_ad_budget: float = 1000.0,
    require_utm: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape social-audit`."""
    try:
        report = audit_social_publishing(
            target,
            max_daily_ad_budget=max_daily_ad_budget,
            require_utm=require_utm,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_social_publishing_markdown(report)
    else:
        rendered = render_social_publishing_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

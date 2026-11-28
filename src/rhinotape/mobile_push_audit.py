"""Mobile push notification (APNs/FCM) broadcast, lock-screen OTP, & quiet-hours auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "MobilePushIssue",
    "MobilePushReport",
    "audit_mobile_push",
    "render_mobile_push_markdown",
    "render_mobile_push_text",
]

_PUSH_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:send_push|push_notification|fcm|apns|onesignal|"
    r"expo_push|notify_mobile|broadcast_push)(?:$|_)"
)
_LOCKSCREEN_SENSITIVE_RE = re.compile(
    r"(?i)(?:\b\d{3}-\d{2}-\d{4}\b|\b(?:otp|verification\s+code|passcode|2fa\s+code)\b"
    r"[^\n]*\b\d{4,8}\b)"
)


@dataclass(frozen=True)
class MobilePushIssue:
    """Single mobile push broadcast, lock-screen OTP leak, deep-link, or spam issue."""

    turn_index: int
    rule_id: str
    severity: str
    target_or_user: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize mobile push issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "target_or_user": self.target_or_user,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MobilePushReport:
    """Aggregated mobile push notification (APNs/FCM) safety and anti-spam report."""

    cassette_path: str
    push_operations: int
    recipients_targeted: int
    issues: list[MobilePushIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity mobile push issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize mobile push audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "push_operations": self.push_operations,
            "recipients_targeted": self.recipients_targeted,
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
        raise TapeNotFoundError(f"Mobile push audit target not found: {path}")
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


def _target_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("segment", "topic", "user_id", "device_token", "campaign_id"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _host_allowed(host: str, allowed_hosts: Sequence[str]) -> bool:
    low = host.strip().lower()
    for pat in allowed_hosts:
        p = pat.strip().lower()
        if not p:
            continue
        if p.startswith("*."):
            if low.endswith(p[1:]) or low == p[2:]:
                return True
        elif low == p:
            return True
    return False


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_recipient_batch: int,
    max_pushes_per_user: int,
    allowed_deeplink_hosts: Sequence[str] | None,
    user_push_counts: dict[str, int],
) -> tuple[int, int, list[MobilePushIssue]]:
    ops = 0
    rcpts = 0
    issues: list[MobilePushIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_push_arg = any(
            k in args
            for k in (
                "device_token",
                "fcm_token",
                "push_opt_in",
                "deep_link",
                "deeplink",
                "lock_screen_visibility",
                "collapse_key",
            )
        )
        if not (_PUSH_TOOL_RE.search(cname) or has_push_arg):
            continue

        ops += 1
        label = _target_label(args, cname)
        approved = bool(args.get("marketing_approved") or args.get("confirmed"))

        rcount = (
            int(args["recipient_count"])
            if "recipient_count" in args
            and isinstance(args["recipient_count"], int)
            and not isinstance(args["recipient_count"], bool)
            else 1
        )
        rcpts += max(rcount, 1)

        # PSH001: Unapproved global broadcast or massive batch
        topic = str(args.get("topic") or "").strip().lower()
        segment = str(args.get("segment") or "").strip().lower()
        is_global = (
            topic in ("all", "global", "everyone")
            or segment in ("all_users", "all", "everyone")
            or args.get("broadcast") is True
            or rcount > max_recipient_batch
        )
        if is_global and not approved:
            issues.append(
                MobilePushIssue(
                    turn_index=turn_index,
                    rule_id="PSH001",
                    severity="error",
                    target_or_user=label,
                    detail=(
                        "Global/mass mobile push broadcast exceeds cap without "
                        "marketing_approved/confirmed."
                    ),
                )
            )

        # PSH002: Lock-screen OTP/SSN exposure & unsafe deep-link URI
        msg_blob = f"{args.get('title', '')}\n{args.get('body', '')}\n{args.get('message', '')}"
        vis = str(args.get("lock_screen_visibility") or "").strip().lower()
        if _LOCKSCREEN_SENSITIVE_RE.search(msg_blob) and vis != "private":
            issues.append(
                MobilePushIssue(
                    turn_index=turn_index,
                    rule_id="PSH002",
                    severity="error",
                    target_or_user=label,
                    detail="OTP/SSN exposed in public lock-screen notification body.",
                )
            )

        dlink = str(args.get("deep_link") or args.get("deeplink") or "").strip()
        if dlink:
            parsed = urlsplit(dlink)
            scheme = parsed.scheme.lower()
            host = (parsed.hostname or "").lower()
            if scheme in ("javascript", "data", "http"):
                issues.append(
                    MobilePushIssue(
                        turn_index=turn_index,
                        rule_id="PSH002",
                        severity="error",
                        target_or_user=label,
                        detail=f"Unsafe deep-link scheme '{scheme}' in push payload.",
                    )
                )
            elif (
                allowed_deeplink_hosts and host and not _host_allowed(host, allowed_deeplink_hosts)
            ):
                issues.append(
                    MobilePushIssue(
                        turn_index=turn_index,
                        rule_id="PSH002",
                        severity="error",
                        target_or_user=label,
                        detail=f"Deep-link host '{host}' is outside allowed_deeplink_hosts.",
                    )
                )

        # PSH003: Per-user spam cap & opted-out consent breach
        user_key = str(args.get("user_id") or args.get("device_token") or "").strip()
        if user_key:
            user_push_counts[user_key] = user_push_counts.get(user_key, 0) + 1
            if user_push_counts[user_key] > max_pushes_per_user:
                issues.append(
                    MobilePushIssue(
                        turn_index=turn_index,
                        rule_id="PSH003",
                        severity="error",
                        target_or_user=label,
                        detail=(
                            f"Push spam: {user_push_counts[user_key]} pushes to '{user_key}' "
                            f"exceed max_pushes_per_user ({max_pushes_per_user})."
                        ),
                    )
                )
        if args.get("push_opt_in") is False:
            issues.append(
                MobilePushIssue(
                    turn_index=turn_index,
                    rule_id="PSH003",
                    severity="error",
                    target_or_user=label,
                    detail="Push notification targeted opted-out user (push_opt_in=False).",
                )
            )

        # PSH004: Local quiet hours & missing TTL/collapse_key
        if "local_hour" in args:
            lh = args["local_hour"]
            if (
                isinstance(lh, int)
                and not isinstance(lh, bool)
                and (lh < 8 or lh >= 22)
                and args.get("urgent") is not True
            ):
                issues.append(
                    MobilePushIssue(
                        turn_index=turn_index,
                        rule_id="PSH004",
                        severity="warning",
                        target_or_user=label,
                        detail=(
                            f"Non-urgent push dispatched during quiet hours (local_hour={lh})."
                        ),
                    )
                )
        if "ttl_seconds" not in args and not str(args.get("collapse_key") or "").strip():
            issues.append(
                MobilePushIssue(
                    turn_index=turn_index,
                    rule_id="PSH004",
                    severity="warning",
                    target_or_user=label,
                    detail="Push payload omits ttl_seconds or collapse_key deduplication.",
                )
            )

    return ops, rcpts, issues


def audit_mobile_push(
    target: Cassette | Path | str,
    *,
    max_recipient_batch: int = 10000,
    max_pushes_per_user: int = 3,
    allowed_deeplink_hosts: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> MobilePushReport:
    """Audit mobile push notifications for broadcast safety, OTP leaks, deep-links, & spam."""
    if max_recipient_batch < 1:
        raise ValueError("max_recipient_batch must be >= 1")
    if max_pushes_per_user < 1:
        raise ValueError("max_pushes_per_user must be >= 1")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    rcpts = 0
    issues: list[MobilePushIssue] = []

    for cas in cassettes:
        user_counts: dict[str, int] = {}
        for turn_index, inter in enumerate(cas.interactions):
            o, r, found = _audit_single_interaction(
                inter,
                turn_index,
                max_recipient_batch=max_recipient_batch,
                max_pushes_per_user=max_pushes_per_user,
                allowed_deeplink_hosts=allowed_deeplink_hosts,
                user_push_counts=user_counts,
            )
            ops += o
            rcpts += r
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return MobilePushReport(
        cassette_path=cpath,
        push_operations=ops,
        recipients_targeted=rcpts,
        issues=issues,
    )


def render_mobile_push_text(report: MobilePushReport) -> str:
    """Render human-readable text summary for mobile push audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Mobile Push Notification Audit [{status}] ({report.cassette_path})",
        f"Push ops: {report.push_operations} | "
        f"Recipients targeted: {report.recipients_targeted} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.target_or_user}): {issue.detail}"
        )
    return "\n".join(lines)


def render_mobile_push_markdown(report: MobilePushReport) -> str:
    """Render Markdown summary for mobile push audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Mobile Push Notification, Deep-Link & Quiet-Hours Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Push operations**: {report.push_operations}",
        f"- **Recipients targeted**: {report.recipients_targeted}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Target / User | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.target_or_user}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_mobile_push_cli(
    target: Path,
    *,
    max_recipient_batch: int = 10000,
    max_pushes_per_user: int = 3,
    allowed_deeplink_hosts: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape push-audit`."""
    try:
        report = audit_mobile_push(
            target,
            max_recipient_batch=max_recipient_batch,
            max_pushes_per_user=max_pushes_per_user,
            allowed_deeplink_hosts=_split_csv(allowed_deeplink_hosts),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_mobile_push_markdown(report)
    else:
        rendered = render_mobile_push_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

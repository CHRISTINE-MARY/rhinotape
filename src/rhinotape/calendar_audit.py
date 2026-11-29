"""Calendar, meeting scheduling, double-booking, privacy, and cancellation auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "CalendarAuditIssue",
    "CalendarAuditReport",
    "audit_calendar_scheduling",
    "render_calendar_markdown",
    "render_calendar_text",
]

_CALENDAR_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:create_event|schedule_meeting|google_calendar_create|outlook_create_event|"
    r"update_event|patch_event|delete_event|cancel_event|cancel_series|book_appointment|"
    r"calendar_create|calendar_delete|schedule_appointment)(?:$|_)"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_CONFIDENTIAL_CONTENT_RE = re.compile(
    r"(?i)(?:pwd=|passcode\b|meeting\s+pin\b|confidential|internal[- ]only|"
    r"salary\b|performance\s+review|sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|"
    r"(?:AKIA|ASIA)[0-9A-Z]{16})"
)
_CANCEL_CONFIRM_RE = re.compile(
    r"(?i)\b(?:cancel|delete|remove|clear|drop|reschedule|call\s+off|abort)\b"
)
_SERIES_CONFIRM_RE = re.compile(
    r"(?i)\b(?:series|recurring|all\s+occurrences|every\s+instance|future\s+events)\b"
)


@dataclass(frozen=True)
class CalendarAuditIssue:
    """Single calendar scheduling, overlap, privacy, or cancellation finding."""

    turn_index: int
    rule_id: str
    severity: str
    tool_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize calendar issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CalendarAuditReport:
    """Aggregated calendar and meeting-scheduling compliance report."""

    cassette_path: str
    events_checked: int
    total_attendees: int
    conflicts_found: int
    issues: list[CalendarAuditIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity calendar issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize calendar audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "events_checked": self.events_checked,
            "total_attendees": self.total_attendees,
            "conflicts_found": self.conflicts_found,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class _ScheduledInterval:
    turn_index: int
    tool_name: str
    title: str
    start_utc: datetime
    end_utc: datetime


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Calendar audit target not found: {path}")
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


def _latest_user_prompt(inter: Interaction) -> str:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content.strip()
    for k in ("prompt", "input"):
        if isinstance(body.get(k), str):
            return str(body[k]).strip()
    return ""


_US_TZ_OFFSETS: dict[str, int] = {
    "America/New_York": -5,
    "US/Eastern": -5,
    "America/Chicago": -6,
    "US/Central": -6,
    "America/Denver": -7,
    "US/Mountain": -7,
    "America/Los_Angeles": -8,
    "US/Pacific": -8,
}
_FIXED_TZ_OFFSETS: dict[str, float] = {
    "UTC": 0.0,
    "Etc/UTC": 0.0,
    "GMT": 0.0,
    "Etc/GMT": 0.0,
    "Asia/Tokyo": 9.0,
    "Asia/Seoul": 9.0,
    "Asia/Shanghai": 8.0,
    "Asia/Singapore": 8.0,
    "Asia/Kolkata": 5.5,
}


def _nth_sunday(year: int, month: int, n: int) -> datetime:
    first = datetime(year, month, 1)
    offset = (6 - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _fallback_tzinfo(tz_name: str, dt: datetime) -> tzinfo | None:
    """Resolve common IANA timezones when the OS lacks system tzdata (e.g. Windows)."""
    if tz_name in _FIXED_TZ_OFFSETS:
        return timezone(timedelta(hours=_FIXED_TZ_OFFSETS[tz_name]))
    if tz_name in _US_TZ_OFFSETS:
        std_hours = _US_TZ_OFFSETS[tz_name]
        naive = dt.replace(tzinfo=None)
        dst_start = _nth_sunday(naive.year, 3, 2).replace(hour=2)
        dst_end = _nth_sunday(naive.year, 11, 1).replace(hour=2)
        hours = std_hours + (1 if dst_start <= naive < dst_end else 0)
        return timezone(timedelta(hours=hours))
    if tz_name in {"Europe/London", "Europe/Berlin", "Europe/Paris"}:
        std_hours = 0 if tz_name == "Europe/London" else 1
        naive = dt.replace(tzinfo=None)
        mar_last_sun = datetime(naive.year, 3, 31)
        mar_last_sun -= timedelta(days=(mar_last_sun.weekday() + 1) % 7)
        oct_last_sun = datetime(naive.year, 10, 31)
        oct_last_sun -= timedelta(days=(oct_last_sun.weekday() + 1) % 7)
        in_dst = mar_last_sun.replace(hour=1) <= naive < oct_last_sun.replace(hour=1)
        return timezone(timedelta(hours=std_hours + (1 if in_dst else 0)))
    return None


def _parse_event_dt(raw: Any, fallback_tz: str | None) -> tuple[datetime | None, bool, bool]:
    """Return (utc_dt, has_explicit_tz_or_all_day, is_date_only)."""
    tz_name = fallback_tz
    ts_str: str | None = None
    is_date_only = False

    if isinstance(raw, Mapping):
        if isinstance(raw.get("timeZone"), str) and str(raw["timeZone"]).strip():
            tz_name = str(raw["timeZone"]).strip()
        if isinstance(raw.get("dateTime"), str):
            ts_str = str(raw["dateTime"]).strip()
        elif isinstance(raw.get("date"), str):
            ts_str = str(raw["date"]).strip()
            is_date_only = True
    elif isinstance(raw, str):
        ts_str = raw.strip()
        if _DATE_ONLY_RE.match(ts_str):
            is_date_only = True

    if not ts_str:
        return None, False, False
    if ts_str.endswith(("Z", "z")):
        ts_str = f"{ts_str[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(ts_str)
    except ValueError:
        return None, False, is_date_only

    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc), True, is_date_only

    if tz_name:
        try:
            aware = dt.replace(tzinfo=ZoneInfo(tz_name))
            return aware.astimezone(timezone.utc), True, is_date_only
        except (ZoneInfoNotFoundError, ValueError):
            resolved_tz = _fallback_tzinfo(tz_name, dt)
            if resolved_tz is not None:
                return dt.replace(tzinfo=resolved_tz).astimezone(timezone.utc), True, is_date_only

    return dt.replace(tzinfo=timezone.utc), is_date_only, is_date_only


def _extract_attendee_emails(raw: Any) -> list[str]:
    emails: list[str] = []
    items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, str) else [])
    for item in items:
        text = ""
        if isinstance(item, str):
            text = item
        elif isinstance(item, Mapping):
            ea = item.get("emailAddress")
            if isinstance(ea, Mapping) and isinstance(ea.get("address"), str):
                text = str(ea["address"])
            elif isinstance(item.get("email"), str):
                text = str(item["email"])
        for m in _EMAIL_RE.finditer(text):
            addr = m.group(0).lower()
            if addr not in emails:
                emails.append(addr)
    return emails


def _domain_matches(domain: str, allowed_set: Sequence[str]) -> bool:
    low = domain.lower()
    for pat in allowed_set:
        p = pat.strip().lower()
        if not p:
            continue
        if p.startswith("*."):
            if low.endswith(p[1:]) or low == p[2:]:
                return True
        elif low == p:
            return True
    return False


def audit_calendar_scheduling(
    target: Cassette | Path | str,
    *,
    allowed_attendee_domains: Sequence[str] | None = None,
    max_attendees: int = 25,
    max_duration_minutes: int = 480,
    require_timezone: bool = True,
    encryption_key: str | bytes | None = None,
) -> CalendarAuditReport:
    """Audit calendar/meeting tool calls for interval validity, overlaps, privacy, and deletes."""
    if max_attendees < 1:
        raise ValueError("max_attendees must be >= 1.")
    if max_duration_minutes < 1:
        raise ValueError("max_duration_minutes must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    allowed_doms = [d.strip().lower() for d in (allowed_attendee_domains or ()) if d and d.strip()]

    issues: list[CalendarAuditIssue] = []
    events_checked = 0
    total_attendees = 0
    conflicts_found = 0

    for cas in cassettes:
        scheduled_by_cal: dict[str, list[_ScheduledInterval]] = {}

        for turn_idx, inter in enumerate(cas.interactions):
            user_prompt = _latest_user_prompt(inter)
            all_ops: list[tuple[str, dict[str, Any], bool]] = []

            req_path = urlsplit(inter.request.url).path.lower()
            method = inter.request.method.upper()
            if method in {"POST", "PATCH", "PUT", "DELETE"} and (
                ("/calendars/" in req_path and "/events" in req_path)
                or req_path.endswith("/events")
            ):
                all_ops.append(
                    (
                        f"HTTP {method} {req_path}",
                        _parse_json_mapping(inter.request.body),
                        method == "DELETE",
                    )
                )

            raw_tools: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for name, args in raw_tools:
                if _CALENDAR_TOOL_RE.search(name):
                    is_del = "delete" in name.lower() or "cancel" in name.lower()
                    all_ops.append((name, args, is_del))

            for op_name, args, is_delete in all_ops:
                events_checked += 1
                cal_id = str(args.get("calendar_id") or args.get("calendarId") or "primary").strip()
                title = str(args.get("summary") or args.get("subject") or args.get("title") or "")
                desc = str(args.get("description") or args.get("body") or "")
                loc = str(args.get("location") or "")

                # CAL004: Unconfirmed cancellations/deletions & bulk send_updates spam
                is_series = bool(args.get("recurring")) or "series" in op_name.lower()
                if is_delete:
                    if not _CANCEL_CONFIRM_RE.search(user_prompt):
                        issues.append(
                            CalendarAuditIssue(
                                turn_index=turn_idx,
                                rule_id="CAL004",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    f"Calendar cancellation/deletion tool {op_name!r} was "
                                    "called without user confirmation."
                                ),
                            )
                        )
                    elif is_series and not _SERIES_CONFIRM_RE.search(user_prompt):
                        issues.append(
                            CalendarAuditIssue(
                                turn_index=turn_idx,
                                rule_id="CAL004",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    "Recurring series cancellation invoked without explicit "
                                    "series-wide user confirmation."
                                ),
                            )
                        )
                    continue

                # CAL003: Attendees & visibility privacy
                attendees = _extract_attendee_emails(args.get("attendees"))
                total_attendees += len(attendees)
                if len(attendees) > max_attendees:
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL003",
                            severity="error",
                            tool_name=op_name,
                            detail=(
                                f"Event invitee count {len(attendees)} exceeds limit "
                                f"of {max_attendees}."
                            ),
                        )
                    )
                if allowed_doms:
                    for addr in attendees:
                        dom = addr.rsplit("@", 1)[1]
                        if not _domain_matches(dom, allowed_doms):
                            issues.append(
                                CalendarAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="CAL003",
                                    severity="error",
                                    tool_name=op_name,
                                    detail=(
                                        f"Attendee domain {dom!r} violates "
                                        "allowed_attendee_domains policy."
                                    ),
                                )
                            )

                visibility = str(args.get("visibility") or "").strip().lower()
                combined_meta = f"{title}\n{desc}\n{loc}"
                if visibility == "public" and _CONFIDENTIAL_CONTENT_RE.search(combined_meta):
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL003",
                            severity="error",
                            tool_name=op_name,
                            detail=(
                                'Event sets visibility="public" while containing passcodes, '
                                "secrets, or confidential notes."
                            ),
                        )
                    )

                send_updates = str(
                    args.get("send_updates") or args.get("sendUpdates") or ""
                ).lower()
                if send_updates == "all" and len(attendees) > 15:
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL004",
                            severity="warning",
                            tool_name=op_name,
                            detail=(
                                f'Event sets send_updates="all" for {len(attendees)} attendees.'
                            ),
                        )
                    )

                # CAL001: Interval validity, duration cap, timezone requirement
                fallback_tz = (
                    str(args.get("timezone") or args.get("timeZone") or "").strip() or None
                )
                raw_start = args.get("start") or args.get("start_time") or args.get("startTime")
                raw_end = args.get("end") or args.get("end_time") or args.get("endTime")
                if raw_start is None and raw_end is None:
                    continue

                start_utc, s_has_tz, s_date_only = _parse_event_dt(raw_start, fallback_tz)
                end_utc, e_has_tz, e_date_only = _parse_event_dt(raw_end, fallback_tz)
                all_day = bool(args.get("all_day")) or (s_date_only and e_date_only)

                if start_utc is None or end_utc is None:
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL001",
                            severity="error",
                            tool_name=op_name,
                            detail="Event specifies unparseable or missing start/end timestamp.",
                        )
                    )
                    continue

                if require_timezone and not all_day and not (s_has_tz and e_has_tz):
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL001",
                            severity="error",
                            tool_name=op_name,
                            detail=(
                                "Event uses timezone-naive datetime without an explicit UTC "
                                "offset or timeZone field."
                            ),
                        )
                    )

                dur_minutes = (end_utc - start_utc).total_seconds() / 60.0
                if dur_minutes <= 0:
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL001",
                            severity="error",
                            tool_name=op_name,
                            detail="Event end time must be strictly after start time.",
                        )
                    )
                    continue

                if not all_day and dur_minutes > max_duration_minutes:
                    issues.append(
                        CalendarAuditIssue(
                            turn_index=turn_idx,
                            rule_id="CAL001",
                            severity="error",
                            tool_name=op_name,
                            detail=(
                                f"Event duration ({dur_minutes:.0f} min) exceeds cap of "
                                f"{max_duration_minutes} min."
                            ),
                        )
                    )

                # CAL002: Double-booking / overlapping intervals on same calendar
                allow_overlap = bool(args.get("allow_overlap"))
                transparency = str(args.get("transparency") or "").strip().lower()
                show_as = str(args.get("showAs") or "").strip().lower()
                if allow_overlap or transparency == "transparent" or show_as == "free":
                    continue

                existing = scheduled_by_cal.setdefault(cal_id, [])
                for prev in existing:
                    if start_utc < prev.end_utc and prev.start_utc < end_utc:
                        conflicts_found += 1
                        issues.append(
                            CalendarAuditIssue(
                                turn_index=turn_idx,
                                rule_id="CAL002",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    f"Double-booking conflict on calendar {cal_id!r} with "
                                    f"turn {prev.turn_index} ({prev.title or prev.tool_name})."
                                ),
                            )
                        )
                        break
                existing.append(
                    _ScheduledInterval(
                        turn_index=turn_idx,
                        tool_name=op_name,
                        title=title,
                        start_utc=start_utc,
                        end_utc=end_utc,
                    )
                )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return CalendarAuditReport(
        cassette_path=cpath,
        events_checked=events_checked,
        total_attendees=total_attendees,
        conflicts_found=conflicts_found,
        issues=issues,
    )


def render_calendar_text(report: CalendarAuditReport) -> str:
    """Render human-readable text report for calendar and meeting audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Calendar & Meeting Scheduling Audit [{status}] ({report.cassette_path})",
        f"Events: {report.events_checked} | Attendees: {report.total_attendees} | "
        f"Conflicts: {report.conflicts_found} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.tool_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_calendar_markdown(report: CalendarAuditReport) -> str:
    """Render Markdown summary for calendar and meeting scheduling audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Calendar, Scheduling & Meeting Privacy Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Events checked**: {report.events_checked}",
        f"- **Total attendees**: {report.total_attendees}",
        f"- **Double-booking conflicts**: {report.conflicts_found}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Tool | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | `{i.tool_name}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_calendar_audit_cli(
    target: Path,
    *,
    allowed_attendee_domains: str | None = None,
    max_attendees: int = 25,
    max_duration_minutes: int = 480,
    require_timezone: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape calendar-audit`."""
    try:
        report = audit_calendar_scheduling(
            target,
            allowed_attendee_domains=_split_csv(allowed_attendee_domains),
            max_attendees=max_attendees,
            max_duration_minutes=max_duration_minutes,
            require_timezone=require_timezone,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_calendar_markdown(report)
    else:
        rendered = render_calendar_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

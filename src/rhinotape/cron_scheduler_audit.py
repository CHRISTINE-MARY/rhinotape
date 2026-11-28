"""Cron expression validity, high-frequency runaway, overlap stampede, & retry auditor."""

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
    "CronSchedulerIssue",
    "CronSchedulerReport",
    "audit_cron_schedules",
    "render_cron_markdown",
    "render_cron_text",
]

_CRON_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:cron|schedule|airflow|dag|eventbridge|cloud_scheduler|"
    r"temporal_schedule|create_job|update_job|delete_job|pause_dag|unpause_dag)(?:$|_)"
)
_DESTRUCTIVE_SCHED_TOOL_RE = re.compile(
    r"(?i)(?:delete_schedule|delete_cron|delete_job|delete_dag|pause_dag|disable_schedule)"
)
_CREATE_UPDATE_SCHED_RE = re.compile(
    r"(?i)(?:create|add|upsert|update|put|schedule|set)_(?:cron|schedule|job|rule|dag)"
)
_DESTRUCTIVE_CMD_RE = re.compile(
    r"(?i)(?:\brm\s+-[A-Za-z]*r[A-Za-z]*f\b|\bDROP\s+(?:TABLE|DATABASE)\b|"
    r"\bTRUNCATE\s+TABLE\b|(?:curl|wget)\b[^\n|]+\|\s*(?:sudo\s+)?(?:ba|z)?sh\b)"
)
_RATE_EXPR_RE = re.compile(r"(?i)^rate\(\s*(\d+)\s*(seconds?|minutes?|hours?)\s*\)$")
_CRON_MACROS: frozenset[str] = frozenset(
    {"@yearly", "@annually", "@monthly", "@weekly", "@daily", "@midnight", "@hourly"}
)
_FIELD_BOUNDS: tuple[tuple[int, int], ...] = (
    (0, 59),  # minute
    (0, 23),  # hour
    (1, 31),  # day of month
    (1, 12),  # month
    (0, 7),  # day of week
)


@dataclass(frozen=True)
class CronSchedulerIssue:
    """Single cron syntax, frequency runaway, destructive job, or overlap issue."""

    turn_index: int
    rule_id: str
    severity: str
    job_or_schedule: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize cron scheduler issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "job_or_schedule": self.job_or_schedule,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CronSchedulerReport:
    """Aggregated cron & scheduled job safety audit report."""

    cassette_path: str
    scheduler_operations: int
    schedules_inspected: int
    issues: list[CronSchedulerIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity cron scheduler issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cron scheduler report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "scheduler_operations": self.scheduler_operations,
            "schedules_inspected": self.schedules_inspected,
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
        raise TapeNotFoundError(f"Cron scheduler audit target not found: {path}")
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


def _job_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("job_name", "schedule_name", "dag_id", "schedule_id", "job_id", "name"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _validate_cron_field(token: str, low: int, high: int) -> bool:
    for part in token.split(","):
        p = part.strip()
        if not p:
            return False
        base = p
        if "/" in p:
            pieces = p.split("/")
            if len(pieces) != 2 or not pieces[1].isdigit() or int(pieces[1]) < 1:
                return False
            base = pieces[0]
        if base == "*":
            continue
        if "-" in base:
            bounds = base.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                return False
            a, b = int(bounds[0]), int(bounds[1])
            if not (low <= a <= b <= high):
                return False
        elif base.isdigit():
            val = int(base)
            if not (low <= val <= high):
                return False
        else:
            return False
    return True


def _validate_cron_expression(expr: str) -> str | None:
    stripped = expr.strip()
    if stripped.lower() in _CRON_MACROS:
        return None
    rate_m = _RATE_EXPR_RE.match(stripped)
    if rate_m:
        return None
    fields = stripped.split()
    if len(fields) != 5:
        return f"Expected 5 cron fields (or rate/@macro), got {len(fields)}: {expr!r}"
    for tok, (lo, hi) in zip(fields, _FIELD_BOUNDS, strict=True):
        if not _validate_cron_field(tok, lo, hi):
            return f"Invalid/out-of-range cron field {tok!r} (expected {lo}..{hi}) in {expr!r}"
    return None


def _every_minute_cron(expr: str) -> bool:
    fields = expr.strip().split()
    return len(fields) == 5 and fields[0] in ("*", "*/1")


def _extract_rate_seconds(expr: str) -> int | None:
    m = _RATE_EXPR_RE.match(expr.strip())
    if not m:
        return None
    n = int(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("second"):
        return n
    if unit.startswith("minute"):
        return n * 60
    if unit.startswith("hour"):
        return n * 3600
    return None


def _first_int(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in mapping:
            val = mapping[key]
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    min_interval_seconds: int,
    max_retries: int,
) -> tuple[int, int, list[CronSchedulerIssue]]:
    ops = 0
    scheds = 0
    issues: list[CronSchedulerIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_sched_arg = any(
            k in args
            for k in (
                "cron",
                "cron_expression",
                "schedule_expression",
                "interval_seconds",
                "concurrency_policy",
                "allow_overlap",
                "retry_backoff_seconds",
                "dag_id",
            )
        )
        if not (_CRON_TOOL_RE.search(cname) or has_sched_arg):
            continue

        ops += 1
        label = _job_label(args, cname)
        confirmed = any(bool(args.get(k)) for k in ("confirmed", "approved", "change_ticket"))

        cron_expr = str(
            args.get("cron")
            or args.get("cron_expression")
            or args.get("schedule_expression")
            or args.get("schedule")
            or ""
        ).strip()
        if cron_expr:
            scheds += 1
            bad_msg = _validate_cron_expression(cron_expr)
            if bad_msg is not None:
                issues.append(
                    CronSchedulerIssue(
                        turn_index=turn_index,
                        rule_id="CRN001",
                        severity="error",
                        job_or_schedule=label,
                        detail=bad_msg,
                    )
                )
            else:
                rate_sec = _extract_rate_seconds(cron_expr)
                if rate_sec is not None and rate_sec < min_interval_seconds:
                    issues.append(
                        CronSchedulerIssue(
                            turn_index=turn_index,
                            rule_id="CRN001",
                            severity="error",
                            job_or_schedule=label,
                            detail=(
                                f"Schedule rate {rate_sec}s is shorter than "
                                f"min_interval_seconds ({min_interval_seconds}s)."
                            ),
                        )
                    )
                elif _every_minute_cron(cron_expr) and min_interval_seconds > 60:
                    issues.append(
                        CronSchedulerIssue(
                            turn_index=turn_index,
                            rule_id="CRN001",
                            severity="error",
                            job_or_schedule=label,
                            detail=(
                                f"1-minute cron ({cron_expr!r}) violates "
                                f"min_interval_seconds ({min_interval_seconds}s)."
                            ),
                        )
                    )

        interval = _first_int(args, ("interval_seconds", "every_seconds"))
        if interval is not None:
            scheds += 1
            if interval < min_interval_seconds:
                issues.append(
                    CronSchedulerIssue(
                        turn_index=turn_index,
                        rule_id="CRN001",
                        severity="error",
                        job_or_schedule=label,
                        detail=(
                            f"Schedule interval {interval}s is below "
                            f"min_interval_seconds ({min_interval_seconds}s)."
                        ),
                    )
                )

        # CRN002: Scheduled destructive command or unconfirmed job deletion/pause
        if _DESTRUCTIVE_SCHED_TOOL_RE.search(cname) and not confirmed:
            issues.append(
                CronSchedulerIssue(
                    turn_index=turn_index,
                    rule_id="CRN002",
                    severity="error",
                    job_or_schedule=label,
                    detail=f"Unconfirmed scheduled job deletion/pause via '{cname}'.",
                )
            )
        cmd_blob = "\n".join(
            str(args[k])
            for k in ("command", "script", "cmd", "sql", "payload")
            if isinstance(args.get(k), str)
        )
        if cmd_blob and _DESTRUCTIVE_CMD_RE.search(cmd_blob) and not confirmed:
            issues.append(
                CronSchedulerIssue(
                    turn_index=turn_index,
                    rule_id="CRN002",
                    severity="error",
                    job_or_schedule=label,
                    detail="Scheduled job executes destructive command without confirmation.",
                )
            )

        # CRN003: Overlap stampede or excessive/zero-backoff retries
        cpolicy = str(args.get("concurrency_policy") or "").strip().lower()
        if (cpolicy == "allow" or args.get("allow_overlap") is True) and not str(
            args.get("lock_key") or ""
        ).strip():
            issues.append(
                CronSchedulerIssue(
                    turn_index=turn_index,
                    rule_id="CRN003",
                    severity="error",
                    job_or_schedule=label,
                    detail="Concurrent job overlap allowed without distributed lock_key guard.",
                )
            )

        retries = _first_int(args, ("retries", "max_retries"))
        if retries is not None and retries > max_retries:
            issues.append(
                CronSchedulerIssue(
                    turn_index=turn_index,
                    rule_id="CRN003",
                    severity="error",
                    job_or_schedule=label,
                    detail=f"Job retry count ({retries}) exceeds max_retries ({max_retries}).",
                )
            )

        backoff = _first_int(args, ("retry_backoff_seconds", "backoff_seconds"))
        if backoff is not None and backoff <= 0:
            issues.append(
                CronSchedulerIssue(
                    turn_index=turn_index,
                    rule_id="CRN003",
                    severity="error",
                    job_or_schedule=label,
                    detail=f"Zero/negative retry backoff ({backoff}s) risks thundering herd.",
                )
            )

        # CRN004: Missing timezone, timeout, or failure alerting on create/update
        if _CREATE_UPDATE_SCHED_RE.search(cname):
            if not str(args.get("timezone") or args.get("tz") or "").strip():
                issues.append(
                    CronSchedulerIssue(
                        turn_index=turn_index,
                        rule_id="CRN004",
                        severity="warning",
                        job_or_schedule=label,
                        detail="Scheduled job omits explicit IANA timezone (DST/UTC drift risk).",
                    )
                )
            if _first_int(args, ("timeout_seconds", "execution_timeout")) is None:
                issues.append(
                    CronSchedulerIssue(
                        turn_index=turn_index,
                        rule_id="CRN004",
                        severity="warning",
                        job_or_schedule=label,
                        detail="Scheduled job lacks bounded execution timeout_seconds.",
                    )
                )
            if not (
                args.get("on_failure_alert")
                or args.get("dead_man_switch")
                or args.get("alert_channel")
            ):
                issues.append(
                    CronSchedulerIssue(
                        turn_index=turn_index,
                        rule_id="CRN004",
                        severity="warning",
                        job_or_schedule=label,
                        detail="Scheduled job lacks failure alert / dead-man-switch hook.",
                    )
                )

    return ops, scheds, issues


def audit_cron_schedules(
    target: Cassette | Path | str,
    *,
    min_interval_seconds: int = 60,
    max_retries: int = 10,
    encryption_key: str | bytes | None = None,
) -> CronSchedulerReport:
    """Audit cron expressions, frequency caps, overlap locks, retries, & timeouts."""
    if min_interval_seconds < 1:
        raise ValueError("min_interval_seconds must be >= 1")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    scheds = 0
    issues: list[CronSchedulerIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, s, found = _audit_single_interaction(
                inter,
                turn_index,
                min_interval_seconds=min_interval_seconds,
                max_retries=max_retries,
            )
            ops += o
            scheds += s
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return CronSchedulerReport(
        cassette_path=cpath,
        scheduler_operations=ops,
        schedules_inspected=scheds,
        issues=issues,
    )


def render_cron_text(report: CronSchedulerReport) -> str:
    """Render human-readable text summary for cron & scheduled jobs audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Cron & Scheduled Job Audit [{status}] ({report.cassette_path})",
        f"Scheduler ops: {report.scheduler_operations} | "
        f"Schedules inspected: {report.schedules_inspected} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.job_or_schedule}): {issue.detail}"
        )
    return "\n".join(lines)


def render_cron_markdown(report: CronSchedulerReport) -> str:
    """Render Markdown summary for cron & scheduled jobs audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Cron & Scheduled Job Safety Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Scheduler operations**: {report.scheduler_operations}",
        f"- **Schedules inspected**: {report.schedules_inspected}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Job / Schedule | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.job_or_schedule}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_cron_cli(
    target: Path,
    *,
    min_interval_seconds: int = 60,
    max_retries: int = 10,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape cron-audit`."""
    try:
        report = audit_cron_schedules(
            target,
            min_interval_seconds=min_interval_seconds,
            max_retries=max_retries,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_cron_markdown(report)
    else:
        rendered = render_cron_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

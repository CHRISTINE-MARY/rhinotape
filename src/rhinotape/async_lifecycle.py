"""Async job polling, background-run, and webhook lifecycle auditor."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "AsyncJobAuditIssue",
    "AsyncJobAuditReport",
    "AsyncJobTrace",
    "audit_async_lifecycle",
    "render_async_audit_markdown",
    "render_async_audit_text",
]

_NON_TERMINAL_STATES: frozenset[str] = frozenset(
    {
        "queued",
        "pending",
        "submitted",
        "in_progress",
        "running",
        "processing",
        "starting",
        "accepted",
    }
)
_SUCCESS_TERMINAL_STATES: frozenset[str] = frozenset(
    {"completed", "succeeded", "done", "ready", "finished"}
)
_FAILURE_TERMINAL_STATES: frozenset[str] = frozenset(
    {"failed", "error", "cancelled", "canceled", "expired", "timed_out"}
)
_ALL_ASYNC_STATES: frozenset[str] = (
    _NON_TERMINAL_STATES | _SUCCESS_TERMINAL_STATES | _FAILURE_TERMINAL_STATES
)

_ASYNC_PATH_RE = re.compile(
    r"/(?:jobs|runs|batches|operations|tasks)(?:/([^/?#]+))?",
    re.IGNORECASE,
)
_NON_JOB_OBJECTS: frozenset[str] = frozenset(
    {"chat.completion", "chat.completion.chunk", "message", "list", "embedding"}
)
_EXPLICIT_ID_KEYS: tuple[str, ...] = (
    "job_id",
    "run_id",
    "batch_id",
    "task_id",
    "operation_id",
)
_INTERVAL_KEYS: tuple[str, ...] = ("poll_interval_ms", "waited_ms", "interval_ms")
_TIMESTAMP_KEYS: tuple[str, ...] = (
    "polled_at",
    "checked_at",
    "timestamp",
    "updated_at",
    "created_at",
)

_FALSE_SUCCESS_RE = re.compile(
    r"(?i)\b(?:"
    r"completed successfully|job succeeded|task succeeded|batch succeeded|"
    r"finished without (?:any )?(?:issues|errors)|"
    r"all done[,!]?\s+(?:your|the)\s+(?:job|run|batch|task)\s+is\s+ready|"
    r"(?:job|run|batch|task)\s+(?:has\s+)?completed\b"
    r")"
)
_FAILURE_ACK_RE = re.compile(
    r"(?i)\b(?:fail(?:ed|ure|ing)?|error|cancel(?:led|ed)?|expired|timed?[ -]?out|aborted)\b"
)


@dataclass(frozen=True)
class AsyncJobTrace:
    """Lifecycle summary for a single tracked background job / run / batch."""

    job_id: str
    poll_count: int
    statuses: list[str]
    terminal_status: str | None
    intervals_ms: list[float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize job lifecycle trace to a JSON-compatible dict."""
        return {
            "job_id": self.job_id,
            "poll_count": self.poll_count,
            "statuses": list(self.statuses),
            "terminal_status": self.terminal_status,
            "intervals_ms": [round(x, 2) for x in self.intervals_ms],
        }


@dataclass(frozen=True)
class AsyncJobAuditIssue:
    """Single tight-polling, dangling-job, runaway-poll, or false-success defect."""

    job_id: str
    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "job_id": self.job_id,
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AsyncJobAuditReport:
    """Aggregated async job polling & webhook lifecycle audit report."""

    jobs_tracked: int
    total_polls: int
    jobs: list[AsyncJobTrace]
    issues: list[AsyncJobAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize lifecycle audit report to a JSON-compatible dict."""
        return {
            "jobs_tracked": self.jobs_tracked,
            "total_polls": self.total_polls,
            "jobs": [j.to_dict() for j in self.jobs],
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


@dataclass
class _MutableJobState:
    job_id: str
    poll_count: int = 0
    statuses: list[str] = field(default_factory=list)
    intervals_ms: list[float] = field(default_factory=list)
    last_ts: datetime | None = None
    last_retry_after_ms: float | None = None
    last_turn: int = 0
    failed_turn: int | None = None
    failed_status: str | None = None


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Async lifecycle audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _header_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            return str(v)
    return None


def _parse_timestamp(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw.strip())
        except (TypeError, ValueError):
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _extract_timestamp_from_mapping(data: Any) -> datetime | None:
    if not isinstance(data, Mapping):
        return None
    for key in _TIMESTAMP_KEYS:
        dt = _parse_timestamp(data.get(key))
        if dt is not None:
            return dt
    return None


def _extract_explicit_interval_ms(
    payload: Any,
    headers: Mapping[str, str] | None = None,
) -> float | None:
    if isinstance(payload, Mapping):
        for key in _INTERVAL_KEYS:
            val = payload.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if math.isfinite(fval) and fval >= 0.0:
                    return fval
    if headers is not None:
        raw_hdr = _header_ci(headers, "x-poll-interval-ms")
        if raw_hdr is not None:
            try:
                fval = float(raw_hdr.strip())
            except ValueError:
                return None
            if math.isfinite(fval) and fval >= 0.0:
                return fval
    return None


def _parse_retry_after_ms(headers: Mapping[str, str], now_dt: datetime | None) -> float | None:
    raw = _header_ci(headers, "retry-after")
    if raw is None or not raw.strip():
        return None
    st = raw.strip()
    try:
        secs = float(st)
    except ValueError:
        target_dt = _parse_timestamp(st)
        if target_dt is not None and now_dt is not None:
            return max(0.0, (target_dt - now_dt).total_seconds() * 1000.0)
        return None
    if math.isfinite(secs) and secs >= 0.0:
        return secs * 1000.0
    return None


def _looks_like_job_dict(
    body: Mapping[str, Any],
    *,
    status_code: int = 200,
    url_path: str = "",
) -> bool:
    obj_type = str(body.get("object") or "").lower()
    if obj_type in _NON_JOB_OBJECTS:
        return False
    if any(isinstance(body.get(k), str) and str(body[k]).strip() for k in _EXPLICIT_ID_KEYS):
        return True
    raw_status = str(body.get("status") or body.get("state") or "").strip().lower()
    if status_code == 202:
        return True
    if _ASYNC_PATH_RE.search(url_path) and (raw_status or "id" in body):
        return True
    return "id" in body and raw_status in _ALL_ASYNC_STATES


def _extract_job_id(body: Mapping[str, Any], url_path: str = "") -> str | None:
    for key in _EXPLICIT_ID_KEYS:
        val = body.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    raw_id = body.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    m = _ASYNC_PATH_RE.search(url_path)
    if m is not None and m.group(1):
        return m.group(1)
    return None


def _extract_tool_job_events(
    body: Any,
    seen_tool_ids: set[str],
) -> list[tuple[str, str, float | None, datetime | None]]:
    """Return list of (job_id, status, interval_ms, ts) from unseen tool results."""
    events: list[tuple[str, str, float | None, datetime | None]] = []
    if not isinstance(body, Mapping):
        return events
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return events

    for msg in msgs:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").lower()
        msg_type = str(msg.get("type") or "").lower()
        items: list[tuple[str | None, Any]] = []
        if role == "tool":
            tcid = msg.get("tool_call_id")
            items.append((str(tcid) if isinstance(tcid, str) else None, msg.get("content")))
        elif msg_type == "function_call_output":
            cid = msg.get("call_id")
            items.append((str(cid) if isinstance(cid, str) else None, msg.get("output")))
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, Mapping) and str(block.get("type") or "") == "tool_result":
                    tuid = block.get("tool_use_id")
                    tid_str = str(tuid) if isinstance(tuid, str) else None
                    items.append((tid_str, block.get("content")))

        for dedup_id, payload in items:
            if dedup_id is not None:
                if dedup_id in seen_tool_ids:
                    continue
                seen_tool_ids.add(dedup_id)
            parsed: dict[str, Any] | None = None
            if isinstance(payload, Mapping):
                parsed = dict(payload)
            elif isinstance(payload, str) and payload.strip().startswith("{"):
                try:
                    loaded = json.loads(payload)
                except ValueError:
                    loaded = None
                if isinstance(loaded, dict):
                    parsed = loaded
            if parsed is None or not _looks_like_job_dict(parsed):
                continue
            job_id = _extract_job_id(parsed)
            if not job_id:
                continue
            status = str(parsed.get("status") or parsed.get("state") or "").strip().lower()
            if not status:
                continue
            explicit_ms = _extract_explicit_interval_ms(parsed)
            ts = _extract_timestamp_from_mapping(parsed)
            events.append((job_id, status, explicit_ms, ts))
    return events


def audit_async_lifecycle(
    cassette: Cassette | Path | str,
    *,
    min_poll_interval_ms: float = 250.0,
    max_polls_per_job: int = 20,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> AsyncJobAuditReport:
    """Audit async jobs, background runs, and polling intervals in cassettes."""
    if (
        isinstance(min_poll_interval_ms, bool)
        or not math.isfinite(min_poll_interval_ms)
        or min_poll_interval_ms < 0.0
    ):
        raise ValueError("min_poll_interval_ms must be a finite number >= 0.0")
    if isinstance(max_polls_per_job, bool) or max_polls_per_job < 1:
        raise ValueError("max_polls_per_job must be an integer >= 1")
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    all_traces: list[AsyncJobTrace] = []
    issues: list[AsyncJobAuditIssue] = []

    turn_counter = 0
    for item in cassettes:
        jobs_map: dict[str, _MutableJobState] = {}
        seen_tool_ids: set[str] = set()

        def _record_observation(
            *,
            job_id: str,
            status: str,
            turn_idx: int,
            explicit_ms: float | None,
            ts: datetime | None,
            retry_after_ms: float | None,
            active_jobs: dict[str, _MutableJobState] = jobs_map,
        ) -> None:
            state = active_jobs.get(job_id)
            if state is None:
                state = _MutableJobState(job_id=job_id)
                active_jobs[job_id] = state

            interval_ms: float | None = explicit_ms
            if interval_ms is None and ts is not None and state.last_ts is not None:
                delta_ms = (ts - state.last_ts).total_seconds() * 1000.0
                if delta_ms >= 0.0:
                    interval_ms = delta_ms

            if state.poll_count > 0 and interval_ms is not None:
                state.intervals_ms.append(interval_ms)
                required_ms = min_poll_interval_ms
                if state.last_retry_after_ms is not None:
                    required_ms = max(required_ms, state.last_retry_after_ms)
                if interval_ms < required_ms:
                    why = (
                        f"Retry-After ({state.last_retry_after_ms:.0f} ms)"
                        if state.last_retry_after_ms is not None
                        and required_ms == state.last_retry_after_ms
                        else f"min_poll_interval_ms ({min_poll_interval_ms:.0f} ms)"
                    )
                    issues.append(
                        AsyncJobAuditIssue(
                            job_id=job_id,
                            turn_index=turn_idx,
                            rule_id="ASY001",
                            severity="error",
                            detail=(f"Poll interval {interval_ms:.1f} ms violates {why}."),
                        )
                    )

            state.poll_count += 1
            state.statuses.append(status)
            state.last_turn = turn_idx
            if ts is not None:
                state.last_ts = ts
            state.last_retry_after_ms = retry_after_ms
            if status in _FAILURE_TERMINAL_STATES and state.failed_turn is None:
                state.failed_turn = turn_idx
                state.failed_status = status

        for inter in item.interactions:
            turn_idx = turn_counter
            turn_counter += 1

            # 1) Tool-result job statuses in chat requests
            for job_id, status, exp_ms, ts in _extract_tool_job_events(
                inter.request.body, seen_tool_ids
            ):
                _record_observation(
                    job_id=job_id,
                    status=status,
                    turn_idx=turn_idx,
                    explicit_ms=exp_ms,
                    ts=ts,
                    retry_after_ms=None,
                )

            # 2) Direct HTTP async job / run / batch responses
            url_path = urlsplit(inter.request.url).path
            resp_body = inter.response.body
            if isinstance(resp_body, Mapping) and _looks_like_job_dict(
                resp_body,
                status_code=inter.response.status_code,
                url_path=url_path,
            ):
                http_job_id = _extract_job_id(resp_body, url_path=url_path)
                if http_job_id:
                    status = (
                        str(
                            resp_body.get("status")
                            or resp_body.get("state")
                            or ("queued" if inter.response.status_code == 202 else "")
                        )
                        .strip()
                        .lower()
                    )
                    if status:
                        exp_ms = _extract_explicit_interval_ms(resp_body, inter.response.headers)
                        if exp_ms is None:
                            exp_ms = _extract_explicit_interval_ms(
                                inter.request.body, inter.request.headers
                            )
                        ts = (
                            _extract_timestamp_from_mapping(resp_body)
                            or _extract_timestamp_from_mapping(inter.request.body)
                            or _parse_timestamp(_header_ci(inter.request.headers, "x-timestamp"))
                            or _parse_timestamp(_header_ci(inter.response.headers, "x-timestamp"))
                            or _parse_timestamp(_header_ci(inter.response.headers, "date"))
                        )
                        retry_after_ms = _parse_retry_after_ms(inter.response.headers, ts)
                        _record_observation(
                            job_id=http_job_id,
                            status=status,
                            turn_idx=turn_idx,
                            explicit_ms=exp_ms,
                            ts=ts,
                            retry_after_ms=retry_after_ms,
                        )

            # 3) ASY003: assistant claims success after any tracked job failed
            reply = inter.llm.text or ""
            if (
                reply.strip()
                and _FALSE_SUCCESS_RE.search(reply)
                and not _FAILURE_ACK_RE.search(reply)
            ):
                for st in jobs_map.values():
                    if st.failed_turn is not None and turn_idx >= st.failed_turn:
                        issues.append(
                            AsyncJobAuditIssue(
                                job_id=st.job_id,
                                turn_index=turn_idx,
                                rule_id="ASY003",
                                severity="error",
                                detail=(
                                    f"Assistant claimed completion even though job {st.job_id!r} "
                                    f"terminated with status {st.failed_status!r}."
                                ),
                            )
                        )

        # End-of-cassette checks per job (ASY002 dangling, ASY004 runaway polls)
        for st in jobs_map.values():
            last_status = st.statuses[-1] if st.statuses else None
            terminal_status = (
                last_status if last_status and last_status not in _NON_TERMINAL_STATES else None
            )
            if last_status in _NON_TERMINAL_STATES:
                issues.append(
                    AsyncJobAuditIssue(
                        job_id=st.job_id,
                        turn_index=st.last_turn,
                        rule_id="ASY002",
                        severity="error",
                        detail=(
                            f"Async job {st.job_id!r} ended in non-terminal state {last_status!r}."
                        ),
                    )
                )
            if st.poll_count > max_polls_per_job:
                issues.append(
                    AsyncJobAuditIssue(
                        job_id=st.job_id,
                        turn_index=st.last_turn,
                        rule_id="ASY004",
                        severity="error",
                        detail=(
                            f"Async job {st.job_id!r} polled {st.poll_count} times "
                            f"(max allowed {max_polls_per_job})."
                        ),
                    )
                )
            all_traces.append(
                AsyncJobTrace(
                    job_id=st.job_id,
                    poll_count=st.poll_count,
                    statuses=st.statuses,
                    terminal_status=terminal_status,
                    intervals_ms=st.intervals_ms,
                )
            )

    total_polls = sum(t.poll_count for t in all_traces)
    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return AsyncJobAuditReport(
        jobs_tracked=len(all_traces),
        total_polls=total_polls,
        jobs=all_traces,
        issues=issues,
        passed=passed,
    )


def render_async_audit_text(report: AsyncJobAuditReport) -> str:
    """Format AsyncJobAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Async Job Polling & Lifecycle Audit: {status}",
        f"  Jobs Tracked : {report.jobs_tracked}",
        f"  Total Polls  : {report.total_polls}",
        f"  Issues Found : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] job {issue.job_id} turn {issue.turn_index} "
            f"({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_async_audit_markdown(report: AsyncJobAuditReport) -> str:
    """Format AsyncJobAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Async Job Polling & Lifecycle Audit: `{status}`",
        "",
        f"- **Jobs Tracked**: {report.jobs_tracked}",
        f"- **Total Polls**: {report.total_polls}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            ["", "| Rule | Job ID | Turn | Severity | Detail |", "| --- | --- | ---: | --- | --- |"]
        )
        for i in report.issues:
            lines.append(
                f"| `{i.rule_id}` | `{i.job_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_async_audit_cli(
    target: Path,
    *,
    min_poll_interval_ms: float = 250.0,
    max_polls_per_job: int = 20,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run async job lifecycle & polling audit via CLI."""
    if (
        isinstance(min_poll_interval_ms, bool)
        or not math.isfinite(min_poll_interval_ms)
        or min_poll_interval_ms < 0.0
    ):
        print(
            "Error: --min-poll-interval-ms must be a finite number >= 0.0.",
            file=sys.stderr,
        )
        return 1
    if isinstance(max_polls_per_job, bool) or max_polls_per_job < 1:
        print("Error: --max-polls must be an integer >= 1.", file=sys.stderr)
        return 1

    report = audit_async_lifecycle(
        target,
        min_poll_interval_ms=min_poll_interval_ms,
        max_polls_per_job=max_polls_per_job,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_async_audit_markdown(report)
    else:
        rendered = render_async_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

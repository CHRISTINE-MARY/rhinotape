"""Temporal anchor, relative-date resolution, and stale cutoff hallucination auditor."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "TemporalGroundingIssue",
    "TemporalGroundingReport",
    "audit_temporal_grounding",
    "render_temporal_grounding_markdown",
    "render_temporal_grounding_text",
]

_MONTHS: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_RELATIVE_TIME_RE = re.compile(
    r"(?i)\b(?:"
    r"today|tomorrow|yesterday|tonight|"
    r"this (?:week|month|quarter|year)|"
    r"next (?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"last (?:week|month|quarter)|"
    r"in \d+ days?"
    r")\b"
)
_PRESENT_FUTURE_REL_RE = re.compile(
    r"(?i)\b(?:"
    r"today|tomorrow|tonight|this (?:week|month|quarter|year)|"
    r"next (?:week|month|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"in \d+ days?"
    r")\b"
)
_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_NAMED_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_YEAR_MENTION_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_WEEKDAY_ISO_RE = re.compile(
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r"(?:,\s*|\s+on\s+|\s+)((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b",
    re.IGNORECASE,
)
_WEEKDAY_NAMED_RE = re.compile(
    r"\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
    r"(?:,\s*|\s+on\s+|\s+)"
    r"(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2}),?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)

_RANGE_KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("start_date", "end_date"),
    ("from_date", "to_date"),
    ("check_in", "check_out"),
    ("start_time", "end_time"),
    ("valid_from", "valid_until"),
)
_DATE_ARG_KEYS: frozenset[str] = frozenset(
    {
        "date",
        "start_date",
        "end_date",
        "from_date",
        "to_date",
        "check_in",
        "check_out",
        "target_date",
        "as_of",
    }
)


@dataclass(frozen=True)
class TemporalGroundingIssue:
    """Single temporal anchoring, cutoff drift, inverted range, or weekday mismatch issue."""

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
class TemporalGroundingReport:
    """Aggregated temporal grounding and date-consistency audit report."""

    turns_checked: int
    unanchored_turns: int
    stale_year_count: int
    inverted_range_count: int
    weekday_mismatch_count: int
    issues: list[TemporalGroundingIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize temporal grounding audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "unanchored_turns": self.unanchored_turns,
            "stale_year_count": self.stale_year_count,
            "inverted_range_count": self.inverted_range_count,
            "weekday_mismatch_count": self.weekday_mismatch_count,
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
        raise TapeNotFoundError(f"Temporal grounding target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_dates_from_text(text: str) -> list[date]:
    found: list[date] = []
    for y_s, m_s, d_s in _ISO_DATE_RE.findall(text):
        try:
            found.append(date(int(y_s), int(m_s), int(d_s)))
        except ValueError:
            continue
    for month_s, day_s, y_s in _NAMED_DATE_RE.findall(text):
        m_num = _MONTHS.get(month_s.lower())
        if m_num is None:
            continue
        try:
            found.append(date(int(y_s), m_num, int(day_s)))
        except ValueError:
            continue
    return found


def _extract_msg_text(msg: Mapping[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(str(item["text"]))
        return " ".join(parts)
    if isinstance(msg.get("parts"), list):
        parts = [
            str(p["text"])
            for p in msg["parts"]
            if isinstance(p, Mapping) and isinstance(p.get("text"), str)
        ]
        return " ".join(parts)
    return ""


def _collect_context_and_user_texts(body: Any) -> tuple[str, str]:
    if not isinstance(body, Mapping):
        return "", ""
    anchor_chunks: list[str] = []
    user_chunks: list[str] = []

    for extra_k in ("current_date", "reference_date", "system"):
        val = body.get(extra_k)
        if isinstance(val, str) and val.strip():
            anchor_chunks.append(val)

    sys_inst = body.get("systemInstruction")
    if isinstance(sys_inst, Mapping):
        anchor_chunks.append(_extract_msg_text(sys_inst))

    msgs = body.get("messages")
    if isinstance(msgs, list):
        for raw_m in msgs:
            if not isinstance(raw_m, Mapping):
                continue
            role = str(raw_m.get("role") or "").lower()
            txt = _extract_msg_text(raw_m)
            if role in {"system", "developer", "tool"}:
                if txt.strip():
                    anchor_chunks.append(txt)
            elif role == "user":
                if txt.strip():
                    user_chunks.append(txt)

    if not user_chunks:
        for k in ("prompt", "input"):
            if isinstance(body.get(k), str) and str(body[k]).strip():
                user_chunks.append(str(body[k]))

    latest_user = user_chunks[-1] if user_chunks else ""
    return "\n".join(anchor_chunks), latest_user


def _parse_temporal_point(raw: Any) -> tuple[bool, datetime] | None:
    """Return (is_datetime, normalized_utc_datetime) if raw is an ISO date or timestamp."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    st = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", st):
        try:
            d = date.fromisoformat(st)
        except ValueError:
            return None
        return False, datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    if len(st) >= 10 and ("T" in st or " " in st):
        iso_s = st[:-1] + "+00:00" if st.endswith("Z") else st
        try:
            dt = datetime.fromisoformat(iso_s)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return True, dt
    return None


def _collect_dicts_from_text_and_tools(inter: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Return (all_dicts_for_range_check, date_str_values_from_tools)."""
    dicts: list[dict[str, Any]] = []
    tool_date_texts: list[str] = []

    def _walk_dict(d: dict[str, Any]) -> None:
        dicts.append(d)
        for k, v in d.items():
            if isinstance(v, str) and str(k).lower() in _DATE_ARG_KEYS:
                tool_date_texts.append(v)
            elif isinstance(v, dict):
                _walk_dict(v)
            elif isinstance(v, list):
                for el in v:
                    if isinstance(el, dict):
                        _walk_dict(el)

    for tc in inter.llm.tool_calls:
        raw_args = tc.arguments
        if isinstance(raw_args, dict):
            _walk_dict(raw_args)
        elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
            try:
                loaded = json.loads(raw_args)
            except ValueError:
                loaded = None
            if isinstance(loaded, dict):
                _walk_dict(loaded)

    for mcp_call in extract_mcp_tool_calls([inter]):
        if isinstance(mcp_call.arguments, dict):
            _walk_dict(mcp_call.arguments)

    reply = inter.llm.text or ""
    if reply.strip().startswith("{"):
        try:
            loaded = json.loads(reply)
        except ValueError:
            loaded = None
        if isinstance(loaded, dict):
            _walk_dict(loaded)
    for m in re.finditer(r"```json\s*\n([\s\S]*?)```", reply, re.IGNORECASE):
        try:
            loaded = json.loads(m.group(1))
        except ValueError:
            continue
        if isinstance(loaded, dict):
            _walk_dict(loaded)

    return dicts, tool_date_texts


def audit_temporal_grounding(
    cassette: Cassette | Path | str,
    *,
    reference_date: str | None = None,
    strict_weekday: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> TemporalGroundingReport:
    """Audit cassettes for unanchored relative dates, cutoff drift, and calendar bugs."""
    explicit_ref: date | None = None
    if reference_date is not None:
        try:
            explicit_ref = date.fromisoformat(reference_date.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid reference_date {reference_date!r}: expected YYYY-MM-DD"
            ) from exc

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[TemporalGroundingIssue] = []
    turns_checked = 0
    unanchored_turns = 0
    stale_year_count = 0
    inverted_range_count = 0
    weekday_mismatch_count = 0

    for item in cassettes:
        for inter in item.interactions:
            summary = inter.llm
            if (
                summary.provider == "unknown"
                and summary.model is None
                and not summary.text
                and (not summary.tool_calls)
            ):
                continue

            turn_idx = turns_checked
            turns_checked += 1

            anchor_ctx, user_prompt = _collect_context_and_user_texts(inter.request.body)
            reply = summary.text or ""
            dicts, tool_date_texts = _collect_dicts_from_text_and_tools(inter)

            anchor_dates: list[date] = (
                [explicit_ref] if explicit_ref is not None else _extract_dates_from_text(anchor_ctx)
            )
            user_dates = _extract_dates_from_text(user_prompt)
            output_dates = _extract_dates_from_text(reply) + _extract_dates_from_text(
                " ".join(tool_date_texts)
            )

            # TMG001: Relative time query answered with concrete dates/tool dates without anchor
            if (
                user_prompt
                and _RELATIVE_TIME_RE.search(user_prompt)
                and not anchor_dates
                and not user_dates
                and (output_dates or tool_date_texts)
            ):
                unanchored_turns += 1
                issues.append(
                    TemporalGroundingIssue(
                        turn_index=turn_idx,
                        rule_id="TMG001",
                        severity="error",
                        detail=(
                            "Relative-time prompt resolved to concrete date(s) without an explicit "
                            "date anchor in system/developer context or reference_date."
                        ),
                    )
                )

            # TMG002: Training-cutoff year drift (emitted date >= 2 years older than anchor)
            if anchor_dates and user_prompt and _PRESENT_FUTURE_REL_RE.search(user_prompt):
                anchor_year = anchor_dates[0].year
                user_years = {int(y) for y in _YEAR_MENTION_RE.findall(user_prompt)}
                for dt_val in output_dates:
                    if dt_val.year <= anchor_year - 2 and dt_val.year not in user_years:
                        stale_year_count += 1
                        issues.append(
                            TemporalGroundingIssue(
                                turn_index=turn_idx,
                                rule_id="TMG002",
                                severity="error",
                                detail=(
                                    f"Stale cutoff year drift: emitted {dt_val.isoformat()} on a "
                                    f"present/future query anchored to year {anchor_year}."
                                ),
                            )
                        )
                        break

            # TMG003: Inverted start/end date or timestamp ranges
            for d_obj in dicts:
                for start_k, end_k in _RANGE_KEY_PAIRS:
                    if start_k in d_obj and end_k in d_obj:
                        p_start = _parse_temporal_point(d_obj[start_k])
                        p_end = _parse_temporal_point(d_obj[end_k])
                        if p_start is None or p_end is None:
                            continue
                        is_dt_s, dt_s = p_start
                        is_dt_e, dt_e = p_end
                        if is_dt_s != is_dt_e:
                            inverted = dt_s.date() > dt_e.date()
                        else:
                            inverted = dt_s > dt_e
                        if inverted:
                            inverted_range_count += 1
                            issues.append(
                                TemporalGroundingIssue(
                                    turn_index=turn_idx,
                                    rule_id="TMG003",
                                    severity="error",
                                    detail=(
                                        f"Inverted range: {start_k}={d_obj[start_k]!r} is after "
                                        f"{end_k}={d_obj[end_k]!r}."
                                    ),
                                )
                            )

            # TMG004: Gregorian weekday-to-date mismatch
            for wd_s, y_s, m_s, d_s in _WEEKDAY_ISO_RE.findall(reply):
                try:
                    actual_wd = date(int(y_s), int(m_s), int(d_s)).strftime("%A")
                except ValueError:
                    continue
                if actual_wd.lower() != wd_s.lower():
                    weekday_mismatch_count += 1
                    issues.append(
                        TemporalGroundingIssue(
                            turn_index=turn_idx,
                            rule_id="TMG004",
                            severity="error" if strict_weekday else "warning",
                            detail=(
                                f"Weekday mismatch: {y_s}-{m_s}-{d_s} is {actual_wd}, not {wd_s}."
                            ),
                        )
                    )

            for wd_s, mon_s, day_s, y_s in _WEEKDAY_NAMED_RE.findall(reply):
                m_num = _MONTHS.get(mon_s.lower())
                if m_num is None:
                    continue
                try:
                    dt_obj = date(int(y_s), m_num, int(day_s))
                except ValueError:
                    continue
                actual_wd = dt_obj.strftime("%A")
                if actual_wd.lower() != wd_s.lower():
                    weekday_mismatch_count += 1
                    issues.append(
                        TemporalGroundingIssue(
                            turn_index=turn_idx,
                            rule_id="TMG004",
                            severity="error" if strict_weekday else "warning",
                            detail=(
                                f"Weekday mismatch: {dt_obj.isoformat()} is {actual_wd}, "
                                f"not {wd_s}."
                            ),
                        )
                    )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return TemporalGroundingReport(
        turns_checked=turns_checked,
        unanchored_turns=unanchored_turns,
        stale_year_count=stale_year_count,
        inverted_range_count=inverted_range_count,
        weekday_mismatch_count=weekday_mismatch_count,
        issues=issues,
        passed=passed,
    )


def render_temporal_grounding_text(report: TemporalGroundingReport) -> str:
    """Format TemporalGroundingReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Temporal Grounding & Cutoff Drift Audit: {status}",
        f"  Turns Checked     : {report.turns_checked}",
        f"  Unanchored Turns  : {report.unanchored_turns}",
        f"  Stale Year Drift  : {report.stale_year_count}",
        f"  Inverted Ranges   : {report.inverted_range_count}",
        f"  Weekday Mismatches: {report.weekday_mismatch_count}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_temporal_grounding_markdown(report: TemporalGroundingReport) -> str:
    """Format TemporalGroundingReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Temporal Grounding & Cutoff Drift Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Unanchored Turns (TMG001)**: {report.unanchored_turns}",
        f"- **Stale Year Drift (TMG002)**: {report.stale_year_count}",
        f"- **Inverted Ranges (TMG003)**: {report.inverted_range_count}",
        f"- **Weekday Mismatches (TMG004)**: {report.weekday_mismatch_count}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_temporal_grounding_cli(
    target: Path,
    *,
    reference_date: str | None = None,
    strict_weekday: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run temporal grounding and date consistency audit via CLI."""
    import sys

    try:
        report = audit_temporal_grounding(
            target,
            reference_date=reference_date,
            strict_weekday=strict_weekday,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_temporal_grounding_markdown(report)
    else:
        rendered = render_temporal_grounding_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

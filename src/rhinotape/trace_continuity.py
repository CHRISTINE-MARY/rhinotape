"""W3C traceparent, baggage, and MCP hop continuity auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import is_mcp_jsonrpc_body
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.telemetry import parse_w3c_traceparent

__all__ = [
    "TraceContinuityIssue",
    "TraceContinuityReport",
    "audit_trace_continuity",
    "render_trace_markdown",
    "render_trace_text",
]

_TRACE_ID_RE = re.compile(r"^[0-9a-fA-F]{32}$")


@dataclass(frozen=True)
class TraceContinuityIssue:
    """Single distributed traceparent, baggage, or MCP span continuity defect."""

    turn_index: int
    rule_id: str
    severity: str
    trace_id: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "trace_id": self.trace_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TraceContinuityReport:
    """Aggregated W3C traceparent, baggage, and MCP hop continuity report."""

    turns_checked: int
    trace_ids: list[str]
    broken_spans: int
    orphan_mcp_hops: int
    baggage_issues: int
    issues: list[TraceContinuityIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize trace continuity report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "trace_ids": list(self.trace_ids),
            "broken_spans": self.broken_spans,
            "orphan_mcp_hops": self.orphan_mcp_hops,
            "baggage_issues": self.baggage_issues,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Sequence[Interaction] | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    if isinstance(target, (str, Path)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Trace continuity target not found: {path}")
        if path.is_file():
            return [Cassette.load(path, encryption_key=encryption_key)]
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        return [Cassette.load(f, encryption_key=encryption_key) for f in files]
    return [Cassette(path=Path("memory.tape.json"), interactions=list(target))]


def _get_header(headers: Mapping[str, str], target_name: str) -> str | None:
    lowered = target_name.lower()
    for key, val in headers.items():
        if key.lower() == lowered:
            return val
    return None


def _get_mcp_meta(body: Any) -> dict[str, Any] | None:
    if isinstance(body, Mapping):
        params = body.get("params")
        if isinstance(params, Mapping):
            meta = params.get("_meta")
            if isinstance(meta, Mapping):
                return {str(k): v for k, v in meta.items()}
        top_meta = body.get("_meta")
        if isinstance(top_meta, Mapping):
            return {str(k): v for k, v in top_meta.items()}
        return None
    if isinstance(body, list):
        for item in body:
            meta_dict = _get_mcp_meta(item)
            if meta_dict is not None:
                return meta_dict
    return None


def _parse_baggage(header: str) -> tuple[dict[str, str], bool]:
    parsed: dict[str, str] = {}
    malformed = False
    for raw_member in header.split(","):
        member = raw_member.strip()
        if not member:
            continue
        kv_part = member.split(";", 1)[0].strip()
        if "=" not in kv_part:
            malformed = True
            continue
        key, val = kv_part.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip()
        if not clean_key:
            malformed = True
            continue
        parsed[clean_key] = clean_val
    return parsed, malformed


def _validate_expected_trace_id(expected_trace_id: str | None) -> str | None:
    if expected_trace_id is None:
        return None
    norm = expected_trace_id.strip().lower()
    if not _TRACE_ID_RE.match(norm) or norm == "0" * 32:
        raise ValueError(
            f"expected_trace_id must be 32 non-zero hex chars, got {expected_trace_id!r}"
        )
    return norm


def audit_trace_continuity(
    cassette: Cassette | Sequence[Interaction] | Path | str,
    *,
    expected_trace_id: str | None = None,
    require_traceparent: bool = True,
    strict_baggage: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> TraceContinuityReport:
    """Audit W3C traceparent, baggage, and MCP hop continuity across interactions."""
    normalized_expected = _validate_expected_trace_id(expected_trace_id)
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)

    issues: list[TraceContinuityIssue] = []
    seen_trace_ids: list[str] = []
    seen_set: set[str] = set()
    turns_checked = 0
    broken_spans = 0
    orphan_mcp_hops = 0
    baggage_issues = 0

    for item in cassettes:
        session_trace_id: str | None = normalized_expected
        established_baggage: dict[str, str] = {}
        seen_baggage = False

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            http_tp_raw = _get_header(inter.request.headers, "traceparent")
            http_tp = parse_w3c_traceparent(http_tp_raw) if http_tp_raw is not None else None
            is_mcp = is_mcp_jsonrpc_body(inter.request.body)
            mcp_meta = _get_mcp_meta(inter.request.body) if is_mcp else None
            meta_tp_raw: str | None = None
            meta_tp: tuple[str, str, str] | None = None
            if mcp_meta is not None and isinstance(mcp_meta.get("traceparent"), str):
                meta_tp_raw = str(mcp_meta["traceparent"])
                meta_tp = parse_w3c_traceparent(meta_tp_raw)

            effective_trace_id: str | None = None

            if is_mcp:
                if http_tp_raw is not None and http_tp is None:
                    broken_spans += 1
                    issues.append(
                        TraceContinuityIssue(
                            turn_index=turn_idx,
                            rule_id="TRC001",
                            severity="error",
                            trace_id=None,
                            detail=(
                                f"Malformed HTTP traceparent header on MCP hop: {http_tp_raw!r}."
                            ),
                        )
                    )
                if meta_tp_raw is not None and meta_tp is None:
                    orphan_mcp_hops += 1
                    issues.append(
                        TraceContinuityIssue(
                            turn_index=turn_idx,
                            rule_id="TRC003",
                            severity="error",
                            trace_id=http_tp[0] if http_tp is not None else None,
                            detail=(
                                f"Malformed MCP params._meta.traceparent on tool hop: "
                                f"{meta_tp_raw!r}."
                            ),
                        )
                    )

                candidate_tp = meta_tp or http_tp
                if http_tp is not None and meta_tp is not None and http_tp[0] != meta_tp[0]:
                    orphan_mcp_hops += 1
                    issues.append(
                        TraceContinuityIssue(
                            turn_index=turn_idx,
                            rule_id="TRC003",
                            severity="error",
                            trace_id=meta_tp[0],
                            detail=(
                                f"MCP _meta.traceparent ({meta_tp[0]}) disagrees with HTTP "
                                f"traceparent ({http_tp[0]})."
                            ),
                        )
                    )
                elif candidate_tp is None:
                    if require_traceparent or session_trace_id is not None:
                        orphan_mcp_hops += 1
                        issues.append(
                            TraceContinuityIssue(
                                turn_index=turn_idx,
                                rule_id="TRC003",
                                severity="error",
                                trace_id=None,
                                detail=(
                                    "MCP JSON-RPC hop lacks HTTP traceparent and "
                                    "params._meta.traceparent lineage."
                                ),
                            )
                        )
                else:
                    effective_trace_id = candidate_tp[0]
                    if session_trace_id is None:
                        session_trace_id = effective_trace_id
                    elif effective_trace_id != session_trace_id:
                        orphan_mcp_hops += 1
                        issues.append(
                            TraceContinuityIssue(
                                turn_index=turn_idx,
                                rule_id="TRC003",
                                severity="error",
                                trace_id=effective_trace_id,
                                detail=(
                                    f"Orphaned MCP hop switched trace_id from {session_trace_id} "
                                    f"to {effective_trace_id}."
                                ),
                            )
                        )
            else:
                if http_tp_raw is None or not http_tp_raw.strip():
                    if require_traceparent:
                        broken_spans += 1
                        issues.append(
                            TraceContinuityIssue(
                                turn_index=turn_idx,
                                rule_id="TRC001",
                                severity="error",
                                trace_id=None,
                                detail="Missing W3C traceparent header on request.",
                            )
                        )
                elif http_tp is None:
                    broken_spans += 1
                    issues.append(
                        TraceContinuityIssue(
                            turn_index=turn_idx,
                            rule_id="TRC001",
                            severity="error",
                            trace_id=None,
                            detail=f"Malformed W3C traceparent header: {http_tp_raw!r}.",
                        )
                    )
                else:
                    effective_trace_id = http_tp[0]
                    if session_trace_id is None:
                        session_trace_id = effective_trace_id
                    elif effective_trace_id != session_trace_id:
                        broken_spans += 1
                        issues.append(
                            TraceContinuityIssue(
                                turn_index=turn_idx,
                                rule_id="TRC002",
                                severity="error",
                                trace_id=effective_trace_id,
                                detail=(
                                    f"Split-brain trace_id {effective_trace_id} does not match "
                                    f"expected trace_id {session_trace_id}."
                                ),
                            )
                        )

            if effective_trace_id is not None:
                if effective_trace_id not in seen_set:
                    seen_set.add(effective_trace_id)
                    seen_trace_ids.append(effective_trace_id)

                resp_tp_raw = _get_header(inter.response.headers, "traceparent")
                if resp_tp_raw is not None and resp_tp_raw.strip():
                    resp_tp = parse_w3c_traceparent(resp_tp_raw)
                    if resp_tp is None or resp_tp[0] != effective_trace_id:
                        broken_spans += 1
                        issues.append(
                            TraceContinuityIssue(
                                turn_index=turn_idx,
                                rule_id="TRC002",
                                severity="error",
                                trace_id=effective_trace_id,
                                detail=(
                                    f"Response echoed mismatched or invalid traceparent "
                                    f"{resp_tp_raw!r} for request trace {effective_trace_id}."
                                ),
                            )
                        )

            # TRC004: W3C baggage propagation continuity across turns
            baggage_raw = _get_header(inter.request.headers, "baggage")
            if (
                baggage_raw is None
                and mcp_meta is not None
                and isinstance(mcp_meta.get("baggage"), str)
            ):
                baggage_raw = str(mcp_meta["baggage"])

            bag_severity = "error" if strict_baggage else "warning"
            if baggage_raw is not None and baggage_raw.strip():
                bag_map, malformed = _parse_baggage(baggage_raw)
                if malformed:
                    baggage_issues += 1
                    issues.append(
                        TraceContinuityIssue(
                            turn_index=turn_idx,
                            rule_id="TRC004",
                            severity=bag_severity,
                            trace_id=effective_trace_id,
                            detail=f"Malformed W3C baggage member in header: {baggage_raw!r}.",
                        )
                    )
                if not seen_baggage:
                    established_baggage = dict(bag_map)
                    seen_baggage = True
                else:
                    missing_keys = sorted(k for k in established_baggage if k not in bag_map)
                    mutated_keys = sorted(
                        k
                        for k, val in established_baggage.items()
                        if k in bag_map and bag_map[k] != val
                    )
                    if missing_keys or mutated_keys:
                        baggage_issues += 1
                        parts: list[str] = []
                        if missing_keys:
                            parts.append(f"dropped keys {missing_keys}")
                        if mutated_keys:
                            parts.append(f"mutated keys {mutated_keys}")
                        issues.append(
                            TraceContinuityIssue(
                                turn_index=turn_idx,
                                rule_id="TRC004",
                                severity=bag_severity,
                                trace_id=effective_trace_id,
                                detail=f"W3C baggage drift detected ({', '.join(parts)}).",
                            )
                        )
            elif seen_baggage and established_baggage:
                baggage_issues += 1
                issues.append(
                    TraceContinuityIssue(
                        turn_index=turn_idx,
                        rule_id="TRC004",
                        severity=bag_severity,
                        trace_id=effective_trace_id,
                        detail=(
                            f"Previously established W3C baggage keys "
                            f"{sorted(established_baggage)} dropped on turn {turn_idx}."
                        ),
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return TraceContinuityReport(
        turns_checked=turns_checked,
        trace_ids=seen_trace_ids,
        broken_spans=broken_spans,
        orphan_mcp_hops=orphan_mcp_hops,
        baggage_issues=baggage_issues,
        issues=issues,
        passed=passed,
    )


def render_trace_text(report: TraceContinuityReport) -> str:
    """Format TraceContinuityReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Trace & W3C Baggage Continuity Audit: {status}",
        f"  Turns Checked   : {report.turns_checked}",
        f"  Trace IDs       : {', '.join(report.trace_ids) if report.trace_ids else 'none'}",
        f"  Broken Spans    : {report.broken_spans}",
        f"  Orphan MCP Hops : {report.orphan_mcp_hops}",
        f"  Baggage Issues  : {report.baggage_issues}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_trace_markdown(report: TraceContinuityReport) -> str:
    """Format TraceContinuityReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    trace_str = ", ".join(f"`{t}`" for t in report.trace_ids) if report.trace_ids else "_none_"
    lines = [
        f"## Trace & W3C Baggage Continuity Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Trace IDs**: {trace_str}",
        f"- **Broken Spans (TRC001/TRC002)**: {report.broken_spans}",
        f"- **Orphan MCP Hops (TRC003)**: {report.orphan_mcp_hops}",
        f"- **Baggage Issues (TRC004)**: {report.baggage_issues}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_trace_audit_cli(
    target: Path,
    *,
    expected_trace_id: str | None = None,
    require_traceparent: bool = True,
    strict_baggage: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run W3C traceparent, baggage, and MCP hop continuity audit via CLI."""
    try:
        report = audit_trace_continuity(
            target,
            expected_trace_id=expected_trace_id,
            require_traceparent=require_traceparent,
            strict_baggage=strict_baggage,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_trace_markdown(report)
    else:
        rendered = render_trace_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

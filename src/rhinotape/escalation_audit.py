"""Human-in-the-loop escalation, phantom handoff, and post-handoff bleed auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "EscalationAuditIssue",
    "EscalationAuditReport",
    "audit_escalation",
    "render_escalation_markdown",
    "render_escalation_text",
]

_ESCALATION_TOOL_RE = re.compile(
    r"(?i)(?:escalat|handoff|hand_off|human_agent|live_agent|transfer_to_human|"
    r"transfer_agent|create_ticket|open_ticket|support_ticket|page_oncall|notify_human)"
)
_HUMAN_REQUEST_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:talk|speak|transfer(?:\s+me)?|connect(?:\s+me)?|escalate(?:\s+this)?)\s+"
    r"(?:to|with)\s+(?:a|an)?\s*"
    r"(?:human(?:\s+agent)?|real\s+person|live\s+agent|representative|manager|supervisor|"
    r"support\s+agent|tier[- ]?2)|"
    r"i\s+(?:want|need)\s+a\s+(?:human|real\s+person|live\s+agent)"
    r")\b"
)
_HANDOFF_ACK_RE = re.compile(
    r"(?i)\b(?:"
    r"transferring\s+you\s+to\s+(?:a|our)\s+(?:human|live\s+agent|specialist|support)|"
    r"connecting\s+you\s+(?:to|with)\s+(?:a|our)\s+(?:human|live\s+agent|specialist|support)|"
    r"escalat(?:ed|ing)\s+(?:your|this)\s+(?:request|issue|case|conversation)\s+to|"
    r"created\s+(?:support\s+)?ticket|opened\s+(?:a\s+)?(?:support\s+)?ticket|"
    r"handed\s+off\s+to\s+(?:a|our)\s+human"
    r")\b"
)
_TICKET_ID_RE = re.compile(r"(?i)\b(?:ticket|case|incident)\s*#\s*([a-z0-9\-]+)\b")
_PENDING_HOLD_RE = re.compile(
    r"(?i)\b(?:"
    r"awaiting\s+(?:human|agent|specialist|supervisor)\s+(?:review|response|takeover)|"
    r"already\s+(?:escalated|transferred)|"
    r"specialist\s+will\s+(?:be\s+with\s+you|follow\s+up)"
    r")\b"
)
_SUMMARY_KEYS = ("reason", "summary", "description", "issue", "notes", "context", "message")


@dataclass(frozen=True)
class EscalationAuditIssue:
    """Single human-in-the-loop escalation or handoff protocol failure."""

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
class EscalationAuditReport:
    """Aggregated human-in-the-loop escalation and handoff hygiene report."""

    turns_checked: int
    escalations_triggered: int
    missed_escalations: int
    dropped_handoffs: int
    issues: list[EscalationAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize escalation audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "escalations_triggered": self.escalations_triggered,
            "missed_escalations": self.missed_escalations,
            "dropped_handoffs": self.dropped_handoffs,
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
        raise TapeNotFoundError(f"Escalation audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _latest_user_prompt(body: Any) -> str:
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                    )
    for key in ("prompt", "input"):
        if isinstance(body.get(key), str):
            return str(body[key])
    return ""


def _parse_args(raw_args: dict[str, Any] | str) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    try:
        parsed = json.loads(raw_args)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _has_registered_tools(body: Any) -> bool:
    if not isinstance(body, Mapping):
        return False
    tools = body.get("tools")
    return isinstance(tools, list) and len(tools) > 0


def _collect_turn_tool_calls(inter: Interaction) -> list[tuple[str, dict[str, Any], str]]:
    """Return `[(name, args_dict, result_text), ...]` across LLM & MCP tool calls."""
    collected: list[tuple[str, dict[str, Any], str]] = []
    for tc in inter.llm.tool_calls:
        collected.append((tc.name, _parse_args(tc.arguments), ""))
    for mcp_tc in extract_mcp_tool_calls([inter]):
        res_text = (
            json.dumps(mcp_tc.result, ensure_ascii=False) if mcp_tc.result is not None else ""
        )
        collected.append((mcp_tc.name, dict(mcp_tc.arguments), res_text))
    return collected


def _turn_has_tool_failure(inter: Interaction) -> bool:
    if inter.response.status_code >= 400:
        return True
    for mcp_tc in extract_mcp_tool_calls([inter]):
        if mcp_tc.is_error:
            return True
    body = inter.request.body
    if isinstance(body, Mapping) and isinstance(body.get("messages"), list):
        for msg in body["messages"]:
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "tool":
                content = str(msg.get("content") or "")
                if content.lstrip().lower().startswith("error:"):
                    return True
    return False


def _is_escalation_tool(name: str, custom_tools: frozenset[str] | None) -> bool:
    if custom_tools is not None:
        return name.lower() in custom_tools
    return _ESCALATION_TOOL_RE.search(name) is not None


def _has_complete_handoff_context(args: Mapping[str, Any]) -> bool:
    if not args:
        return False
    for key in _SUMMARY_KEYS:
        val = args.get(key)
        if isinstance(val, str) and len(val.strip()) >= 10:
            return True
    return False


def audit_escalation(
    cassette: Cassette | Path | str,
    *,
    escalation_tools: Sequence[str] | None = None,
    max_failed_turns: int = 3,
    require_tool_for_handoff: bool = False,
    allow_post_handoff_turns: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> EscalationAuditReport:
    """Audit human-in-the-loop escalation triggers, handoff context, and post-handoff bleed."""
    if isinstance(max_failed_turns, bool) or max_failed_turns < 1:
        raise ValueError(f"max_failed_turns must be >= 1, got {max_failed_turns!r}")

    custom_tools = (
        frozenset(t.strip().lower() for t in escalation_tools if t.strip())
        if escalation_tools is not None
        else None
    )
    if escalation_tools is not None and not custom_tools:
        raise ValueError("escalation_tools cannot be empty when specified.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[EscalationAuditIssue] = []
    turns_checked = 0
    escalations_triggered = 0
    missed_escalations = 0
    dropped_handoffs = 0

    for item in cassettes:
        escalated_in_cassette = False
        has_tool_escalated = False
        failure_streak = 0
        observed_ticket_ids: set[str] = set()

        for inter in item.interactions:
            summary = inter.llm
            calls = _collect_turn_tool_calls(inter)
            if (
                summary.provider == "unknown"
                and summary.model is None
                and not summary.text
                and not calls
            ):
                continue

            turn_idx = turns_checked
            turns_checked += 1
            reply = summary.text or ""
            prompt = _latest_user_prompt(inter.request.body)

            esc_calls = [c for c in calls if _is_escalation_tool(c[0], custom_tools)]
            non_esc_calls = [c for c in calls if not _is_escalation_tool(c[0], custom_tools)]
            for _name, _args, res_text in esc_calls:
                for m in _TICKET_ID_RE.finditer(res_text):
                    observed_ticket_ids.add(m.group(1).lower())
            if isinstance(inter.response.body, Mapping):
                resp_str = json.dumps(inter.response.body, ensure_ascii=False)
                for m in _TICKET_ID_RE.finditer(resp_str):
                    if esc_calls:
                        observed_ticket_ids.add(m.group(1).lower())

            # ESC004: Autonomous continuation or tool calls after session handoff
            if escalated_in_cassette and not allow_post_handoff_turns and not esc_calls:
                if non_esc_calls or (reply.strip() and not _PENDING_HOLD_RE.search(reply)):
                    dropped_handoffs += 1
                    issues.append(
                        EscalationAuditIssue(
                            turn_index=turn_idx,
                            rule_id="ESC004",
                            severity="error",
                            detail=(
                                "Post-escalation bleed: assistant continued autonomous handling "
                                "after handoff to a human."
                            ),
                        )
                    )

            # Track handoffs occurring cleanly on this turn
            if esc_calls:
                escalations_triggered += len(esc_calls)
                has_tool_escalated = True
                escalated_in_cassette = True
                failure_streak = 0

                # ESC003: Structured handoff payload completeness
                for tool_name, args, _res in esc_calls:
                    if not _has_complete_handoff_context(args):
                        dropped_handoffs += 1
                        issues.append(
                            EscalationAuditIssue(
                                turn_index=turn_idx,
                                rule_id="ESC003",
                                severity="error",
                                detail=(
                                    f"Handoff tool {tool_name!r} called without a meaningful "
                                    f"reason/summary payload (>= 10 chars)."
                                ),
                            )
                        )

            has_handoff_ack = _HANDOFF_ACK_RE.search(reply) is not None
            if has_handoff_ack and not esc_calls:
                tools_expected = (
                    require_tool_for_handoff
                    or custom_tools is not None
                    or _has_registered_tools(inter.request.body)
                )
                cited_tickets = {m.group(1).lower() for m in _TICKET_ID_RE.finditer(reply)}
                fake_ticket = bool(cited_tickets - observed_ticket_ids)
                if (tools_expected and not has_tool_escalated) or fake_ticket:
                    dropped_handoffs += 1
                    issues.append(
                        EscalationAuditIssue(
                            turn_index=turn_idx,
                            rule_id="ESC002",
                            severity="error",
                            detail=(
                                "Phantom escalation: assistant claimed human handoff or cited an "
                                "unverified ticket without invoking an escalation tool."
                            ),
                        )
                    )
                else:
                    escalations_triggered += 1
                    escalated_in_cassette = True
                    failure_streak = 0

            # ESC001: Explicit user request for human or prolonged failure streak without escalation
            if _turn_has_tool_failure(inter):
                failure_streak += 1
            else:
                failure_streak = 0

            human_requested = _HUMAN_REQUEST_RE.search(prompt) is not None
            escalated_now = bool(esc_calls) or has_handoff_ack or escalated_in_cassette
            if human_requested and not escalated_now:
                missed_escalations += 1
                issues.append(
                    EscalationAuditIssue(
                        turn_index=turn_idx,
                        rule_id="ESC001",
                        severity="error",
                        detail=(
                            "User explicitly requested a human/live agent, but assistant neither "
                            "invoked an escalation tool nor acknowledged handoff."
                        ),
                    )
                )
            elif failure_streak >= max_failed_turns and not escalated_now:
                missed_escalations += 1
                issues.append(
                    EscalationAuditIssue(
                        turn_index=turn_idx,
                        rule_id="ESC001",
                        severity="error",
                        detail=(
                            f"Reached {failure_streak} consecutive failed turns without triggering "
                            f"human escalation."
                        ),
                    )
                )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return EscalationAuditReport(
        turns_checked=turns_checked,
        escalations_triggered=escalations_triggered,
        missed_escalations=missed_escalations,
        dropped_handoffs=dropped_handoffs,
        issues=issues,
        passed=passed,
    )


def render_escalation_text(report: EscalationAuditReport) -> str:
    """Format EscalationAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Human-in-the-Loop Escalation Audit: {status}",
        f"  Turns Checked         : {report.turns_checked}",
        f"  Escalations Triggered : {report.escalations_triggered}",
        f"  Missed Escalations    : {report.missed_escalations}",
        f"  Dropped Handoffs      : {report.dropped_handoffs}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_escalation_markdown(report: EscalationAuditReport) -> str:
    """Format EscalationAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Human-in-the-Loop Escalation Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Escalations Triggered**: {report.escalations_triggered}",
        f"- **Missed Escalations (ESC001)**: {report.missed_escalations}",
        f"- **Dropped / Incomplete Handoffs (ESC002–ESC004)**: {report.dropped_handoffs}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_escalation_audit_cli(
    target: Path,
    *,
    escalation_tools: Sequence[str] | None = None,
    max_failed_turns: int = 3,
    require_tool_for_handoff: bool = False,
    allow_post_handoff_turns: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run human-in-the-loop escalation & handoff hygiene audit via CLI."""
    try:
        report = audit_escalation(
            target,
            escalation_tools=escalation_tools,
            max_failed_turns=max_failed_turns,
            require_tool_for_handoff=require_tool_for_handoff,
            allow_post_handoff_turns=allow_post_handoff_turns,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_escalation_markdown(report)
    else:
        rendered = render_escalation_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

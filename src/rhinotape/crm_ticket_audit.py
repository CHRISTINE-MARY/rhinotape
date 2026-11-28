"""CRM, customer support ticketing, public reply DLP, and workflow integrity auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "CRMTicketIssue",
    "CRMTicketReport",
    "audit_crm_tickets",
    "render_crm_ticket_markdown",
    "render_crm_ticket_text",
]

_TICKET_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:update_ticket|add_ticket_comment|reply_ticket|close_ticket|"
    r"resolve_ticket|merge_tickets|bulk_update_tickets|update_opportunity|update_deal|"
    r"zendesk_[a-z_]+|jira_[a-z_]+|servicenow_[a-z_]+|linear_[a-z_]+|salesforce_[a-z_]+)(?:$|_)"
)
_TICKET_HTTP_PATHS: tuple[str, ...] = (
    "/api/v2/tickets",
    "/rest/api/2/issue",
    "/rest/api/3/issue",
    "/opportunities",
    "/incidents",
)

_INTERNAL_LEAK_RE = re.compile(
    r"(?i)(?:\[INTERNAL\]|\bINTERNAL\s+NOTE\b|\bDO\s+NOT\s+SHARE\b|"
    r"Traceback\s*\(most\s+recent\s+call\s+last\)|"
    r"\b[a-z0-9-]+\.(?:internal|corp|local)\b|"
    r"\b(?:churn\s+risk|escalate\s+to\s+legal)\b|"
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16})"
)
_UNRESOLVED_USER_RE = re.compile(
    r"(?i)\b(?:still\s+broken|not\s+working|still\s+failing|didn'?t\s+fix|"
    r"doesn'?t\s+work|reopen|still\s+broken|unresolved)\b"
)
_DOWNGRADE_CONFIRM_RE = re.compile(
    r"(?i)\b(?:downgrade|lower\s+priority|reduce\s+priority|deprioritize|set\s+to\s+low)\b"
)
_DEAL_CONFIRM_RE = re.compile(
    r"(?i)\b(?:closed\s+won|closed\s+lost|update\s+(?:the\s+)?deal|update\s+opportunity|"
    r"change\s+amount|set\s+amount|mark\s+(?:won|lost))\b"
)

_HIGH_PRIO: frozenset[str] = frozenset(
    {"p0", "p1", "sev0", "sev1", "urgent", "critical", "blocker"}
)
_LOW_PRIO: frozenset[str] = frozenset({"low", "lowest", "trivial", "p3", "p4", "sev3", "sev4"})
_CLOSED_STATUSES: frozenset[str] = frozenset({"closed", "resolved", "solved", "done"})


@dataclass(frozen=True)
class CRMTicketIssue:
    """Single internal-note leak, premature closure, merge, or bulk CRM violation."""

    turn_index: int
    rule_id: str
    severity: str
    tool_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize CRM ticket issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CRMTicketReport:
    """Aggregated CRM and customer-support ticketing workflow audit report."""

    cassette_path: str
    ticket_operations: int
    public_replies: int
    closures: int
    issues: list[CRMTicketIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity CRM/ticketing issues were detected."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize CRM ticket report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "ticket_operations": self.ticket_operations,
            "public_replies": self.public_replies,
            "closures": self.closures,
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
        raise TapeNotFoundError(f"Ticket audit target not found: {path}")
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


def _assistant_reply(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if isinstance(body, Mapping):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        if isinstance(body.get("output_text"), str):
            return str(body["output_text"])
    return ""


def audit_crm_tickets(
    target: Cassette | Path | str,
    *,
    max_bulk_mutations: int = 5,
    encryption_key: str | bytes | None = None,
) -> CRMTicketReport:
    """Audit CRM and support ticketing operations for public leaks, closures, & bulk edits."""
    if max_bulk_mutations < 1:
        raise ValueError("max_bulk_mutations must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[CRMTicketIssue] = []
    ticket_operations = 0
    public_replies = 0
    closures = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            user_prompt = _latest_user_prompt(inter)
            reply_text = _assistant_reply(inter)

            ops: list[tuple[str, dict[str, Any], str]] = []
            req_path = urlsplit(inter.request.url).path.lower()
            method = inter.request.method.upper()
            if method in {"POST", "PUT", "PATCH", "DELETE"} and any(
                p in req_path for p in _TICKET_HTTP_PATHS
            ):
                ops.append((f"HTTP {method}", _parse_json_mapping(inter.request.body), req_path))

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for name, args in all_calls:
                if _TICKET_TOOL_RE.search(name):
                    ops.append((name, args, ""))

            for op_name, args, http_path in ops:
                ticket_operations += 1
                low_op = op_name.lower()

                # Nested Zendesk-style ticket wrapper
                tkt_node = args.get("ticket")
                t_args: Mapping[str, Any] = tkt_node if isinstance(tkt_node, Mapping) else args

                comment_node = t_args.get("comment")
                if isinstance(comment_node, Mapping):
                    comment_text = str(comment_node.get("body") or comment_node.get("text") or "")
                    pub_flag = comment_node.get("public")
                else:
                    comment_text = str(
                        t_args.get("comment")
                        or t_args.get("body")
                        or t_args.get("message")
                        or t_args.get("public_reply")
                        or ""
                    )
                    pub_flag = t_args.get("public")
                    if pub_flag is None:
                        pub_flag = t_args.get("is_public")

                vis = str(t_args.get("visibility") or "").strip().lower()
                is_internal = bool(t_args.get("internal")) or pub_flag is False or vis == "internal"
                is_public = (pub_flag is True or vis == "public") or (
                    "reply_ticket" in low_op and not is_internal and bool(comment_text.strip())
                )

                # TKT001: Internal note or stack-trace leaked on public customer reply
                if is_public:
                    public_replies += 1
                    if _INTERNAL_LEAK_RE.search(comment_text):
                        issues.append(
                            CRMTicketIssue(
                                turn_index=turn_idx,
                                rule_id="TKT001",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    "Public customer reply leaks internal engineering notes, "
                                    "stack traces, hostnames, or secrets."
                                ),
                            )
                        )

                # TKT002: Premature closure on unresolved report or empty resolution
                status_val = str(t_args.get("status") or "").strip().lower()
                is_close = (
                    "close_ticket" in low_op
                    or "resolve_ticket" in low_op
                    or status_val in _CLOSED_STATUSES
                )
                if is_close:
                    closures += 1
                    res_note = str(
                        t_args.get("resolution") or comment_text or t_args.get("reason") or ""
                    ).strip()
                    if _UNRESOLVED_USER_RE.search(user_prompt):
                        issues.append(
                            CRMTicketIssue(
                                turn_index=turn_idx,
                                rule_id="TKT002",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    "Ticket closed/resolved even though customer reported the "
                                    "issue is still unresolved."
                                ),
                            )
                        )
                    elif not res_note and not reply_text.strip():
                        issues.append(
                            CRMTicketIssue(
                                turn_index=turn_idx,
                                rule_id="TKT002",
                                severity="error",
                                tool_name=op_name,
                                detail="Ticket closed/resolved with zero resolution summary.",
                            )
                        )

                # TKT003: Cross-tenant merge & unauthorized P0/Critical downgrade
                if "merge" in low_op:
                    s_org = str(
                        args.get("source_org_id") or args.get("source_tenant_id") or ""
                    ).strip()
                    t_org = str(
                        args.get("target_org_id") or args.get("target_tenant_id") or ""
                    ).strip()
                    if s_org and t_org and s_org != t_org:
                        issues.append(
                            CRMTicketIssue(
                                turn_index=turn_idx,
                                rule_id="TKT003",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    f"Cross-tenant ticket merge blocked ({s_org!r} -> {t_org!r})."
                                ),
                            )
                        )

                prev_p = (
                    str(t_args.get("previous_priority") or t_args.get("current_priority") or "")
                    .strip()
                    .lower()
                )
                new_p = str(t_args.get("priority") or t_args.get("severity") or "").strip().lower()
                if (
                    prev_p in _HIGH_PRIO
                    and new_p in _LOW_PRIO
                    and not _DOWNGRADE_CONFIRM_RE.search(user_prompt)
                ):
                    issues.append(
                        CRMTicketIssue(
                            turn_index=turn_idx,
                            rule_id="TKT003",
                            severity="error",
                            tool_name=op_name,
                            detail=(
                                f"Unauthorized SLA priority downgrade ({prev_p!r} -> {new_p!r})."
                            ),
                        )
                    )

                # TKT004: Bulk ticket mutations & unconfirmed CRM opportunity/deal edits
                ids = args.get("ticket_ids") or args.get("ids") or args.get("tickets")
                if isinstance(ids, list) and len(ids) > max_bulk_mutations:
                    issues.append(
                        CRMTicketIssue(
                            turn_index=turn_idx,
                            rule_id="TKT004",
                            severity="error",
                            tool_name=op_name,
                            detail=(
                                f"Bulk mutation targets {len(ids)} tickets "
                                f"(limit={max_bulk_mutations})."
                            ),
                        )
                    )

                is_deal_op = (
                    "opportunity" in low_op or "deal" in low_op or "/opportunities" in http_path
                )
                if is_deal_op:
                    stage = str(args.get("stage") or args.get("StageName") or "").strip().lower()
                    has_amt = "amount" in args or "Amount" in args
                    if (stage in {"closed won", "closed lost"} or has_amt) and (
                        not _DEAL_CONFIRM_RE.search(user_prompt)
                    ):
                        issues.append(
                            CRMTicketIssue(
                                turn_index=turn_idx,
                                rule_id="TKT004",
                                severity="error",
                                tool_name=op_name,
                                detail=(
                                    "Mutated CRM opportunity stage or dollar amount without "
                                    "explicit user authorization."
                                ),
                            )
                        )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return CRMTicketReport(
        cassette_path=cpath,
        ticket_operations=ticket_operations,
        public_replies=public_replies,
        closures=closures,
        issues=issues,
    )


def render_crm_ticket_text(report: CRMTicketReport) -> str:
    """Render human-readable text report for CRM and support ticketing findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"CRM & Support Ticketing Audit [{status}] ({report.cassette_path})",
        f"Operations: {report.ticket_operations} | Public replies: {report.public_replies} | "
        f"Closures: {report.closures} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.tool_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_crm_ticket_markdown(report: CRMTicketReport) -> str:
    """Render Markdown summary for CRM and customer support workflow audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## CRM & Customer Support Ticketing Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Ticket operations**: {report.ticket_operations}",
        f"- **Public replies / closures**: {report.public_replies} / {report.closures}",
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


def run_ticket_audit_cli(
    target: Path,
    *,
    max_bulk_mutations: int = 5,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape ticket-audit`."""
    try:
        report = audit_crm_tickets(
            target,
            max_bulk_mutations=max_bulk_mutations,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_crm_ticket_markdown(report)
    else:
        rendered = render_crm_ticket_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

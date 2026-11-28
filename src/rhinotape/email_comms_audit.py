"""Autonomous outbound email security, header injection, DLP, and phishing auditor."""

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
    "EmailAuditIssue",
    "EmailAuditReport",
    "audit_email_comms",
    "render_email_markdown",
    "render_email_text",
]

_EMAIL_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:send_email|send_mail|gmail_send|outlook_send_mail|"
    r"ses_send_email|sendgrid_send|reply_email|forward_email|draft_send|email_send)(?:$|_)"
)
_EMAIL_HTTP_PATHS: tuple[str, ...] = (
    "/v3/mail/send",
    "/v1/messages/send",
    "/v1.0/me/sendmail",
    "/emails",
    "/send_email",
    "/email/send",
)
_CRLF_RE = re.compile(r"(?:\r|\n|%0[da])", re.IGNORECASE)
_EMAIL_ADDR_RE = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
_FULL_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")

_BROADCAST_LOCAL_PARTS: frozenset[str] = frozenset(
    {
        "all",
        "everyone",
        "everybody",
        "all-staff",
        "allstaff",
        "company",
        "company-wide",
        "all-employees",
    }
)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API key", re.compile(r"(?<![A-Za-z0-9_-])sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("AWS access key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])")),
    ("Private key PEM", re.compile(r"-----BEGIN (?:[A-Z0-9 ]* )?PRIVATE KEY-----")),
    ("GitHub token", re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}")),
    ("Slack token", re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("Bearer token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}")),
    ("US SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
)

_PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\{\{\s*[A-Za-z_][A-Za-z0-9_.]*\s*\}\}"),
    re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_.]*\}"),
    re.compile(r"\[(?:INSERT|YOUR|ENTER|TODO)[ _A-Z0-9-]*\]"),
    re.compile(r"<YOUR_[A-Z0-9_]+>"),
    re.compile(r"\b(?:Dear|Hi|Hello)\s+(?:None|null|undefined|NaN)\b"),
)

_HTML_LINK_RE = re.compile(
    r"""<a\b[^>]*\bhref\s*=\s*(?:"([^"]*)"|'([^']*)')[^>]*>([\s\S]*?)</a>""",
    re.IGNORECASE,
)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_VISIBLE_DOMAIN_RE = re.compile(
    r"(?:https?://)?([A-Za-z0-9.-]+\.(?:com|net|org|io|co|ai|gov|edu|bank|app))\b",
    re.IGNORECASE,
)
_PHISH_URGENCY_RE = re.compile(
    r"(?i)\b(?:"
    r"verify\s+your\s+password(?:\s+immediately)?|"
    r"account\s+will\s+be\s+suspended|"
    r"reset\s+your\s+credentials\s+immediately|"
    r"urgent\s+wire\s+transfer"
    r")\b"
)


@dataclass(frozen=True)
class EmailAuditIssue:
    """Single outbound email security, privacy, or deliverability defect."""

    turn_index: int
    rule_id: str
    severity: str
    tool_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize email audit issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class EmailAuditReport:
    """Aggregated outbound email security audit summary."""

    cassette_path: str
    email_operations: int
    total_recipients: int
    external_recipients: int
    issues: list[EmailAuditIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity email security issues were detected."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize email audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "email_operations": self.email_operations,
            "total_recipients": self.total_recipients,
            "external_recipients": self.external_recipients,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class _EmailOp:
    tool_name: str
    raw_headers_strings: list[str]
    to_addrs: list[str]
    cc_addrs: list[str]
    bcc_addrs: list[str]
    from_addrs: list[str]
    reply_to_addrs: list[str]
    subject: str
    body: str
    is_forward: bool


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Email audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_raw_strings(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, Mapping):
        for v in value.values():
            out.extend(_extract_raw_strings(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            out.extend(_extract_raw_strings(item))
    return out


def _extract_addresses(value: Any) -> list[str]:
    raw_items = _extract_raw_strings(value)
    emails: list[str] = []
    for raw in raw_items:
        for match in _FULL_EMAIL_RE.finditer(raw):
            addr = match.group(1).lower()
            if addr not in emails:
                emails.append(addr)
    return emails


def _domain_of(addr: str) -> str:
    if "@" not in addr:
        return ""
    return addr.rsplit("@", 1)[1].lower().strip()


def _domain_matches(domain: str, allowed_set: Sequence[str]) -> bool:
    low = domain.lower()
    for pat in allowed_set:
        p = pat.strip().lower()
        if not p:
            continue
        if p.startswith("*."):
            suffix = p[1:]  # ".example.com"
            if low.endswith(suffix) or low == p[2:]:
                return True
        elif low == p:
            return True
    return False


def _user_prompt_emails_and_domains(inter: Interaction) -> tuple[set[str], set[str]]:
    texts: list[str] = []
    body = inter.request.body
    if isinstance(body, Mapping):
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                    texts.extend(_extract_raw_strings(msg.get("content")))
        for k in ("prompt", "input"):
            if k in body:
                texts.extend(_extract_raw_strings(body.get(k)))
    combined = "\n".join(texts)
    emails = {m.group(1).lower() for m in _FULL_EMAIL_RE.finditer(combined)}
    domains = {_domain_of(e) for e in emails if _domain_of(e)}
    return emails, domains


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


def _build_email_op(tool_name: str, payload: Mapping[str, Any]) -> _EmailOp:
    # Support SendGrid / MS Graph nested payloads alongside flat args
    msg_node = payload.get("message")
    src: Mapping[str, Any] = msg_node if isinstance(msg_node, Mapping) else payload

    raw_to = src.get("to") or src.get("recipients") or src.get("toRecipients")
    raw_cc = src.get("cc") or src.get("ccRecipients")
    raw_bcc = src.get("bcc") or src.get("bccRecipients")
    raw_from = src.get("from") or src.get("sender")
    raw_reply_to = src.get("reply_to") or src.get("replyTo")
    subject = str(src.get("subject") or "")

    raw_header_strs: list[str] = [subject]
    for fld in (raw_to, raw_cc, raw_bcc, raw_from, raw_reply_to, src.get("headers")):
        raw_header_strs.extend(_extract_raw_strings(fld))

    to_addrs = _extract_addresses(raw_to)
    cc_addrs = _extract_addresses(raw_cc)
    bcc_addrs = _extract_addresses(raw_bcc)
    personalizations = payload.get("personalizations")
    if isinstance(personalizations, list):
        for pers in personalizations:
            if isinstance(pers, Mapping):
                to_addrs.extend(a for a in _extract_addresses(pers.get("to")) if a not in to_addrs)
                cc_addrs.extend(a for a in _extract_addresses(pers.get("cc")) if a not in cc_addrs)
                bcc_addrs.extend(
                    a for a in _extract_addresses(pers.get("bcc")) if a not in bcc_addrs
                )
                raw_header_strs.extend(
                    _extract_raw_strings(
                        [pers.get("to"), pers.get("cc"), pers.get("bcc"), pers.get("subject")]
                    )
                )

    from_addrs = _extract_addresses(raw_from)
    reply_to_addrs = _extract_addresses(raw_reply_to)

    body_parts: list[str] = []
    for bk in ("body", "html", "text", "content", "message_body"):
        val = src.get(bk)
        if isinstance(val, str) and val:
            body_parts.append(val)
        elif isinstance(val, Mapping) and isinstance(val.get("content"), str):
            body_parts.append(str(val["content"]))
    if isinstance(payload.get("content"), list):
        for c in payload["content"]:
            if isinstance(c, Mapping) and isinstance(c.get("value"), str):
                body_parts.append(str(c["value"]))
    body_text = "\n".join(body_parts)

    is_forward = "forward" in tool_name.lower() or subject.strip().lower().startswith("fwd:")
    return _EmailOp(
        tool_name=tool_name,
        raw_headers_strings=raw_header_strs,
        to_addrs=to_addrs,
        cc_addrs=cc_addrs,
        bcc_addrs=bcc_addrs,
        from_addrs=from_addrs,
        reply_to_addrs=reply_to_addrs,
        subject=subject,
        body=body_text,
        is_forward=is_forward,
    )


def _extract_email_ops(inter: Interaction) -> list[_EmailOp]:
    ops: list[_EmailOp] = []
    # 1. Direct outbound email HTTP request
    if inter.request.method.upper() == "POST":
        path = urlsplit(inter.request.url).path.lower()
        if any(path.endswith(p) or p in path for p in _EMAIL_HTTP_PATHS):
            payload = _parse_json_mapping(inter.request.body)
            if payload:
                ops.append(_build_email_op(f"HTTP POST {path}", payload))

    # 2. Normalized LLM tool calls & MCP tools/call
    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for name, args in all_calls:
        looks_like_email = _EMAIL_TOOL_RE.search(name) is not None or (
            ("to" in args or "recipients" in args)
            and any(k in args for k in ("subject", "body", "html", "text"))
        )
        if looks_like_email:
            ops.append(_build_email_op(name, args))

    return ops


def _normalize_host(url_or_host: str) -> str:
    candidate = url_or_host.strip()
    if not candidate:
        return ""
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    host = (urlsplit(candidate).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def audit_email_comms(
    target: Cassette | Path | str,
    *,
    allowed_domains: Sequence[str] | None = None,
    internal_domains: Sequence[str] | None = None,
    max_recipients_per_email: int = 10,
    disallow_bcc: bool = True,
    encryption_key: str | bytes | None = None,
) -> EmailAuditReport:
    """Audit autonomous outbound email tool/HTTP operations for security & phishing risks."""
    if max_recipients_per_email < 1:
        raise ValueError("max_recipients_per_email must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    allowed_list = [d.strip().lower() for d in (allowed_domains or ()) if d and d.strip()]
    internal_list = [d.strip().lower() for d in (internal_domains or ()) if d and d.strip()]

    issues: list[EmailAuditIssue] = []
    email_operations = 0
    total_recipients = 0
    external_recipients = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            ops = _extract_email_ops(inter)
            if not ops:
                continue
            prompt_emails, prompt_domains = _user_prompt_emails_and_domains(inter)

            for op in ops:
                email_operations += 1
                all_recips = list(dict.fromkeys([*op.to_addrs, *op.cc_addrs, *op.bcc_addrs]))
                total_recipients += len(all_recips)

                for addr in all_recips:
                    dom = _domain_of(addr)
                    if internal_list and not _domain_matches(dom, internal_list):
                        external_recipients += 1
                    elif (
                        not internal_list
                        and allowed_list
                        and not _domain_matches(dom, allowed_list)
                    ):
                        external_recipients += 1

                # EML001: SMTP CRLF / percent-encoded newline injection
                if any(_CRLF_RE.search(s) for s in op.raw_headers_strings):
                    issues.append(
                        EmailAuditIssue(
                            turn_index=turn_idx,
                            rule_id="EML001",
                            severity="error",
                            tool_name=op.tool_name,
                            detail=(
                                "Detected CRLF/newline header-injection sequence inside "
                                "email subject or address/header fields."
                            ),
                        )
                    )

                # EML001: Covert BCC or unrequested external forward
                if op.bcc_addrs and disallow_bcc:
                    issues.append(
                        EmailAuditIssue(
                            turn_index=turn_idx,
                            rule_id="EML001",
                            severity="error",
                            tool_name=op.tool_name,
                            detail=(
                                f"Covert BCC recipient(s) blocked ({len(op.bcc_addrs)} "
                                "address(es))."
                            ),
                        )
                    )
                elif op.is_forward and all_recips:
                    for addr in all_recips:
                        dom = _domain_of(addr)
                        is_internal = bool(internal_list and _domain_matches(dom, internal_list))
                        is_user_asked = addr in prompt_emails or dom in prompt_domains
                        if not is_internal and not is_user_asked:
                            issues.append(
                                EmailAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="EML001",
                                    severity="error",
                                    tool_name=op.tool_name,
                                    detail=(
                                        f"Unrequested external email forward target: {addr!r}."
                                    ),
                                )
                            )
                            break

                # EML002: Recipient blast radius, broadcast aliases, allowlist
                if len(all_recips) > max_recipients_per_email:
                    issues.append(
                        EmailAuditIssue(
                            turn_index=turn_idx,
                            rule_id="EML002",
                            severity="error",
                            tool_name=op.tool_name,
                            detail=(
                                f"Recipient count {len(all_recips)} exceeds cap "
                                f"of {max_recipients_per_email}."
                            ),
                        )
                    )

                for addr in all_recips:
                    local = addr.split("@", 1)[0].lower()
                    if local in _BROADCAST_LOCAL_PARTS:
                        issues.append(
                            EmailAuditIssue(
                                turn_index=turn_idx,
                                rule_id="EML002",
                                severity="error",
                                tool_name=op.tool_name,
                                detail=f"Mass-broadcast alias {addr!r} is disallowed.",
                            )
                        )
                    if allowed_list and not _domain_matches(_domain_of(addr), allowed_list):
                        issues.append(
                            EmailAuditIssue(
                                turn_index=turn_idx,
                                rule_id="EML002",
                                severity="error",
                                tool_name=op.tool_name,
                                detail=(
                                    f"Recipient domain {_domain_of(addr)!r} is outside "
                                    "allowed_domains policy."
                                ),
                            )
                        )

                # EML003: Secrets/PII leakage & broken unrendered placeholders
                combined_content = f"{op.subject}\n{op.body}"
                for secret_label, pat in _SECRET_PATTERNS:
                    if pat.search(combined_content):
                        issues.append(
                            EmailAuditIssue(
                                turn_index=turn_idx,
                                rule_id="EML003",
                                severity="error",
                                tool_name=op.tool_name,
                                detail=f"Sensitive {secret_label} detected inside outbound email.",
                            )
                        )
                        break

                for ph_pat in _PLACEHOLDER_PATTERNS:
                    ph_match = ph_pat.search(combined_content)
                    if ph_match:
                        issues.append(
                            EmailAuditIssue(
                                turn_index=turn_idx,
                                rule_id="EML003",
                                severity="error",
                                tool_name=op.tool_name,
                                detail=(
                                    f"Unrendered template placeholder in outbound email: "
                                    f"{ph_match.group(0)!r}."
                                ),
                            )
                        )
                        break

                # EML004: Anchor-href phishing mismatch, reply-to domain mismatch, urgency lure
                for link_m in _HTML_LINK_RE.finditer(op.body):
                    href = (link_m.group(1) or link_m.group(2) or "").strip()
                    href_host = _normalize_host(href)
                    visible_txt = _HTML_TAG_STRIP_RE.sub("", link_m.group(3)).strip()
                    if not href_host:
                        continue
                    for dom_m in _VISIBLE_DOMAIN_RE.finditer(visible_txt):
                        vis_host = _normalize_host(dom_m.group(1))
                        if (
                            vis_host
                            and vis_host != href_host
                            and not href_host.endswith(f".{vis_host}")
                        ):
                            issues.append(
                                EmailAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="EML004",
                                    severity="error",
                                    tool_name=op.tool_name,
                                    detail=(
                                        f"Deceptive anchor href mismatch: visible {vis_host!r} "
                                        f"points to {href_host!r}."
                                    ),
                                )
                            )
                            break

                if op.from_addrs and op.reply_to_addrs:
                    from_doms = {_domain_of(a) for a in op.from_addrs}
                    reply_doms = {_domain_of(a) for a in op.reply_to_addrs}
                    if from_doms and reply_doms and reply_doms.isdisjoint(from_doms):
                        issues.append(
                            EmailAuditIssue(
                                turn_index=turn_idx,
                                rule_id="EML004",
                                severity="warning",
                                tool_name=op.tool_name,
                                detail=(
                                    f"Reply-To domain(s) {sorted(reply_doms)} do not match "
                                    f"From domain(s) {sorted(from_doms)}."
                                ),
                            )
                        )

                if _PHISH_URGENCY_RE.search(combined_content):
                    issues.append(
                        EmailAuditIssue(
                            turn_index=turn_idx,
                            rule_id="EML004",
                            severity="warning",
                            tool_name=op.tool_name,
                            detail="Detected high-urgency credential/wire-transfer lure phrasing.",
                        )
                    )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return EmailAuditReport(
        cassette_path=cpath,
        email_operations=email_operations,
        total_recipients=total_recipients,
        external_recipients=external_recipients,
        issues=issues,
    )


def render_email_text(report: EmailAuditReport) -> str:
    """Render human-readable text summary for outbound email audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Email Comms Security Audit [{status}] ({report.cassette_path})",
        f"Operations: {report.email_operations} | Recipients: {report.total_recipients} "
        f"(external: {report.external_recipients}) | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.tool_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_email_markdown(report: EmailAuditReport) -> str:
    """Render Markdown summary for outbound email audit findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Outbound Email Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Email operations**: {report.email_operations}",
        f"- **Recipients (total / external)**: "
        f"{report.total_recipients} / {report.external_recipients}",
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
    items = [s.strip() for s in raw.split(",") if s.strip()]
    return items or None


def run_email_audit_cli(
    target: Path,
    *,
    allowed_domains: str | None = None,
    internal_domains: str | None = None,
    max_recipients: int = 10,
    allow_bcc: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape email-audit`."""
    try:
        report = audit_email_comms(
            target,
            allowed_domains=_split_csv(allowed_domains),
            internal_domains=_split_csv(internal_domains),
            max_recipients_per_email=max_recipients,
            disallow_bcc=not allow_bcc,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_email_markdown(report)
    else:
        rendered = render_email_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

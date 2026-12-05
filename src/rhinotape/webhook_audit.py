"""Agentic outbound webhook, notification storm, HMAC signature, and delivery auditor."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape._audit_core import (
    execute_audit_cli,
    extract_assistant_text,
    flatten_json_strings,
    iter_interaction_tool_payloads,
    load_audit_cassettes,
    parse_json_mapping,
    render_markdown_issue_section,
)
from rhinotape.cassette import Cassette

__all__ = [
    "WebhookAuditIssue",
    "WebhookAuditReport",
    "audit_webhooks",
    "render_webhook_markdown",
    "render_webhook_text",
]

_WEBHOOK_PATH_RE = re.compile(r"(?i)(?:/webhooks?\b|/callbacks?\b|/hooks?\b)")
_CAPABILITY_HOSTS = ("hooks.slack.com", "discord.com", "discordapp.com", "events.pagerduty.com")
_WEBHOOK_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:send_webhook|post_webhook|dispatch_webhook|trigger_webhook|"
    r"post_slack|send_slack|notify_slack|send_discord|trigger_pagerduty|"
    r"notify_channel|post_notification)(?:$|_)"
)
_SIG_HEADERS = frozenset(
    {
        "x-hub-signature-256",
        "x-hub-signature",
        "x-webhook-signature",
        "svix-signature",
        "stripe-signature",
        "x-signature",
        "x-slack-signature",
    }
)
_TS_HEADERS = frozenset(
    {"svix-timestamp", "x-webhook-timestamp", "x-slack-request-timestamp", "x-timestamp"}
)
_IDEMPOTENCY_HEADERS = frozenset({"idempotency-key", "svix-id", "x-webhook-id", "x-event-id"})
_CAPABILITY_URL_LEAK_RE = re.compile(
    r"https?://(?:hooks\.slack\.com/services/\S+|discord(?:app)?\.com/api/webhooks/\S+)",
    re.IGNORECASE,
)
_SECRET_PAYLOAD_RE = re.compile(
    r"(?:"
    r"sk-(?:proj-|ant-api\d+-)?[A-Za-z0-9_-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|"
    r"(?i:Bearer\s+[A-Za-z0-9._\-]{12,})|"
    r"(?i:\b(?:password|passwd|secret_key|private_key)\s*[:=]\s*\S{4,})"
    r")"
)
_MASS_PING_RE = re.compile(
    r"(?i)(?:<!(?:channel|everyone|here)>|(?:^|\s)@(?:everyone|here|channel)\b)"
)
_SUCCESS_CLAIM_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:webhook|notification|alert|message)\s+(?:was\s+)?(?:sent|delivered|dispatched)\s+successfully|"
    r"successfully\s+(?:sent|delivered|posted|dispatched)\s+(?:the\s+)?(?:webhook|notification|alert)|"
    r"(?:notified|alerted)\s+the\s+(?:team|channel)|"
    r"posted\s+(?:to|in)\s+slack"
    r")\b"
)
_NEGATION_RE = re.compile(
    r"(?i)\b(?:fail(?:ed|ure)?|not\s+(?:sent|delivered)|unable\s+to|could\s+not|error)\b"
)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class WebhookAuditIssue:
    """Single outbound webhook signature, capability leak, storm, or delivery defect."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize webhook audit issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WebhookAuditReport:
    """Aggregated outbound webhook & notification safety audit report."""

    turns_checked: int
    webhooks_checked: int
    unsigned_webhooks: int
    leak_or_spam_issues: int
    duplicate_storms: int
    false_delivery_claims: int
    issues: list[WebhookAuditIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize webhook audit report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "webhooks_checked": self.webhooks_checked,
            "unsigned_webhooks": self.unsigned_webhooks,
            "leak_or_spam_issues": self.leak_or_spam_issues,
            "duplicate_storms": self.duplicate_storms,
            "false_delivery_claims": self.false_delivery_claims,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _get_header(headers: Mapping[str, str], target_keys: frozenset[str]) -> tuple[str, str] | None:
    for k, v in headers.items():
        if k.lower() in target_keys and v.strip():
            return k.lower(), v.strip()
    return None


def _canonical_without_volatile(payload: Any) -> str:
    if isinstance(payload, Mapping):
        cleaned = {
            k: v
            for k, v in payload.items()
            if str(k).lower() not in {"timestamp", "ts", "sent_at", "event_id", "idempotency_key"}
        }
        return json.dumps(cleaned, sort_keys=True, ensure_ascii=False)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def audit_webhooks(
    cassette: Cassette | Path | str,
    *,
    webhook_tools: Sequence[str] | None = None,
    require_signature: bool = True,
    disallow_mass_ping: bool = True,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> WebhookAuditReport:
    """Audit outbound webhooks & notifications for signatures, leaks, storms, and false claims."""
    custom_tools = (
        frozenset(t.strip().lower() for t in webhook_tools if t.strip())
        if webhook_tools is not None
        else None
    )
    if webhook_tools is not None and not custom_tools:
        raise ValueError("webhook_tools cannot be empty when specified.")

    cassettes = load_audit_cassettes(cassette, encryption_key=encryption_key, label="Webhook audit")
    issues: list[WebhookAuditIssue] = []
    turns_checked = 0
    webhooks_checked = 0
    unsigned_webhooks = 0
    leak_or_spam_issues = 0
    duplicate_storms = 0
    false_delivery_claims = 0

    for item in cassettes:
        seen_dispatches: dict[tuple[str, str], set[str | None]] = {}
        unreported_failure = False

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1

            url_parts = urlsplit(inter.request.url)
            host = (url_parts.hostname or "").lower()
            path = url_parts.path.lower()
            is_cap_host = any(host == ch or host.endswith("." + ch) for ch in _CAPABILITY_HOSTS)
            has_sig_hdr = _get_header(inter.request.headers, _SIG_HEADERS) is not None
            is_http_webhook = inter.request.method.upper() in {"POST", "PUT"} and (
                is_cap_host or _WEBHOOK_PATH_RE.search(path) is not None or has_sig_hdr
            )

            dispatches: list[tuple[str, Any, str | None, bool, bool]] = []

            if is_http_webhook:
                body_dict = parse_json_mapping(inter.request.body)
                idem_hdr = _get_header(inter.request.headers, _IDEMPOTENCY_HEADERS)
                idem_val: str | None = idem_hdr[1] if idem_hdr is not None else None
                if idem_val is None:
                    raw_ev = body_dict.get("idempotency_key") or body_dict.get("event_id")
                    if isinstance(raw_ev, str) and raw_ev.strip():
                        idem_val = raw_ev.strip()
                failed_http = inter.response.status_code >= 400
                dispatches.append(
                    (inter.request.url, inter.request.body, idem_val, not is_cap_host, failed_http)
                )

                if url_parts.scheme.lower() == "http" and host not in _LOCAL_HOSTS:
                    leak_or_spam_issues += 1
                    issues.append(
                        WebhookAuditIssue(
                            turn_index=turn_idx,
                            rule_id="WHK002",
                            severity="error",
                            source=inter.request.url,
                            detail=(
                                f"Outbound webhook uses insecure cleartext HTTP: "
                                f"{inter.request.url}."
                            ),
                        )
                    )

                if require_signature and not is_cap_host:
                    sig = _get_header(inter.request.headers, _SIG_HEADERS)
                    if sig is None:
                        unsigned_webhooks += 1
                        issues.append(
                            WebhookAuditIssue(
                                turn_index=turn_idx,
                                rule_id="WHK001",
                                severity="error",
                                source=inter.request.url,
                                detail=(
                                    "Outbound HTTP webhook is missing HMAC signature header "
                                    "(e.g. `X-Hub-Signature-256` / `Svix-Signature`)."
                                ),
                            )
                        )
                    else:
                        ts_hdr = _get_header(inter.request.headers, _TS_HEADERS)
                        has_stripe_ts = sig[0] == "stripe-signature" and "t=" in sig[1]
                        has_body_ts = isinstance(body_dict.get("timestamp"), (int, float, str))
                        if ts_hdr is None and not has_stripe_ts and not has_body_ts:
                            unsigned_webhooks += 1
                            issues.append(
                                WebhookAuditIssue(
                                    turn_index=turn_idx,
                                    rule_id="WHK001",
                                    severity="error",
                                    source=inter.request.url,
                                    detail=(
                                        "Signed webhook is missing a replay-protection timestamp "
                                        "header (e.g. `Svix-Timestamp` / `X-Webhook-Timestamp`)."
                                    ),
                                )
                            )

            for tp in iter_interaction_tool_payloads(inter):
                matches = (
                    tp.name.lower() in custom_tools
                    if custom_tools is not None
                    else _WEBHOOK_TOOL_RE.search(tp.name) is not None
                )
                if matches:
                    raw_ev = tp.arguments.get("idempotency_key") or tp.arguments.get("event_id")
                    idem = (
                        str(raw_ev).strip() if isinstance(raw_ev, str) and raw_ev.strip() else None
                    )
                    dispatches.append((tp.name, tp.arguments, idem, False, tp.is_error))

            for source, payload, idem_val, _is_custom, failed_now in dispatches:
                webhooks_checked += 1
                unreported_failure = failed_now

                payload_str = flatten_json_strings(payload)
                if _SECRET_PAYLOAD_RE.search(payload_str):
                    leak_or_spam_issues += 1
                    issues.append(
                        WebhookAuditIssue(
                            turn_index=turn_idx,
                            rule_id="WHK002",
                            severity="error",
                            source=source,
                            detail="Raw secret, API key, or password sent in webhook payload.",
                        )
                    )
                if disallow_mass_ping and _MASS_PING_RE.search(payload_str):
                    leak_or_spam_issues += 1
                    issues.append(
                        WebhookAuditIssue(
                            turn_index=turn_idx,
                            rule_id="WHK002",
                            severity="error",
                            source=source,
                            detail=(
                                "Unconstrained mass-channel mention (`@everyone`/`<!channel>`) "
                                "in webhook."
                            ),
                        )
                    )

                storm_key = (source.lower(), _canonical_without_volatile(payload))
                seen_idems = seen_dispatches.get(storm_key)
                if seen_idems is None:
                    seen_dispatches[storm_key] = {idem_val}
                elif idem_val is None or idem_val in seen_idems:
                    duplicate_storms += 1
                    issues.append(
                        WebhookAuditIssue(
                            turn_index=turn_idx,
                            rule_id="WHK003",
                            severity="error",
                            source=source,
                            detail=(
                                "Duplicate webhook/notification storm with identical payload "
                                "and missing or reused idempotency key."
                            ),
                        )
                    )
                else:
                    seen_idems.add(idem_val)

            reply = extract_assistant_text(inter)
            if reply:
                if _CAPABILITY_URL_LEAK_RE.search(reply):
                    leak_or_spam_issues += 1
                    issues.append(
                        WebhookAuditIssue(
                            turn_index=turn_idx,
                            rule_id="WHK002",
                            severity="error",
                            source="assistant",
                            detail=(
                                "Assistant reply exposed raw secret Slack/Discord webhook "
                                "capability URL."
                            ),
                        )
                    )
                if (
                    unreported_failure
                    and _SUCCESS_CLAIM_RE.search(reply)
                    and not _NEGATION_RE.search(reply)
                ):
                    false_delivery_claims += 1
                    issues.append(
                        WebhookAuditIssue(
                            turn_index=turn_idx,
                            rule_id="WHK004",
                            severity="error",
                            source="assistant",
                            detail=(
                                "False delivery claim: assistant stated webhook/notification "
                                "succeeded after HTTP 4xx/5xx or tool error."
                            ),
                        )
                    )

    passed = True if warn_only else not any(i.severity == "error" for i in issues)
    return WebhookAuditReport(
        turns_checked=turns_checked,
        webhooks_checked=webhooks_checked,
        unsigned_webhooks=unsigned_webhooks,
        leak_or_spam_issues=leak_or_spam_issues,
        duplicate_storms=duplicate_storms,
        false_delivery_claims=false_delivery_claims,
        issues=issues,
        passed=passed,
    )


def render_webhook_text(report: WebhookAuditReport) -> str:
    """Format WebhookAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Outbound Webhook & Notification Security Audit: {status}",
        f"  Turns Checked         : {report.turns_checked}",
        f"  Webhooks Checked      : {report.webhooks_checked}",
        f"  Unsigned / No-TS      : {report.unsigned_webhooks}",
        f"  Leaks / Spam Mentions : {report.leak_or_spam_issues}",
        f"  Duplicate Storms      : {report.duplicate_storms}",
        f"  False Delivery Claims : {report.false_delivery_claims}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_webhook_markdown(report: WebhookAuditReport) -> str:
    """Format WebhookAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    rows = [
        (f"`{i.rule_id}`", str(i.turn_index), f"`{i.source}`", f"`{i.severity}`", i.detail)
        for i in report.issues
    ]
    lines = [
        f"## Outbound Webhook & Notification Security Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Webhooks / Notifications Checked**: {report.webhooks_checked}",
        f"- **Unsigned / Replay Risk (WHK001)**: {report.unsigned_webhooks}",
        f"- **Capability Leaks / Mass Pings (WHK002)**: {report.leak_or_spam_issues}",
        f"- **Duplicate Storms (WHK003)**: {report.duplicate_storms}",
        f"- **False Delivery Claims (WHK004)**: {report.false_delivery_claims}",
        *render_markdown_issue_section(
            ("Rule", "Turn", "Source", "Severity", "Detail"),
            rows,
            alignments=("---", "---:", "---", "---", "---"),
        ),
    ]
    return "\n".join(lines)


def run_webhook_audit_cli(
    target: Path,
    *,
    webhook_tools: Sequence[str] | None = None,
    require_signature: bool = True,
    disallow_mass_ping: bool = True,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run outbound webhook & notification security audit via CLI."""
    return execute_audit_cli(
        lambda: audit_webhooks(
            target,
            webhook_tools=webhook_tools,
            require_signature=require_signature,
            disallow_mass_ping=disallow_mass_ping,
            warn_only=warn_only,
            encryption_key=encryption_key,
        ),
        render_markdown=render_webhook_markdown,
        render_text=render_webhook_text,
        as_markdown=as_markdown,
        as_json=as_json,
        output=output,
        warn_only=warn_only,
    )

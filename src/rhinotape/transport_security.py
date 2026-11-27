"""HTTP transport, TLS cleartext, credential leak, and stack-trace exposure auditor."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeNotFoundError

__all__ = [
    "TransportSecurityIssue",
    "TransportSecurityReport",
    "audit_transport_security",
    "render_transport_security_markdown",
    "render_transport_security_text",
]

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "key",
        "access_token",
        "token",
        "secret",
        "password",
        "sig",
        "x-goog-signature",
    }
)
_SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "cookie",
        "set-cookie",
        "x-amz-security-token",
    }
)
_STACK_TRACE_RE = re.compile(
    r"(?:Traceback \(most recent call last\):|NullPointerException|"
    r"panic:\s*runtime error|sqlalchemy\.exc\.|psycopg2\.errors\.|"
    r"\bat\s+[a-zA-Z0-9_]+\.[a-zA-Z0-9_.]+\(|File \"/[^\"]+\", line \d+)"
)


@dataclass(frozen=True)
class TransportSecurityIssue:
    """Single HTTP transport or credential exposure finding."""

    turn_index: int
    rule_id: str
    severity: str
    url: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "url": self.url,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TransportSecurityReport:
    """Aggregated HTTP/TLS, credential hygiene, and stack-trace leak audit report."""

    interactions_checked: int
    cleartext_calls: int
    leaked_credentials: int
    stack_trace_leaks: int
    issues: list[TransportSecurityIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize transport security report to a JSON-compatible dict."""
        return {
            "interactions_checked": self.interactions_checked,
            "cleartext_calls": self.cleartext_calls,
            "leaked_credentials": self.leaked_credentials,
            "stack_trace_leaks": self.stack_trace_leaks,
            "issues": [issue.to_dict() for issue in self.issues],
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
        raise TapeNotFoundError(f"Transport audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _is_redacted_value(raw: str) -> bool:
    cleaned = raw.strip()
    if not cleaned:
        return True
    upper = cleaned.upper()
    if upper in {"[REDACTED]", "<REDACTED>", "REDACTED", "***"}:
        return True
    return "REDACTED" in upper or "***" in cleaned


def _response_text_for_trace_scan(
    inter_resp_body: Any, stream_chunks: tuple[str, ...] | None
) -> str:
    if isinstance(inter_resp_body, str):
        return inter_resp_body
    if isinstance(inter_resp_body, (dict, list)):
        return json.dumps(inter_resp_body, ensure_ascii=False)
    if stream_chunks is not None:
        return "\n".join(stream_chunks)
    return ""


def audit_transport_security(
    cassette: Cassette | Path | str,
    *,
    allow_localhost_http: bool = True,
    allowed_http_hosts: Sequence[str] = (),
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> TransportSecurityReport:
    """Audit HTTP interactions for cleartext URLs, credential leaks, and stack traces."""
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    allowed_http_set = {h.strip().lower() for h in allowed_http_hosts if h.strip()}
    issues: list[TransportSecurityIssue] = []
    cleartext_calls = 0
    leaked_credentials = 0
    stack_trace_leaks = 0
    turn_idx = 0

    for item in cassettes:
        for inter in item.interactions:
            url = inter.request.url
            parsed = urlsplit(url)
            scheme = (parsed.scheme or "").lower()
            host = (parsed.hostname or "").lower()

            # TRP001: unencrypted http:// transport
            if scheme == "http":
                host_ok = (host in _LOOPBACK_HOSTS and allow_localhost_http) or (
                    host in allowed_http_set
                )
                if not host_ok:
                    cleartext_calls += 1
                    issues.append(
                        TransportSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="TRP001",
                            severity="error",
                            url=url,
                            detail=f"Cleartext http:// endpoint {url!r} violates TLS transport.",
                        )
                    )

            # TRP002: URL embedded credentials or sensitive query params
            if parsed.username or parsed.password:
                user_ok = not parsed.username or _is_redacted_value(parsed.username)
                pass_ok = not parsed.password or _is_redacted_value(parsed.password)
                if not (user_ok and pass_ok):
                    leaked_credentials += 1
                    issues.append(
                        TransportSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="TRP002",
                            severity="error",
                            url=url,
                            detail="Unredacted username/password embedded in request URL.",
                        )
                    )

            for qk, qv in parse_qsl(parsed.query, keep_blank_values=False):
                if qk.lower() in _SENSITIVE_QUERY_KEYS and not _is_redacted_value(qv):
                    leaked_credentials += 1
                    issues.append(
                        TransportSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="TRP002",
                            severity="error",
                            url=url,
                            detail=f"Unredacted sensitive query parameter {qk!r} in URL.",
                        )
                    )

            # TRP003: Unredacted sensitive headers in request or response
            for side, hdrs in (
                ("request", inter.request.headers),
                ("response", inter.response.headers),
            ):
                for hk, hv in hdrs.items():
                    if hk.lower() in _SENSITIVE_HEADERS and not _is_redacted_value(str(hv)):
                        leaked_credentials += 1
                        issues.append(
                            TransportSecurityIssue(
                                turn_index=turn_idx,
                                rule_id="TRP003",
                                severity="error",
                                url=url,
                                detail=f"Unredacted sensitive {side} header {hk!r}.",
                            )
                        )

            # TRP004: Internal server stack-trace leaks on >=500 or error responses
            resp_text = _response_text_for_trace_scan(
                inter.response.body, inter.response.stream_chunks
            )
            if resp_text and (
                inter.response.status_code >= 500
                or (inter.response.status_code >= 400 and '"error"' in resp_text)
            ):
                match = _STACK_TRACE_RE.search(resp_text)
                if match is not None:
                    stack_trace_leaks += 1
                    issues.append(
                        TransportSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="TRP004",
                            severity="error",
                            url=url,
                            detail=(
                                f"HTTP {inter.response.status_code} response leaks internal "
                                f"stack trace marker ({match.group(0)[:40]!r})."
                            ),
                        )
                    )

            turn_idx += 1

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return TransportSecurityReport(
        interactions_checked=turn_idx,
        cleartext_calls=cleartext_calls,
        leaked_credentials=leaked_credentials,
        stack_trace_leaks=stack_trace_leaks,
        issues=issues,
        passed=passed,
    )


def render_transport_security_text(report: TransportSecurityReport) -> str:
    """Format TransportSecurityReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"HTTP Transport & Credential Security Audit: {status}",
        f"  Interactions Checked : {report.interactions_checked}",
        f"  Cleartext HTTP Calls : {report.cleartext_calls}",
        f"  Leaked Credentials   : {report.leaked_credentials}",
        f"  Stack Trace Leaks    : {report.stack_trace_leaks}",
    ]
    for issue in report.issues:
        lines.append(f"  - [{issue.rule_id}] turn {issue.turn_index}: {issue.detail}")
    return "\n".join(lines)


def render_transport_security_markdown(report: TransportSecurityReport) -> str:
    """Format TransportSecurityReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## HTTP Transport & Credential Security Audit: `{status}`",
        "",
        f"- **Interactions Checked**: {report.interactions_checked}",
        f"- **Cleartext Calls**: {report.cleartext_calls}",
        f"- **Leaked Credentials**: {report.leaked_credentials}",
        f"- **Stack Trace Leaks**: {report.stack_trace_leaks}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Severity | Detail |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_transport_audit_cli(
    target: Path,
    *,
    allow_localhost_http: bool = True,
    allowed_http_hosts: Sequence[str] = (),
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute HTTP/TLS transport & credential hygiene audit via CLI."""
    report = audit_transport_security(
        target,
        allow_localhost_http=allow_localhost_http,
        allowed_http_hosts=allowed_http_hosts,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_transport_security_markdown(report)
    else:
        rendered = render_transport_security_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

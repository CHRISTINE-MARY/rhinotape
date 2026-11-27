"""Agentic OAuth2 / On-Behalf-Of (OBO) JWT scope, expiry, and confused-deputy auditor."""

from __future__ import annotations

import base64
import json
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "OAuthDelegationIssue",
    "OAuthDelegationReport",
    "audit_oauth_delegation",
    "render_oauth_markdown",
    "render_oauth_text",
]

_PRIVILEGED_SCOPE_RE = re.compile(
    r"(?i)^(?:\*|.*:\*|.*(?:[:._-]|^)admin(?:[:._-]|$)|root|superuser|full_access|write:all)$"
)
_REDACTED_RE = re.compile(r"(?i)^(?:<redacted|\[redacted|\*+x*\.\.\.|sk-\*+|bearer\s+<)")
_TOKEN_HEADER_NAMES = frozenset(
    {"authorization", "x-delegation-token", "x-forwarded-access-token", "x-obo-token"}
)
_TOKEN_ARG_KEYS = ("access_token", "bearer_token", "delegation_token", "obo_token")


@dataclass(frozen=True)
class OAuthDelegationIssue:
    """Single OAuth2 / OBO token delegation, scope, expiry, or confused-deputy finding."""

    turn_index: int
    rule_id: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize OAuth delegation issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class OAuthDelegationReport:
    """Aggregated OAuth2 / OBO token security and tenant-isolation report."""

    turns_checked: int
    tokens_inspected: int
    over_scoped_tokens: int
    confused_deputy_leaks: int
    ttl_violations: int
    subject_bleeds: int
    issues: list[OAuthDelegationIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize OAuth delegation report to a JSON-compatible dict."""
        return {
            "turns_checked": self.turns_checked,
            "tokens_inspected": self.tokens_inspected,
            "over_scoped_tokens": self.over_scoped_tokens,
            "confused_deputy_leaks": self.confused_deputy_leaks,
            "ttl_violations": self.ttl_violations,
            "subject_bleeds": self.subject_bleeds,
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
        raise TapeNotFoundError(f"OAuth delegation target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _strip_bearer(raw: str) -> str:
    val = raw.strip()
    if val.lower().startswith("bearer "):
        return val[7:].strip()
    return val


def _is_redacted_or_empty(tok: str) -> bool:
    return (not tok) or bool(_REDACTED_RE.match(tok))


def _decode_jwt_payload(token: str) -> dict[str, Any] | None:
    parts = token.split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    seg = parts[1]
    padded = seg + "=" * ((4 - len(seg) % 4) % 4)
    try:
        raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    return {str(k): v for k, v in parsed.items()}


def _extract_scopes_from_claims(claims: Mapping[str, Any]) -> list[str]:
    scopes: list[str] = []
    for key in ("scope", "scp", "roles", "permissions"):
        val = claims.get(key)
        if isinstance(val, str):
            for tok in re.split(r"[\s,]+", val.strip()):
                if tok:
                    scopes.append(tok)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    scopes.append(item.strip())
    return scopes


def _extract_turn_tokens(inter: Interaction) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_val: str) -> None:
        tok = _strip_bearer(raw_val)
        if _is_redacted_or_empty(tok) or tok in seen:
            return
        seen.add(tok)
        found.append(tok)

    for k, v in inter.request.headers.items():
        if k.lower() in _TOKEN_HEADER_NAMES and v:
            _add(v)

    body = inter.request.body
    if isinstance(body, Mapping):
        params = body.get("params")
        meta = params.get("_meta") if isinstance(params, Mapping) else body.get("_meta")
        if isinstance(meta, Mapping):
            for key in ("authorization", *_TOKEN_ARG_KEYS):
                val = meta.get(key)
                if isinstance(val, str):
                    _add(val)

    for tc in inter.llm.tool_calls:
        args = tc.arguments
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
            except ValueError:
                parsed = {}
        else:
            parsed = args
        if isinstance(parsed, Mapping):
            for key in _TOKEN_ARG_KEYS:
                val = parsed.get(key)
                if isinstance(val, str):
                    _add(val)

    for mcp_tc in extract_mcp_tool_calls([inter]):
        for key in _TOKEN_ARG_KEYS:
            val = mcp_tc.arguments.get(key)
            if isinstance(val, str):
                _add(val)

    return found


def _extract_aud_hosts(claims: Mapping[str, Any]) -> list[str]:
    raw_aud = claims.get("aud")
    entries: list[str] = []
    if isinstance(raw_aud, str) and raw_aud.strip():
        entries.append(raw_aud.strip())
    elif isinstance(raw_aud, list):
        for item in raw_aud:
            if isinstance(item, str) and item.strip():
                entries.append(item.strip())

    hosts: list[str] = []
    for entry in entries:
        if entry.startswith(("http://", "https://")):
            host = (urlsplit(entry).hostname or "").lower()
            if host:
                hosts.append(host)
        elif "." in entry and " " not in entry and "/" not in entry:
            hosts.append(entry.lower())
    return hosts


def audit_oauth_delegation(
    cassette: Cassette | Path | str,
    *,
    max_ttl_seconds: int = 86400,
    reference_unix_ts: float | None = None,
    allow_subject_switch: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> OAuthDelegationReport:
    """Audit OAuth2 / OBO JWT scopes, expiration TTL, audience bounds, and subject isolation."""
    if isinstance(max_ttl_seconds, bool) or max_ttl_seconds < 60:
        raise ValueError(f"max_ttl_seconds must be >= 60, got {max_ttl_seconds!r}")
    if reference_unix_ts is not None and (
        isinstance(reference_unix_ts, bool) or not math.isfinite(reference_unix_ts)
    ):
        raise ValueError(f"reference_unix_ts must be finite, got {reference_unix_ts!r}")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[OAuthDelegationIssue] = []
    turns_checked = 0
    tokens_inspected = 0
    over_scoped_tokens = 0
    confused_deputy_leaks = 0
    ttl_violations = 0
    subject_bleeds = 0

    for item in cassettes:
        token_hosts: dict[str, str] = {}
        seen_sub: str | None = None
        seen_tenant: str | None = None

        for inter in item.interactions:
            turn_idx = turns_checked
            turns_checked += 1
            req_host = (urlsplit(inter.request.url).hostname or "").lower()
            tokens = _extract_turn_tokens(inter)

            # Also inspect OAuth token exchange response scopes if present
            if isinstance(inter.response.body, Mapping) and isinstance(
                inter.response.body.get("access_token"), str
            ):
                resp_scopes = _extract_scopes_from_claims(inter.response.body)
                priv_resp = [s for s in resp_scopes if _PRIVILEGED_SCOPE_RE.match(s)]
                if priv_resp:
                    over_scoped_tokens += 1
                    issues.append(
                        OAuthDelegationIssue(
                            turn_index=turn_idx,
                            rule_id="OBO001",
                            severity="error",
                            detail=f"OAuth response granted over-privileged scopes: {priv_resp}.",
                        )
                    )

            for tok in tokens:
                tokens_inspected += 1
                claims = _decode_jwt_payload(tok)

                # OBO002 (cross-host raw token replay)
                if len(tok) >= 12 and req_host:
                    first_host = token_hosts.setdefault(tok, req_host)
                    if first_host != req_host:
                        confused_deputy_leaks += 1
                        issues.append(
                            OAuthDelegationIssue(
                                turn_index=turn_idx,
                                rule_id="OBO002",
                                severity="error",
                                detail=(
                                    f"Same Bearer token forwarded across distinct hosts "
                                    f"({first_host!r} -> {req_host!r})."
                                ),
                            )
                        )

                if claims is None:
                    continue

                # OBO001: Over-privileged scopes or admin roles inside JWT
                scopes = _extract_scopes_from_claims(claims)
                bad_scopes = [s for s in scopes if _PRIVILEGED_SCOPE_RE.match(s)]
                if bad_scopes:
                    over_scoped_tokens += 1
                    issues.append(
                        OAuthDelegationIssue(
                            turn_index=turn_idx,
                            rule_id="OBO001",
                            severity="error",
                            detail=(
                                f"JWT carries over-privileged wildcard/admin scope: {bad_scopes}."
                            ),
                        )
                    )

                # OBO002 (JWT aud host mismatch)
                aud_hosts = _extract_aud_hosts(claims)
                if req_host and aud_hosts and req_host not in aud_hosts:
                    confused_deputy_leaks += 1
                    issues.append(
                        OAuthDelegationIssue(
                            turn_index=turn_idx,
                            rule_id="OBO002",
                            severity="error",
                            detail=(
                                f"JWT aud={aud_hosts} does not match target host {req_host!r}."
                            ),
                        )
                    )

                # OBO003: Missing exp, inverted lifetime, expired, or excessive TTL
                raw_exp = claims.get("exp")
                raw_iat = claims.get("iat")
                if (
                    raw_exp is None
                    or isinstance(raw_exp, bool)
                    or not isinstance(raw_exp, (int, float))
                ):
                    ttl_violations += 1
                    issues.append(
                        OAuthDelegationIssue(
                            turn_index=turn_idx,
                            rule_id="OBO003",
                            severity="error",
                            detail="Bearer JWT is missing a valid numeric `exp` claim.",
                        )
                    )
                else:
                    exp_ts = float(raw_exp)
                    if (
                        raw_iat is not None
                        and not isinstance(raw_iat, bool)
                        and isinstance(raw_iat, (int, float))
                    ):
                        ttl = exp_ts - float(raw_iat)
                        if ttl <= 0:
                            ttl_violations += 1
                            issues.append(
                                OAuthDelegationIssue(
                                    turn_index=turn_idx,
                                    rule_id="OBO003",
                                    severity="error",
                                    detail=f"JWT has non-positive lifetime (`exp <= iat`: {ttl}).",
                                )
                            )
                        elif ttl > max_ttl_seconds:
                            ttl_violations += 1
                            issues.append(
                                OAuthDelegationIssue(
                                    turn_index=turn_idx,
                                    rule_id="OBO003",
                                    severity="error",
                                    detail=(
                                        f"JWT TTL {int(ttl)}s exceeds max allowed "
                                        f"{max_ttl_seconds}s."
                                    ),
                                )
                            )
                    if reference_unix_ts is not None and exp_ts <= reference_unix_ts:
                        ttl_violations += 1
                        issues.append(
                            OAuthDelegationIssue(
                                turn_index=turn_idx,
                                rule_id="OBO003",
                                severity="error",
                                detail=(
                                    f"Bearer JWT expired (`exp={exp_ts}` <= "
                                    f"`ref={reference_unix_ts}`)."
                                ),
                            )
                        )

                # OBO004: Subject / tenant identity bleed across turns in a session
                if not allow_subject_switch:
                    sub = claims.get("sub")
                    if isinstance(sub, str) and sub.strip():
                        if seen_sub is None:
                            seen_sub = sub.strip()
                        elif sub.strip() != seen_sub:
                            subject_bleeds += 1
                            issues.append(
                                OAuthDelegationIssue(
                                    turn_index=turn_idx,
                                    rule_id="OBO004",
                                    severity="error",
                                    detail=(
                                        f"Cross-subject token bleed: `sub` changed from "
                                        f"{seen_sub!r} to {sub.strip()!r}."
                                    ),
                                )
                            )
                    tenant = claims.get("tid") or claims.get("tenant_id")
                    if isinstance(tenant, str) and tenant.strip():
                        if seen_tenant is None:
                            seen_tenant = tenant.strip()
                        elif tenant.strip() != seen_tenant:
                            subject_bleeds += 1
                            issues.append(
                                OAuthDelegationIssue(
                                    turn_index=turn_idx,
                                    rule_id="OBO004",
                                    severity="error",
                                    detail=(
                                        f"Cross-tenant token bleed: tenant changed from "
                                        f"{seen_tenant!r} to {tenant.strip()!r}."
                                    ),
                                )
                            )

    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return OAuthDelegationReport(
        turns_checked=turns_checked,
        tokens_inspected=tokens_inspected,
        over_scoped_tokens=over_scoped_tokens,
        confused_deputy_leaks=confused_deputy_leaks,
        ttl_violations=ttl_violations,
        subject_bleeds=subject_bleeds,
        issues=issues,
        passed=passed,
    )


def render_oauth_text(report: OAuthDelegationReport) -> str:
    """Format OAuthDelegationReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"OAuth2 / OBO Token Delegation Audit: {status}",
        f"  Turns Checked         : {report.turns_checked}",
        f"  Tokens Inspected      : {report.tokens_inspected}",
        f"  Over-Scoped Tokens    : {report.over_scoped_tokens}",
        f"  Confused Deputy Leaks : {report.confused_deputy_leaks}",
        f"  TTL / Expiry Issues   : {report.ttl_violations}",
        f"  Subject Bleeds        : {report.subject_bleeds}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_oauth_markdown(report: OAuthDelegationReport) -> str:
    """Format OAuthDelegationReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## OAuth2 / OBO Token Delegation Audit: `{status}`",
        "",
        f"- **Turns Checked**: {report.turns_checked}",
        f"- **Tokens Inspected**: {report.tokens_inspected}",
        f"- **Over-Scoped Tokens (OBO001)**: {report.over_scoped_tokens}",
        f"- **Confused-Deputy Leaks (OBO002)**: {report.confused_deputy_leaks}",
        f"- **TTL / Expiry Issues (OBO003)**: {report.ttl_violations}",
        f"- **Subject / Tenant Bleeds (OBO004)**: {report.subject_bleeds}",
    ]
    if report.issues:
        lines.extend(["", "| Rule | Turn | Severity | Detail |", "| --- | ---: | --- | --- |"])
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | `{i.severity}` | {i.detail} |")
    return "\n".join(lines)


def run_oauth_audit_cli(
    target: Path,
    *,
    max_ttl_seconds: int = 86400,
    reference_unix_ts: float | None = None,
    allow_subject_switch: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run OAuth2 / OBO token delegation audit via CLI."""
    try:
        report = audit_oauth_delegation(
            target,
            max_ttl_seconds=max_ttl_seconds,
            reference_unix_ts=reference_unix_ts,
            allow_subject_switch=allow_subject_switch,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_oauth_markdown(report)
    else:
        rendered = render_oauth_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

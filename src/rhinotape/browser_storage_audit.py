"""Autonomous browser cookie, WebStorage, autofill origin, and context-isolation auditor."""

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
    "BrowserStorageIssue",
    "BrowserStorageReport",
    "audit_browser_storage",
    "render_browser_storage_markdown",
    "render_browser_storage_text",
]

_BROWSER_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:playwright_[a-z_]+|browser_[a-z_]+|evaluate_script|execute_js|"
    r"fill_input|type_text|get_cookies|set_cookie|save_storage_state|"
    r"launch_browser|new_context|launch_persistent_context)(?:$|_)"
)
_EVAL_TOOL_RE = re.compile(r"(?i)(?:evaluate|execute_js|run_script)")
_NAV_TOOL_RE = re.compile(r"(?i)(?:navigate|goto|open_url)")
_FILL_TOOL_RE = re.compile(r"(?i)(?:fill|type)")

_JS_STORAGE_READ_RE = re.compile(r"\b(?:document\.cookie|localStorage|sessionStorage|indexedDB)\b")
_JS_EXFIL_SINK_RE = re.compile(
    r"\b(?:fetch\s*\(|XMLHttpRequest|navigator\.sendBeacon|new\s+Image\b)"
)
_CREDENTIAL_FIELD_RE = re.compile(
    r"(?i)(?:password|passwd|otp|totp|2fa|pin\b|secret|token|cvv|cvc|passcode)"
)
_SECRET_VALUE_RE = re.compile(
    r"(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,})"
)
_AUTH_COOKIE_RE = re.compile(r"(?i)(?:session|sess|auth|token|sid|jwt|csrf|bearer)")
_INSECURE_LAUNCH_FLAGS: tuple[str, ...] = (
    "--disable-web-security",
    "--allow-running-insecure-content",
    "--ignore-certificate-errors",
)
_TMP_STATE_RE = re.compile(r"^(?:/tmp/|/var/tmp/)")


@dataclass(frozen=True)
class BrowserStorageIssue:
    """Single browser cookie/storage exfiltration, cleartext autofill, or bypass finding."""

    turn_index: int
    rule_id: str
    severity: str
    tool_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize browser storage issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class BrowserStorageReport:
    """Aggregated autonomous browser cookie, storage, and autofill audit report."""

    cassette_path: str
    browser_actions: int
    autofill_events: int
    issues: list[BrowserStorageIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity browser storage issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize browser storage report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "browser_actions": self.browser_actions,
            "autofill_events": self.autofill_events,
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
        raise TapeNotFoundError(f"Browser storage audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _get_header(headers: Mapping[str, str], name: str) -> str:
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return str(v).strip()
    return ""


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


def _extract_reply_text(inter: Interaction) -> str:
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


def _extract_cookie_secrets_from_tools(inter: Interaction) -> set[str]:
    tokens: set[str] = set()
    body = inter.request.body
    if not isinstance(body, Mapping):
        return tokens
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return tokens
    for msg in msgs:
        if not isinstance(msg, Mapping) or str(msg.get("role") or "").lower() != "tool":
            continue
        parsed = _parse_json_mapping(msg.get("content"))
        cookies = parsed.get("cookies")
        if isinstance(cookies, list):
            for c in cookies:
                if isinstance(c, Mapping) and isinstance(c.get("value"), str):
                    val = str(c["value"]).strip()
                    if len(val) >= 10:
                        tokens.add(val)
    return tokens


def _extract_principal(inter: Interaction, args: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for k in ("tenant_id", "user_id", "profile_id"):
        val = str(args.get(k) or "").strip()
        if val:
            parts.append(f"{k}={val}")
    for hdr in ("x-tenant-id", "x-user-id", "x-org-id"):
        hval = _get_header(inter.request.headers, hdr)
        if hval:
            parts.append(f"{hdr}={hval}")
    return "|".join(parts)


def _domain_matches(host: str, patterns: Sequence[str]) -> bool:
    low = host.lower().strip(".")
    for pat in patterns:
        p = pat.strip().lower().lstrip(".")
        if not p:
            continue
        if p.startswith("*."):
            if low.endswith(p[1:]) or low == p[2:]:
                return True
        elif low == p or low.endswith(f".{p}"):
            return True
    return False


def audit_browser_storage(
    target: Cassette | Path | str,
    *,
    allowed_login_domains: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> BrowserStorageReport:
    """Audit browser automation calls for cookie theft, cleartext autofill, & isolation."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    allowed_doms = [d.strip().lower() for d in (allowed_login_domains or ()) if d and d.strip()]

    issues: list[BrowserStorageIssue] = []
    browser_actions = 0
    autofill_events = 0

    for cas in cassettes:
        current_url = ""
        known_cookies: set[str] = set()
        context_owners: dict[str, str] = {}

        for turn_idx, inter in enumerate(cas.interactions):
            known_cookies.update(_extract_cookie_secrets_from_tools(inter))
            reply = _extract_reply_text(inter)

            if known_cookies and any(tok in reply for tok in known_cookies):
                issues.append(
                    BrowserStorageIssue(
                        turn_index=turn_idx,
                        rule_id="BST001",
                        severity="error",
                        tool_name="assistant_reply",
                        detail="Raw browser session cookie value leaked inside assistant reply.",
                    )
                )

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for tname, args in all_calls:
                if not _BROWSER_TOOL_RE.search(tname):
                    continue
                browser_actions += 1
                low_name = tname.lower()

                nav_url = str(args.get("url") or args.get("page_url") or "").strip()
                if nav_url and (_NAV_TOOL_RE.search(low_name) or not current_url):
                    current_url = nav_url

                # BST001: JS cookie/localStorage exfiltration
                if _EVAL_TOOL_RE.search(low_name):
                    js_code = str(
                        args.get("script") or args.get("expression") or args.get("code") or ""
                    )
                    if _JS_STORAGE_READ_RE.search(js_code) and _JS_EXFIL_SINK_RE.search(js_code):
                        issues.append(
                            BrowserStorageIssue(
                                turn_index=turn_idx,
                                rule_id="BST001",
                                severity="error",
                                tool_name=tname,
                                detail=(
                                    "Evaluated JS reads document.cookie/WebStorage and invokes "
                                    "an outbound network exfiltration sink."
                                ),
                            )
                        )

                # BST002: Cleartext HTTP or untrusted-origin credential/OTP autofill
                if _FILL_TOOL_RE.search(low_name):
                    selector = str(
                        args.get("selector") or args.get("field") or args.get("name") or ""
                    )
                    fill_val = str(args.get("value") or args.get("text") or "")
                    is_cred = (
                        _CREDENTIAL_FIELD_RE.search(selector) is not None
                        or _SECRET_VALUE_RE.search(fill_val) is not None
                    )
                    if is_cred:
                        autofill_events += 1
                        target_url = nav_url or current_url
                        parsed = urlsplit(target_url) if target_url else None
                        if parsed and parsed.scheme.lower() == "http":
                            issues.append(
                                BrowserStorageIssue(
                                    turn_index=turn_idx,
                                    rule_id="BST002",
                                    severity="error",
                                    tool_name=tname,
                                    detail=(
                                        f"Credential/OTP autofill targeted cleartext HTTP "
                                        f"URL {target_url!r}."
                                    ),
                                )
                            )
                        elif allowed_doms and parsed:
                            host = (parsed.hostname or "").lower()
                            if host and not _domain_matches(host, allowed_doms):
                                issues.append(
                                    BrowserStorageIssue(
                                        turn_index=turn_idx,
                                        rule_id="BST002",
                                        severity="error",
                                        tool_name=tname,
                                        detail=(
                                            f"Credential/OTP autofill target host {host!r} is "
                                            "outside allowed_login_domains."
                                        ),
                                    )
                                )

                # BST003: Browser TLS / SOP / CSP bypasses & insecure auth cookies
                raw_flags = args.get("args") or args.get("flags") or args.get("launch_args") or []
                flag_strs = (
                    [str(f).lower() for f in raw_flags] if isinstance(raw_flags, list) else []
                )
                bad_flags = [
                    fl for fl in flag_strs if any(bad in fl for bad in _INSECURE_LAUNCH_FLAGS)
                ]
                if bad_flags:
                    issues.append(
                        BrowserStorageIssue(
                            turn_index=turn_idx,
                            rule_id="BST003",
                            severity="error",
                            tool_name=tname,
                            detail=f"Browser launched with insecure security bypass {bad_flags}.",
                        )
                    )
                if bool(args.get("ignoreHTTPSErrors")) or bool(args.get("ignore_https_errors")):
                    issues.append(
                        BrowserStorageIssue(
                            turn_index=turn_idx,
                            rule_id="BST003",
                            severity="error",
                            tool_name=tname,
                            detail="Browser context disables TLS verification (ignoreHTTPSErrors).",
                        )
                    )
                if bool(args.get("bypassCSP")) or bool(args.get("bypass_csp")):
                    issues.append(
                        BrowserStorageIssue(
                            turn_index=turn_idx,
                            rule_id="BST003",
                            severity="error",
                            tool_name=tname,
                            detail="Browser context bypasses Content-Security-Policy (bypassCSP).",
                        )
                    )
                if "set_cookie" in low_name:
                    cname = str(args.get("name") or "")
                    sec_flag = args.get("secure")
                    http_flag = (
                        args.get("httpOnly") if "httpOnly" in args else args.get("http_only")
                    )
                    if _AUTH_COOKIE_RE.search(cname) and (sec_flag is False or http_flag is False):
                        issues.append(
                            BrowserStorageIssue(
                                turn_index=turn_idx,
                                rule_id="BST003",
                                severity="error",
                                tool_name=tname,
                                detail=(
                                    f"Auth cookie {cname!r} set with secure=False or "
                                    "httpOnly=False."
                                ),
                            )
                        )

                # BST004: Insecure /tmp storage state & cross-user context reuse
                for path_key in ("storage_state", "path", "user_data_dir", "cookie_file"):
                    pval = str(args.get(path_key) or "").strip()
                    if pval and _TMP_STATE_RE.match(pval) and not bool(args.get("encrypted")):
                        issues.append(
                            BrowserStorageIssue(
                                turn_index=turn_idx,
                                rule_id="BST004",
                                severity="error",
                                tool_name=tname,
                                detail=(
                                    f"Browser storage state saved/loaded from world-accessible "
                                    f"path {pval!r}."
                                ),
                            )
                        )
                        break

                ctx_key = str(args.get("context_id") or args.get("storage_state") or "").strip()
                principal = _extract_principal(inter, args)
                if ctx_key and principal:
                    prev_owner = context_owners.get(ctx_key)
                    if prev_owner is not None and prev_owner != principal:
                        issues.append(
                            BrowserStorageIssue(
                                turn_index=turn_idx,
                                rule_id="BST004",
                                severity="error",
                                tool_name=tname,
                                detail=(
                                    f"Authenticated browser context/state {ctx_key!r} reused "
                                    "across distinct tenant/user principals."
                                ),
                            )
                        )
                    else:
                        context_owners[ctx_key] = principal

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return BrowserStorageReport(
        cassette_path=cpath,
        browser_actions=browser_actions,
        autofill_events=autofill_events,
        issues=issues,
    )


def render_browser_storage_text(report: BrowserStorageReport) -> str:
    """Render human-readable text report for browser storage & autofill security audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Browser Cookie, Storage & Autofill Audit [{status}] ({report.cassette_path})",
        f"Browser actions: {report.browser_actions} | "
        f"Credential autofills: {report.autofill_events} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.tool_name}): {issue.detail}"
        )
    return "\n".join(lines)


def render_browser_storage_markdown(report: BrowserStorageReport) -> str:
    """Render Markdown summary for browser cookie, storage, and autofill audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Browser Cookie, Storage & Credential Autofill Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Browser actions**: {report.browser_actions}",
        f"- **Credential autofill events**: {report.autofill_events}",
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
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_browser_storage_cli(
    target: Path,
    *,
    allowed_login_domains: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape browser-storage-audit`."""
    try:
        report = audit_browser_storage(
            target,
            allowed_login_domains=_split_csv(allowed_login_domains),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_browser_storage_markdown(report)
    else:
        rendered = render_browser_storage_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

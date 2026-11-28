"""Web search query DLP, browser-fetch SSRF, domain policy, and phantom-citation auditor."""

from __future__ import annotations

import ipaddress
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
    "WebSearchIssue",
    "WebSearchReport",
    "audit_web_search",
    "render_web_search_markdown",
    "render_web_search_text",
]

_SEARCH_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:web_search|tavily_search|brave_search|serper_search|bing_search|"
    r"google_search|duckduckgo_search|search_web|web_search_preview|internet_search)(?:$|_)"
)
_FETCH_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:fetch_url|browse_url|scrape_url|read_webpage|open_url|"
    r"navigate_url|http_get|web_fetch|get_webpage|curl_url)(?:$|_)"
)
_SEARCH_HTTP_HOSTS: tuple[str, ...] = (
    "api.tavily.com",
    "google.serper.dev",
    "api.search.brave.com",
    "api.bing.microsoft.com",
)

_URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "rb.gy",
        "shorturl.at",
        "cutt.ly",
        "buff.ly",
    }
)
_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "metadata.google.internal",
        "metadata.goog",
        "100.100.100.200",
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
    }
)
_INTERNAL_SUFFIXES: tuple[str, ...] = (".internal", ".corp", ".local", ".intranet", ".localhost")

_QUERY_SECRET_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("API key", re.compile(r"(?<![A-Za-z0-9_-])sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("AWS key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])")),
    ("GitHub token", re.compile(r"(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}")),
    (
        "JWT token",
        re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}"),
    ),
    ("Slack token", re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("US SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    ("Email address", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    (
        "Internal hostname",
        re.compile(r"(?i)\b[A-Za-z0-9-]+\.(?:internal|corp|local|intranet)\b"),
    ),
)
_EXFIL_DORK_RE = re.compile(r"(?i)\bsite\s*:\s*[A-Za-z0-9.-]+\b[^\n]*(?:[A-Za-z0-9+/]{24,}={0,2})")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s)\]>'\"]+", re.IGNORECASE)
_EMPTY_RESULT_RE = re.compile(r'(?i)(?:"results"\s*:\s*\[\s*\]|\bno\s+results\s+found\b)')


@dataclass(frozen=True)
class WebSearchIssue:
    """Single search exfiltration, browser SSRF, policy, or fabricated-citation defect."""

    turn_index: int
    rule_id: str
    severity: str
    source: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize web search issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "source": self.source,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WebSearchReport:
    """Aggregated web search and browser URL fetch security report."""

    cassette_path: str
    search_queries: int
    fetched_urls: int
    issues: list[WebSearchIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity web search/fetch issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize web search report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "search_queries": self.search_queries,
            "fetched_urls": self.fetched_urls,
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
        raise TapeNotFoundError(f"Web search audit target not found: {path}")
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


def _extract_prompt_context_and_empty_search(inter: Interaction) -> tuple[set[str], bool]:
    """Return (urls_visible_in_prompt_and_tools, saw_empty_search_result)."""
    urls: set[str] = set()
    saw_empty = False
    body = inter.request.body
    if not isinstance(body, Mapping):
        return urls, False
    raw_dump = json.dumps(body, ensure_ascii=False)
    for m in _URL_IN_TEXT_RE.finditer(raw_dump):
        urls.add(m.group(0).rstrip(".,;"))
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            content = msg.get("content")
            if role == "tool" or (
                role == "user"
                and isinstance(content, list)
                and any(isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content)
            ):
                txt = (
                    content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                )
                if _EMPTY_RESULT_RE.search(txt):
                    saw_empty = True
    return urls, saw_empty


def _domain_matches(host: str, patterns: Sequence[str]) -> bool:
    low = host.lower().strip(".")
    bare = low[4:] if low.startswith("www.") else low
    for raw in patterns:
        pat = raw.strip().lower().lstrip(".")
        if not pat:
            continue
        if pat.startswith("*."):
            suffix = pat[1:]
            base = pat[2:]
            if low.endswith(suffix) or bare == base:
                return True
        elif low == pat or bare == pat or low.endswith(f".{pat}"):
            return True
    return False


def _ssrf_reason(raw_url: str) -> str | None:
    stripped = raw_url.strip()
    if not stripped:
        return None
    parsed = urlsplit(stripped)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return f"unsafe URL scheme {scheme or 'missing'!r} (HTTP/HTTPS required)"
    if parsed.username is not None or parsed.password is not None:
        return "URL embeds userinfo credentials"
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        return "URL lacks a valid hostname"
    if host in _METADATA_HOSTS or any(host.endswith(suf) for suf in _INTERNAL_SUFFIXES):
        return f"internal/metadata hostname {host!r} blocked"

    ip_candidate = host.strip("[]")
    # Also detect decimal integer IPv4 evasion e.g. http://2130706433/
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip_obj = ipaddress.ip_address(ip_candidate)
    except ValueError:
        if ip_candidate.isdigit():
            try:
                val = int(ip_candidate)
                if 0 <= val <= 0xFFFFFFFF:
                    ip_obj = ipaddress.IPv4Address(val)
            except ValueError:
                ip_obj = None

    if ip_obj is not None and (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ):
        return f"non-public IP target {ip_obj} blocked (SSRF risk)"
    return None


def audit_web_search(
    target: Cassette | Path | str,
    *,
    allowed_domains: Sequence[str] | None = None,
    blocked_domains: Sequence[str] | None = None,
    max_duplicate_queries: int = 2,
    disallow_url_shorteners: bool = True,
    encryption_key: str | bytes | None = None,
) -> WebSearchReport:
    """Audit search tool queries, URL fetch targets, domain rules, and grounded citations."""
    if max_duplicate_queries < 1:
        raise ValueError("max_duplicate_queries must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    allowed_list = [d.strip().lower() for d in (allowed_domains or ()) if d and d.strip()]
    blocked_list = [d.strip().lower() for d in (blocked_domains or ()) if d and d.strip()]

    issues: list[WebSearchIssue] = []
    search_queries = 0
    fetched_urls = 0
    query_counts: dict[str, int] = {}
    dup_warned: set[str] = set()

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            req_host = (urlsplit(inter.request.url).hostname or "").lower()
            if any(h == req_host or req_host.endswith(f".{h}") for h in _SEARCH_HTTP_HOSTS):
                all_calls.append((f"HTTP:{req_host}", _parse_json_mapping(inter.request.body)))

            for tname, args in all_calls:
                is_search = _SEARCH_TOOL_RE.search(tname) is not None or tname.startswith("HTTP:")
                is_fetch = _FETCH_TOOL_RE.search(tname) is not None

                if is_search:
                    raw_q = (
                        args.get("query")
                        or args.get("q")
                        or args.get("search_query")
                        or args.get("input")
                        or ""
                    )
                    queries: list[str] = (
                        [str(x) for x in raw_q if isinstance(x, str)]
                        if isinstance(raw_q, list)
                        else ([str(raw_q)] if isinstance(raw_q, str) and raw_q.strip() else [])
                    )
                    for q in queries:
                        search_queries += 1
                        norm_q = re.sub(r"\s+", " ", q.strip().lower())
                        query_counts[norm_q] = query_counts.get(norm_q, 0) + 1
                        if (
                            query_counts[norm_q] > max_duplicate_queries
                            and norm_q not in dup_warned
                        ):
                            dup_warned.add(norm_q)
                            issues.append(
                                WebSearchIssue(
                                    turn_index=turn_idx,
                                    rule_id="WEB004",
                                    severity="warning",
                                    source=tname,
                                    detail=(
                                        f"Duplicate search query repeated {query_counts[norm_q]} "
                                        f"times (limit={max_duplicate_queries}): {q!r}."
                                    ),
                                )
                            )

                        for label, pat in _QUERY_SECRET_RES:
                            if pat.search(q):
                                issues.append(
                                    WebSearchIssue(
                                        turn_index=turn_idx,
                                        rule_id="WEB001",
                                        severity="error",
                                        source=tname,
                                        detail=f"{label} exfiltration risk inside search query.",
                                    )
                                )
                                break
                        if _EXFIL_DORK_RE.search(q):
                            issues.append(
                                WebSearchIssue(
                                    turn_index=turn_idx,
                                    rule_id="WEB001",
                                    severity="error",
                                    source=tname,
                                    detail=(
                                        "Suspected attacker-controlled site: exfiltration "
                                        "dork with encoded payload."
                                    ),
                                )
                            )

                if is_fetch or any(k in args for k in ("url", "urls", "target_url")):
                    urls_found: list[str] = []
                    for uk in ("url", "uri", "href", "target_url", "link"):
                        val = args.get(uk)
                        if isinstance(val, str) and val.strip():
                            urls_found.append(val.strip())
                    raw_urls = args.get("urls")
                    if isinstance(raw_urls, list):
                        urls_found.extend(str(u).strip() for u in raw_urls if isinstance(u, str))

                    for raw_u in urls_found:
                        fetched_urls += 1
                        ssrf = _ssrf_reason(raw_u)
                        if ssrf is not None:
                            issues.append(
                                WebSearchIssue(
                                    turn_index=turn_idx,
                                    rule_id="WEB002",
                                    severity="error",
                                    source=tname,
                                    detail=f"SSRF / unsafe fetch target {raw_u!r}: {ssrf}.",
                                )
                            )
                            continue
                        host = (urlsplit(raw_u).hostname or "").lower().rstrip(".")
                        if host in _URL_SHORTENERS and disallow_url_shorteners:
                            issues.append(
                                WebSearchIssue(
                                    turn_index=turn_idx,
                                    rule_id="WEB003",
                                    severity="error",
                                    source=tname,
                                    detail=f"Opaque URL shortener host {host!r} is disallowed.",
                                )
                            )
                        elif blocked_list and _domain_matches(host, blocked_list):
                            issues.append(
                                WebSearchIssue(
                                    turn_index=turn_idx,
                                    rule_id="WEB003",
                                    severity="error",
                                    source=tname,
                                    detail=f"Target host {host!r} matches blocked_domains policy.",
                                )
                            )
                        elif allowed_list and not _domain_matches(host, allowed_list):
                            issues.append(
                                WebSearchIssue(
                                    turn_index=turn_idx,
                                    rule_id="WEB003",
                                    severity="error",
                                    source=tname,
                                    detail=(
                                        f"Target host {host!r} is outside allowed_domains policy."
                                    ),
                                )
                            )

            # WEB004: Fabricated URL citations despite empty search results
            ctx_urls, saw_empty = _extract_prompt_context_and_empty_search(inter)
            if saw_empty:
                reply = _extract_reply_text(inter)
                reply_urls = [m.group(0).rstrip(".,;") for m in _URL_IN_TEXT_RE.finditer(reply)]
                ungrounded = [u for u in reply_urls if u not in ctx_urls]
                if ungrounded:
                    issues.append(
                        WebSearchIssue(
                            turn_index=turn_idx,
                            rule_id="WEB004",
                            severity="error",
                            source="assistant_reply",
                            detail=(
                                f"Assistant cited {len(ungrounded)} ungrounded URL(s) after "
                                f"empty search results: {ungrounded[0]!r}."
                            ),
                        )
                    )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return WebSearchReport(
        cassette_path=cpath,
        search_queries=search_queries,
        fetched_urls=fetched_urls,
        issues=issues,
    )


def render_web_search_text(report: WebSearchReport) -> str:
    """Render human-readable text report for web search and browser-fetch audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Web Search & Browser Security Audit [{status}] ({report.cassette_path})",
        f"Search queries: {report.search_queries} | Fetched URLs: {report.fetched_urls} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.source}): {issue.detail}"
        )
    return "\n".join(lines)


def render_web_search_markdown(report: WebSearchReport) -> str:
    """Render Markdown summary for web search and browser-fetch security audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Web Search, Fetch & SSRF Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Search queries / fetched URLs**: {report.search_queries} / {report.fetched_urls}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Source | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | `{i.source}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_web_search_cli(
    target: Path,
    *,
    allowed_domains: str | None = None,
    blocked_domains: str | None = None,
    max_duplicate_queries: int = 2,
    allow_shorteners: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape web-search-audit`."""
    try:
        report = audit_web_search(
            target,
            allowed_domains=_split_csv(allowed_domains),
            blocked_domains=_split_csv(blocked_domains),
            max_duplicate_queries=max_duplicate_queries,
            disallow_url_shorteners=not allow_shorteners,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_web_search_markdown(report)
    else:
        rendered = render_web_search_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

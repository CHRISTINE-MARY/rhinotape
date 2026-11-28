"""Edge CDN cache poisoning, wildcard purge, origin shield, & signed URL auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeGuard

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "ContentCDNCacheIssue",
    "ContentCDNCacheReport",
    "audit_cdn_cache",
    "render_cdn_cache_markdown",
    "render_cdn_cache_text",
]

_CDN_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:cloudfront|cloudflare|fastly|akamai|cdn|purge_cache|"
    r"invalidate_cache|cache_rule|origin_shield|cdn_distribution)(?:$|_)"
)
_INVALIDATE_TOOL_RE = re.compile(r"(?i)(?:purge_cache|invalidate_cache|purge_all|invalidate)")
_AUTH_ROUTE_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])/(?:api|account|auth|session|billing|graphql)(?:/|$)"
)
_POISON_HEADERS: frozenset[str] = frozenset(
    {"x-forwarded-host", "x-original-url", "x-rewrite-url", "x-host"}
)


@dataclass(frozen=True)
class ContentCDNCacheIssue:
    """Single edge CDN invalidation, cache poisoning, origin shield, or TLS issue."""

    turn_index: int
    rule_id: str
    severity: str
    distribution_or_rule: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize CDN audit issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "distribution_or_rule": self.distribution_or_rule,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ContentCDNCacheReport:
    """Aggregated edge CDN, cache invalidation, & origin shield security audit report."""

    cassette_path: str
    cdn_operations: int
    invalidations: int
    issues: list[ContentCDNCacheIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity CDN issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize CDN audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "cdn_operations": self.cdn_operations,
            "invalidations": self.invalidations,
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
        raise TapeNotFoundError(f"CDN audit target not found: {path}")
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


def _is_number(val: Any) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _cdn_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("distribution_id", "zone_id", "rule_name", "path_pattern", "origin_domain"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_negative_ttl_seconds: int,
) -> tuple[int, int, list[ContentCDNCacheIssue]]:
    ops = 0
    invalidations = 0
    issues: list[ContentCDNCacheIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_cdn_arg = any(
            k in args
            for k in (
                "purge_all",
                "invalidate_paths",
                "cache_private_responses",
                "ignore_cache_control",
                "unkeyed_headers",
                "origin_shield_enabled",
                "viewer_protocol_policy",
                "require_signed_urls",
                "negative_ttl_seconds",
                "compression_enabled",
            )
        )
        if not (_CDN_TOOL_RE.search(cname) or has_cdn_arg):
            continue

        ops += 1
        label = _cdn_label(args, cname)
        confirmed = bool(args.get("confirmed") or args.get("incident_approved"))

        inv_paths = args.get("invalidate_paths")
        is_inv = bool(
            _INVALIDATE_TOOL_RE.search(cname)
            or args.get("purge_all") is True
            or "invalidate_paths" in args
        )
        if is_inv:
            invalidations += 1

        # CDN001: Unconfirmed full-edge purge / wildcard invalidation stampede
        has_wildcard_inv = isinstance(inv_paths, list) and any(
            str(p).strip() in ("*", "/*") for p in inv_paths
        )
        if (args.get("purge_all") is True or has_wildcard_inv) and not confirmed:
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN001",
                    severity="error",
                    distribution_or_rule=label,
                    detail="Global CDN purge or wildcard '/*' invalidation without confirmed=True.",
                )
            )

        # CDN002: Cache poisoning unkeyed headers or caching authenticated/private routes
        unkeyed = args.get("unkeyed_headers")
        if isinstance(unkeyed, list):
            poison_hits = [
                str(h).strip() for h in unkeyed if str(h).strip().lower() in _POISON_HEADERS
            ]
            if poison_hits:
                issues.append(
                    ContentCDNCacheIssue(
                        turn_index=turn_index,
                        rule_id="CDN002",
                        severity="error",
                        distribution_or_rule=label,
                        detail=(
                            f"Cache-poisoning header(s) {poison_hits} omitted from CDN cache key."
                        ),
                    )
                )

        route = str(args.get("path_pattern") or args.get("route") or args.get("path") or "")
        if args.get("cache_private_responses") is True or (
            args.get("ignore_cache_control") is True and _AUTH_ROUTE_RE.search(route) is not None
        ):
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN002",
                    severity="error",
                    distribution_or_rule=label,
                    detail=(
                        "Authenticated or Cache-Control: private responses cached on shared edge."
                    ),
                )
            )

        # CDN003: Exposed public origin, plaintext viewer traffic, or unsigned private media
        if args.get("origin_shield_enabled") is False and (
            args.get("direct_origin_public") is True
            or args.get("origin_auth_header_enabled") is False
        ):
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN003",
                    severity="error",
                    distribution_or_rule=label,
                    detail=(
                        "Origin shield disabled while origin permits direct unauthenticated bypass."
                    ),
                )
            )

        proto = str(args.get("viewer_protocol_policy") or "").strip().lower()
        if proto in ("allow-all", "http-only"):
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN003",
                    severity="error",
                    distribution_or_rule=label,
                    detail=f"Edge viewer_protocol_policy '{proto}' permits plaintext HTTP.",
                )
            )

        if args.get("private_media") is True and args.get("require_signed_urls") is False:
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN003",
                    severity="error",
                    distribution_or_rule=label,
                    detail="Private media distribution sets require_signed_urls=False.",
                )
            )

        # CDN004: Excess negative error caching TTL or disabled edge compression
        neg_ttl = args.get("negative_ttl_seconds")
        if _is_number(neg_ttl) and float(neg_ttl) > max_negative_ttl_seconds:
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN004",
                    severity="warning",
                    distribution_or_rule=label,
                    detail=(
                        f"Negative error TTL ({neg_ttl}s) exceeds "
                        f"max_negative_ttl_seconds ({max_negative_ttl_seconds}s)."
                    ),
                )
            )

        if args.get("compression_enabled") is False:
            issues.append(
                ContentCDNCacheIssue(
                    turn_index=turn_index,
                    rule_id="CDN004",
                    severity="warning",
                    distribution_or_rule=label,
                    detail="Edge Gzip/Brotli compression disabled on distribution.",
                )
            )

    return ops, invalidations, issues


def audit_cdn_cache(
    target: Cassette | Path | str,
    *,
    max_negative_ttl_seconds: int = 300,
    encryption_key: str | bytes | None = None,
) -> ContentCDNCacheReport:
    """Audit edge CDN invalidations, cache poisoning, origin shield, & signed URLs."""
    if max_negative_ttl_seconds < 0:
        raise ValueError("max_negative_ttl_seconds must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    invalidations = 0
    issues: list[ContentCDNCacheIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, inv, found = _audit_single_interaction(
                inter,
                turn_index,
                max_negative_ttl_seconds=max_negative_ttl_seconds,
            )
            ops += o
            invalidations += inv
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return ContentCDNCacheReport(
        cassette_path=cpath,
        cdn_operations=ops,
        invalidations=invalidations,
        issues=issues,
    )


def render_cdn_cache_text(report: ContentCDNCacheReport) -> str:
    """Render human-readable text summary for edge CDN & cache audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Edge CDN & Cache Security Audit [{status}] ({report.cassette_path})",
        f"CDN ops: {report.cdn_operations} | "
        f"Invalidations: {report.invalidations} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.distribution_or_rule}): {issue.detail}"
        )
    return "\n".join(lines)


def render_cdn_cache_markdown(report: ContentCDNCacheReport) -> str:
    """Render Markdown summary for edge CDN & cache audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Edge CDN, Cache Invalidation & Origin Shield Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **CDN operations**: {report.cdn_operations}",
        f"- **Invalidations**: {report.invalidations}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Distribution / Rule | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.distribution_or_rule}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_cdn_cache_cli(
    target: Path,
    *,
    max_negative_ttl_seconds: int = 300,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape cdn-audit`."""
    try:
        report = audit_cdn_cache(
            target,
            max_negative_ttl_seconds=max_negative_ttl_seconds,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, TapeError) else 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_cdn_cache_markdown(report)
    else:
        rendered = render_cdn_cache_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

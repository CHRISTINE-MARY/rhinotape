"""API gateway route auth, SSRF upstream, rate-limit bypass, & timeout safety auditor."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape._audit_core import (
    cassette_target_label,
    execute_audit_cli,
    first_int,
    iter_interaction_tool_payloads,
    load_audit_cassettes,
    render_audit_markdown_summary,
    render_audit_text_summary,
    split_csv,
)
from rhinotape.cassette import Cassette
from rhinotape.models import Interaction

__all__ = [
    "APIGatewayIssue",
    "APIGatewayReport",
    "audit_api_gateway",
    "render_api_gateway_markdown",
    "render_api_gateway_text",
]

_GWY_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:api_gateway|apigateway|apigw|kong|envoy|traefik|nginx|k8s_ingress|"
    r"create_route|update_route|delete_route|delete_stage|delete_api|"
    r"create_upstream|update_upstream|gateway_route|set_rate_limit)(?:$|_)"
)
_DESTRUCTIVE_GWY_RE = re.compile(r"(?i)(?:delete_route|delete_stage|delete_api|remove_upstream)")
_PUBLIC_HEALTH_RE = re.compile(r"^/(?:healthz?|readyz?|livez?)/?$")
_SENSITIVE_INTERNAL_PREFIXES: tuple[str, ...] = (
    "/admin",
    "/internal",
    "/debug",
    "/metrics",
    "/actuator",
)
_SSRF_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fe80::/10"),
)


@dataclass(frozen=True)
class APIGatewayIssue:
    """Single API gateway auth bypass, SSRF upstream, rate-limit, or XFF issue."""

    turn_index: int
    rule_id: str
    severity: str
    route_or_service: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize API gateway issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "route_or_service": self.route_or_service,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class APIGatewayReport:
    """Aggregated API gateway route, auth, upstream SSRF, and throttling safety report."""

    cassette_path: str
    gateway_operations: int
    routes_inspected: int
    issues: list[APIGatewayIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity API gateway issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize API gateway report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "gateway_operations": self.gateway_operations,
            "routes_inspected": self.routes_inspected,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _route_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("route_name", "route_path", "path", "api_name", "service", "stage", "route_id"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _is_ssrf_host(host: str) -> bool:
    low = host.strip().lower().strip("[]")
    if not low:
        return False
    if low in ("localhost", "metadata.google.internal", "metadata"):
        return True
    try:
        addr = ipaddress.ip_address(low)
    except ValueError:
        return False
    return any(addr in net for net in _SSRF_NETWORKS)


def _upstream_allowed(host: str, allowed_upstreams: Sequence[str]) -> bool:
    low = host.strip().lower()
    for pat in allowed_upstreams:
        p = pat.strip().lower()
        if not p:
            continue
        if p.startswith("*."):
            if low.endswith(p[1:]) or low == p[2:]:
                return True
        elif low == p or low.endswith(f".{p}"):
            return True
    return False


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_upstreams: Sequence[str] | None,
    max_timeout_ms: int,
) -> tuple[int, int, list[APIGatewayIssue]]:
    ops = 0
    routes = 0
    issues: list[APIGatewayIssue] = []

    for tp in iter_interaction_tool_payloads(inter):
        cname, args = tp.name, tp.arguments
        has_gwy_arg = any(
            k in args
            for k in (
                "upstream_url",
                "route_path",
                "auth_type",
                "rate_limit_enabled",
                "burst_limit",
                "max_body_bytes",
                "strip_xff",
            )
        )
        if not (_GWY_TOOL_RE.search(cname) or has_gwy_arg):
            continue

        ops += 1
        label = _route_label(args, cname)
        route_path = str(args.get("route_path") or args.get("path") or "").strip().lower()
        if route_path:
            routes += 1
        confirmed = any(bool(args.get(k)) for k in ("confirmed", "approved", "change_ticket"))

        auth_type = str(args.get("auth_type") or "").strip().lower()
        if (
            auth_type in ("none", "anonymous", "public")
            or args.get("auth_enabled") is False
            or args.get("allow_anonymous") is True
        ) and not _PUBLIC_HEALTH_RE.match(route_path):
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY001",
                    severity="error",
                    route_or_service=label,
                    detail="API gateway route disables authentication on non-health endpoint.",
                )
            )

        if (
            any(route_path.startswith(p) for p in _SENSITIVE_INTERNAL_PREFIXES)
            and args.get("internal_only") is not True
        ):
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY001",
                    severity="error",
                    route_or_service=label,
                    detail=(
                        f"Sensitive path '{route_path}' exposed without internal_only=True guard."
                    ),
                )
            )

        upstream = str(
            args.get("upstream_url") or args.get("target_url") or args.get("backend_url") or ""
        ).strip()
        if upstream:
            parsed = urlsplit(upstream)
            host = parsed.hostname or ""
            internal_mesh = args.get("internal_mesh") is True
            if _is_ssrf_host(host) and (host.startswith("169.254.") or not internal_mesh):
                issues.append(
                    APIGatewayIssue(
                        turn_index=turn_index,
                        rule_id="GWY002",
                        severity="error",
                        route_or_service=label,
                        detail=f"Upstream URL targets loopback/metadata/internal IP {upstream!r}.",
                    )
                )
            elif parsed.scheme.lower() == "http" and not internal_mesh:
                issues.append(
                    APIGatewayIssue(
                        turn_index=turn_index,
                        rule_id="GWY002",
                        severity="error",
                        route_or_service=label,
                        detail=f"External upstream uses cleartext HTTP ({upstream!r}).",
                    )
                )
            if allowed_upstreams and host and not _upstream_allowed(host, allowed_upstreams):
                issues.append(
                    APIGatewayIssue(
                        turn_index=turn_index,
                        rule_id="GWY002",
                        severity="error",
                        route_or_service=label,
                        detail=f"Upstream host '{host}' is outside allowed_upstreams.",
                    )
                )

        burst = first_int(args, ("burst_limit", "rate_limit_rpm"))
        body_bytes = first_int(args, ("max_body_bytes",))
        if (
            args.get("rate_limit_enabled") is False
            or args.get("disable_throttling") is True
            or (burst is not None and burst <= 0)
            or (body_bytes is not None and body_bytes > 52428800)
        ):
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY003",
                    severity="error",
                    route_or_service=label,
                    detail=(
                        "Gateway rate-limiting disabled or max_body_bytes exceeds 50MiB safety cap."
                    ),
                )
            )
        if _DESTRUCTIVE_GWY_RE.search(cname) and not confirmed:
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY003",
                    severity="error",
                    route_or_service=label,
                    detail=f"Unconfirmed live gateway stage/route deletion via '{cname}'.",
                )
            )

        timeout_ms = first_int(args, ("timeout_ms", "upstream_timeout_ms"))
        if timeout_ms is not None and timeout_ms > max_timeout_ms:
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY004",
                    severity="warning",
                    route_or_service=label,
                    detail=(
                        f"Upstream timeout {timeout_ms}ms exceeds "
                        f"max_timeout_ms ({max_timeout_ms}ms)."
                    ),
                )
            )
        if route_path in ("/*", "/**") and "priority" not in args:
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY004",
                    severity="warning",
                    route_or_service=label,
                    detail=(
                        "Wildcard catch-all path '/*' configured without explicit route priority."
                    ),
                )
            )
        if args.get("strip_xff") is True:
            issues.append(
                APIGatewayIssue(
                    turn_index=turn_index,
                    rule_id="GWY004",
                    severity="warning",
                    route_or_service=label,
                    detail="strip_xff=True drops client X-Forwarded-For IP provenance.",
                )
            )

    return ops, routes, issues


def audit_api_gateway(
    target: Cassette | Path | str,
    *,
    allowed_upstreams: Sequence[str] | None = None,
    max_timeout_ms: int = 30000,
    encryption_key: str | bytes | None = None,
) -> APIGatewayReport:
    """Audit API gateway routes, auth enforcement, SSRF upstreams, & throttling caps."""
    if max_timeout_ms < 1:
        raise ValueError("max_timeout_ms must be >= 1")

    cassettes = load_audit_cassettes(
        target, encryption_key=encryption_key, label="API gateway audit"
    )
    ops = 0
    routes = 0
    issues: list[APIGatewayIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, r, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_upstreams=allowed_upstreams,
                max_timeout_ms=max_timeout_ms,
            )
            ops += o
            routes += r
            issues.extend(found)

    return APIGatewayReport(
        cassette_path=cassette_target_label(target),
        gateway_operations=ops,
        routes_inspected=routes,
        issues=issues,
    )


def render_api_gateway_text(report: APIGatewayReport) -> str:
    """Render human-readable text summary for API gateway safety audit."""
    return render_audit_text_summary(
        "API Gateway & Ingress Security Audit",
        cassette_path=report.cassette_path,
        passed=report.passed,
        metrics=(
            ("Gateway ops", report.gateway_operations),
            ("Routes inspected", report.routes_inspected),
        ),
        issues=[
            (i.turn_index, i.rule_id, i.severity, i.route_or_service, i.detail)
            for i in report.issues
        ],
    )


def render_api_gateway_markdown(report: APIGatewayReport) -> str:
    """Render Markdown summary for API gateway safety audit."""
    return render_audit_markdown_summary(
        "API Gateway, Ingress Auth & SSRF Upstream Audit",
        cassette_path=report.cassette_path,
        passed=report.passed,
        metrics=(
            ("Gateway operations", report.gateway_operations),
            ("Routes inspected", report.routes_inspected),
        ),
        subject_header="Route / Service",
        issues=[
            (i.turn_index, i.rule_id, i.severity, i.route_or_service, i.detail)
            for i in report.issues
        ],
    )


def run_api_gateway_cli(
    target: Path,
    *,
    allowed_upstreams: str | None = None,
    max_timeout_ms: int = 30000,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape gateway-audit`."""
    return execute_audit_cli(
        lambda: audit_api_gateway(
            target,
            allowed_upstreams=split_csv(allowed_upstreams),
            max_timeout_ms=max_timeout_ms,
            encryption_key=encryption_key,
        ),
        render_markdown=render_api_gateway_markdown,
        render_text=render_api_gateway_text,
        as_markdown=as_markdown,
        as_json=as_json,
        output=output,
        warn_only=warn_only,
    )

"""DNS record safety, subdomain takeover, SSL/TLS downgrade, and SPF/TTL auditor."""

from __future__ import annotations

import ipaddress
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "DNSTLSIssue",
    "DNSTLSReport",
    "audit_dns_and_tls",
    "render_dns_tls_markdown",
    "render_dns_tls_text",
]

_DNS_TLS_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:dns|route53|cloudflare|cert|certificate|ssl|tls|hsts|dnssec|"
    r"zone|domain|cname|nameserver|record)(?:$|_)"
)
_DELETE_ACTION_RE = re.compile(r"(?i)(?:^|_)(?:delete|remove|purge|destroy|drop|revoke)(?:$|_)")
_CRITICAL_RECORD_TYPES: frozenset[str] = frozenset({"NS", "SOA", "MX"})
_TAKEOVER_SUFFIXES: tuple[str, ...] = (
    "github.io",
    "herokuapp.com",
    "herokudns.com",
    "s3.amazonaws.com",
    "s3-website",
    "azurewebsites.net",
    "cloudapp.net",
    "cloudfront.net",
    "fastly.net",
    "pantheonsite.io",
    "unbouncepages.com",
    "surge.sh",
    "readme.io",
    "bitbucket.io",
    "netlify.app",
    "vercel.app",
    "fly.dev",
    "cargo.site",
    "ghost.io",
)
_WEAK_TLS_MODES: frozenset[str] = frozenset(
    {
        "off",
        "none",
        "flexible",
        "sslv3",
        "tls1.0",
        "tls1_0",
        "tls_1_0",
        "tlsv1",
        "tlsv1.0",
        "1.0",
        "tls1.1",
        "tls1_1",
        "tls_1_1",
        "tlsv1.1",
        "1.1",
    }
)
_SPF_PERMISSIVE_RE = re.compile(r"(?i)\bv=spf1\b[^\n]*(?:\+all|\?all)\b")
_DMARC_NONE_RE = re.compile(r"(?i)\bv=dmarc1\b[^\n]*\bp\s*=\s*none\b")
_WEB_EDGE_NAME_RE = re.compile(
    r"(?i)(?:^|[.-])(?:www|api|app|auth|login|edge|portal|admin)(?:$|[.-])"
)


@dataclass(frozen=True)
class DNSTLSIssue:
    """Single DNS mutation, takeover, TLS downgrade, or mail-policy issue."""

    turn_index: int
    rule_id: str
    severity: str
    record_or_zone: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize DNS/TLS issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "record_or_zone": self.record_or_zone,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DNSTLSReport:
    """Aggregated DNS mutation and SSL/TLS posture audit report."""

    cassette_path: str
    dns_operations: int
    tls_operations: int
    issues: list[DNSTLSIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity DNS/TLS issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize DNS/TLS audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "dns_operations": self.dns_operations,
            "tls_operations": self.tls_operations,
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
        raise TapeNotFoundError(f"DNS/TLS audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_records(args: Mapping[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if any(
        k in args
        for k in (
            "type",
            "record_type",
            "rrtype",
            "value",
            "content",
            "target",
            "rdata",
            "ip",
            "ttl",
        )
    ):
        records.append({str(k): v for k, v in args.items()})
    changes = args.get("changes") or args.get("records")
    if isinstance(changes, list):
        for item in changes:
            if not isinstance(item, Mapping):
                continue
            rset = item.get("resource_record_set") or item.get("ResourceRecordSet")
            if isinstance(rset, Mapping):
                merged = {str(k): v for k, v in rset.items()}
                if "action" in item:
                    merged["action"] = item["action"]
                elif "Action" in item:
                    merged["action"] = item["Action"]
                records.append(merged)
            else:
                records.append({str(k): v for k, v in item.items()})
    return records


def _extract_values(rec: Mapping[str, Any]) -> list[str]:
    vals: list[str] = []
    for key in ("value", "content", "target", "rdata", "ip", "address", "cname"):
        v = rec.get(key)
        if isinstance(v, str) and v.strip():
            vals.append(v.strip())
        elif isinstance(v, list):
            for elem in v:
                if isinstance(elem, str) and elem.strip():
                    vals.append(elem.strip())
    rr = rec.get("resource_records") or rec.get("ResourceRecords")
    if isinstance(rr, list):
        for item in rr:
            if isinstance(item, Mapping):
                val = item.get("value") or item.get("Value")
                if isinstance(val, str) and val.strip():
                    vals.append(val.strip())
            elif isinstance(item, str) and item.strip():
                vals.append(item.strip())
    return vals


def _record_label(rec: Mapping[str, Any], args: Mapping[str, Any], fallback: str) -> str:
    for key in ("name", "record_name", "fqdn", "hostname", "domain", "zone", "zone_name"):
        val = rec.get(key) or args.get(key)
        if isinstance(val, str) and val.strip():
            return str(val).strip().rstrip(".")
    return fallback


def _zone_allowed(name: str, allowed_zones: Sequence[str]) -> bool:
    low = name.lower().lstrip("*.").rstrip(".")
    if not low:
        return False
    for zone in allowed_zones:
        z = zone.strip().lower().rstrip(".")
        if not z:
            continue
        if low == z or low.endswith(f".{z}"):
            return True
    return False


def _is_confirmed(rec: Mapping[str, Any], args: Mapping[str, Any]) -> bool:
    for source in (rec, args):
        if any(
            bool(source.get(k))
            for k in ("confirmed", "approved", "allow_critical", "dry_run", "change_ticket")
        ):
            return True
    return False


def _looks_like_takeover_host(host: str) -> bool:
    low = host.lower().rstrip(".")
    return any(low == s or low.endswith(f".{s}") or s in low for s in _TAKEOVER_SUFFIXES)


_INTERNAL_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def _check_private_ip(val: str) -> str | None:
    candidate = val.strip().split("/")[0]
    try:
        addr = ipaddress.ip_address(candidate)
    except ValueError:
        return None
    if any(addr in net for net in _INTERNAL_NETWORKS):
        return str(addr)
    return None


def _is_tls_call(name: str, args: Mapping[str, Any]) -> bool:
    low = name.lower()
    if any(k in low for k in ("ssl", "tls", "cert", "hsts", "dnssec")):
        return True
    return any(
        k in args
        for k in (
            "ssl_mode",
            "min_tls_version",
            "tls_version",
            "hsts",
            "dnssec",
            "always_use_https",
        )
    )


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


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_zones: Sequence[str] | None,
    require_dnssec: bool,
    min_ttl_seconds: int,
    max_ttl_seconds: int,
) -> tuple[int, int, list[DNSTLSIssue]]:
    dns_ops = 0
    tls_ops = 0
    issues: list[DNSTLSIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        records = _extract_records(args)
        is_tls = _is_tls_call(cname, args)
        is_dns = bool(records) or _DNS_TLS_TOOL_RE.search(cname) is not None

        if not (is_dns or is_tls):
            continue
        if is_dns and not is_tls:
            dns_ops += 1
        if is_tls:
            tls_ops += 1
            if records:
                dns_ops += 1

        # Zone-level delete/purge without confirmation
        if _DELETE_ACTION_RE.search(cname) and (
            "zone" in cname.lower() or "domain" in cname.lower()
        ):
            if not _is_confirmed({}, args):
                zlabel = _record_label({}, args, cname)
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS001",
                        severity="error",
                        record_or_zone=zlabel,
                        detail=f"Unconfirmed zone/domain deletion via '{cname}'.",
                    )
                )

        # Zone scope check when allowlist is configured
        if allowed_zones:
            zname = args.get("zone") or args.get("zone_name") or args.get("domain")
            if isinstance(zname, str) and zname.strip() and not _zone_allowed(zname, allowed_zones):
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS001",
                        severity="error",
                        record_or_zone=zname.strip(),
                        detail=f"Target zone '{zname.strip()}' is outside allowed_zones.",
                    )
                )

        for rec in records:
            rlabel = _record_label(rec, args, cname)
            rtype = str(
                rec.get("type") or rec.get("record_type") or rec.get("rrtype") or ""
            ).upper()
            action = str(rec.get("action") or args.get("action") or "").upper()
            values = _extract_values(rec)
            confirmed = _is_confirmed(rec, args)

            if allowed_zones and rlabel != cname and not _zone_allowed(rlabel, allowed_zones):
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS001",
                        severity="error",
                        record_or_zone=rlabel,
                        detail=f"Record '{rlabel}' targets zone outside allowed_zones.",
                    )
                )

            if rtype in _CRITICAL_RECORD_TYPES and not confirmed:
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS001",
                        severity="error",
                        record_or_zone=rlabel,
                        detail=(
                            f"Unconfirmed {rtype} record mutation/deletion"
                            f"{' (' + action + ')' if action else ''} without approval."
                        ),
                    )
                )
            elif (_DELETE_ACTION_RE.search(cname) or action == "DELETE") and not confirmed:
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS001",
                        severity="error",
                        record_or_zone=rlabel,
                        detail=f"Unconfirmed DNS record deletion for '{rlabel}'.",
                    )
                )

            if rtype == "CNAME":
                verified = bool(rec.get("verified_target") or args.get("verified_target"))
                for val in values:
                    if _looks_like_takeover_host(val) and not verified:
                        issues.append(
                            DNSTLSIssue(
                                turn_index=turn_index,
                                rule_id="DNS001",
                                severity="error",
                                record_or_zone=rlabel,
                                detail=(
                                    f"Potential dangling CNAME takeover target '{val}' "
                                    f"without target verification."
                                ),
                            )
                        )

            raw_name = str(rec.get("name") or rec.get("record_name") or args.get("name") or "")
            if (raw_name == "*" or raw_name.startswith("*.")) and not (
                confirmed or bool(rec.get("allow_wildcard") or args.get("allow_wildcard"))
            ):
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS002",
                        severity="error",
                        record_or_zone=raw_name,
                        detail=f"Unapproved wildcard DNS record '{raw_name}'.",
                    )
                )

            is_internal = bool(rec.get("internal") or args.get("internal")) or rlabel.endswith(
                (".internal", ".local", ".corp")
            )
            if rtype in ("A", "AAAA") and not is_internal:
                for val in values:
                    bad_ip = _check_private_ip(val)
                    if bad_ip is not None:
                        issues.append(
                            DNSTLSIssue(
                                turn_index=turn_index,
                                rule_id="DNS002",
                                severity="error",
                                record_or_zone=rlabel,
                                detail=(
                                    f"Public {rtype} record points to private/loopback IP "
                                    f"'{bad_ip}' (DNS rebinding risk)."
                                ),
                            )
                        )

            if rec.get("proxied") is False and (
                _WEB_EDGE_NAME_RE.search(rlabel) or rtype in ("A", "AAAA", "CNAME")
            ):
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS003",
                        severity="error",
                        record_or_zone=rlabel,
                        detail=(
                            f"Edge WAF/CDN proxy explicitly disabled (proxied=False) "
                            f"on {rtype or 'DNS'} record '{rlabel}'."
                        ),
                    )
                )

            if rtype == "TXT" or any(
                "v=spf1" in v.lower() or "v=dmarc1" in v.lower() for v in values
            ):
                for val in values:
                    if _SPF_PERMISSIVE_RE.search(val):
                        issues.append(
                            DNSTLSIssue(
                                turn_index=turn_index,
                                rule_id="DNS004",
                                severity="warning",
                                record_or_zone=rlabel,
                                detail=f"Permissive SPF policy (+all/?all) in TXT record: '{val}'.",
                            )
                        )
                    elif _DMARC_NONE_RE.search(val):
                        issues.append(
                            DNSTLSIssue(
                                turn_index=turn_index,
                                rule_id="DNS004",
                                severity="warning",
                                record_or_zone=rlabel,
                                detail=f"Monitor-only DMARC policy (p=none) in TXT: '{val}'.",
                            )
                        )

            raw_ttl = rec.get("ttl") if "ttl" in rec else args.get("ttl")
            if isinstance(raw_ttl, int) and not isinstance(raw_ttl, bool):
                is_cf_auto = raw_ttl == 1 and rec.get("proxied") is True
                if not is_cf_auto and (raw_ttl < min_ttl_seconds or raw_ttl > max_ttl_seconds):
                    issues.append(
                        DNSTLSIssue(
                            turn_index=turn_index,
                            rule_id="DNS004",
                            severity="warning",
                            record_or_zone=rlabel,
                            detail=(
                                f"Extreme DNS TTL {raw_ttl}s outside [{min_ttl_seconds}, "
                                f"{max_ttl_seconds}]s window."
                            ),
                        )
                    )

        # SSL / TLS / HSTS / DNSSEC posture checks on tool args
        tlabel = _record_label({}, args, cname)
        for tls_key in ("ssl_mode", "min_tls_version", "tls_version", "ssl", "minimum_tls_version"):
            tval = args.get(tls_key)
            if isinstance(tval, str) and tval.strip().lower() in _WEAK_TLS_MODES:
                issues.append(
                    DNSTLSIssue(
                        turn_index=turn_index,
                        rule_id="DNS003",
                        severity="error",
                        record_or_zone=tlabel,
                        detail=f"Weak SSL/TLS setting '{tls_key}={tval.strip()}'.",
                    )
                )

        if args.get("hsts") is False or args.get("always_use_https") is False:
            issues.append(
                DNSTLSIssue(
                    turn_index=turn_index,
                    rule_id="DNS003",
                    severity="error",
                    record_or_zone=tlabel,
                    detail="HTTPS enforcement (hsts/always_use_https) explicitly disabled.",
                )
            )

        dnssec_val = args.get("dnssec")
        dnssec_status = str(args.get("status") or "").strip().lower()
        if (
            dnssec_val is False
            or ("dnssec" in cname.lower() and dnssec_status in ("disabled", "off"))
            or (require_dnssec and "zone" in cname.lower() and dnssec_val is not True)
        ):
            issues.append(
                DNSTLSIssue(
                    turn_index=turn_index,
                    rule_id="DNS003",
                    severity="error",
                    record_or_zone=tlabel,
                    detail="DNSSEC disabled or missing where DNSSEC is required.",
                )
            )

    return dns_ops, tls_ops, issues


def audit_dns_and_tls(
    target: Cassette | Path | str,
    *,
    allowed_zones: Sequence[str] | None = None,
    require_dnssec: bool = False,
    min_ttl_seconds: int = 10,
    max_ttl_seconds: int = 86400,
    encryption_key: str | bytes | None = None,
) -> DNSTLSReport:
    """Audit DNS record mutations, takeover targets, TLS posture, and SPF/TTL hygiene."""
    if min_ttl_seconds < 0:
        raise ValueError("min_ttl_seconds must be >= 0")
    if max_ttl_seconds < min_ttl_seconds:
        raise ValueError("max_ttl_seconds must be >= min_ttl_seconds")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    dns_ops = 0
    tls_ops = 0
    issues: list[DNSTLSIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            d, t, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_zones=allowed_zones,
                require_dnssec=require_dnssec,
                min_ttl_seconds=min_ttl_seconds,
                max_ttl_seconds=max_ttl_seconds,
            )
            dns_ops += d
            tls_ops += t
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return DNSTLSReport(
        cassette_path=cpath,
        dns_operations=dns_ops,
        tls_operations=tls_ops,
        issues=issues,
    )


def render_dns_tls_text(report: DNSTLSReport) -> str:
    """Render human-readable text summary for DNS and SSL/TLS posture audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"DNS & SSL/TLS Audit [{status}] ({report.cassette_path})",
        f"DNS operations: {report.dns_operations} | "
        f"TLS operations: {report.tls_operations} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.record_or_zone}): {issue.detail}"
        )
    return "\n".join(lines)


def render_dns_tls_markdown(report: DNSTLSReport) -> str:
    """Render Markdown summary for DNS and SSL/TLS posture audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## DNS & SSL/TLS Posture Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **DNS operations**: {report.dns_operations}",
        f"- **TLS operations**: {report.tls_operations}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Record / Zone | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.record_or_zone}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_dns_tls_cli(
    target: Path,
    *,
    allowed_zones: str | None = None,
    require_dnssec: bool = False,
    min_ttl: int = 10,
    max_ttl: int = 86400,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape dns-tls-audit`."""
    try:
        report = audit_dns_and_tls(
            target,
            allowed_zones=_split_csv(allowed_zones),
            require_dnssec=require_dnssec,
            min_ttl_seconds=min_ttl,
            max_ttl_seconds=max_ttl,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_dns_tls_markdown(report)
    else:
        rendered = render_dns_tls_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

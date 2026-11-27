"""Zero-Data-Retention (ZDR) and sovereign data residency compliance auditor."""

from __future__ import annotations

import fnmatch
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "REGION_HOST_TOKENS",
    "ZDRAuditIssue",
    "ZDRAuditReport",
    "audit_zdr_compliance",
    "render_zdr_markdown",
    "render_zdr_text",
]

REGION_HOST_TOKENS: dict[str, tuple[str, ...]] = {
    "eu": (
        "eu-",
        "eu.",
        ".eu.",
        "europe",
        "westeurope",
        "northeurope",
        "francecentral",
        "germanywestcentral",
        "swedencentral",
    ),
    "us": (
        "us-",
        "us.",
        ".us.",
        "eastus",
        "westus",
        "centralus",
    ),
}

_STATEFUL_PATH_SEGMENTS: tuple[str, ...] = (
    "/threads",
    "/assistants",
    "/conversations",
)
_STATEFUL_BODY_KEYS: tuple[str, ...] = (
    "previous_response_id",
    "conversation_id",
    "thread_id",
    "assistant_id",
)
_OPT_IN_HEADERS: tuple[str, ...] = (
    "x-openai-opt-in",
    "x-allow-training",
)


@dataclass(frozen=True)
class ZDRAuditIssue:
    """Single ZDR or sovereign residency policy finding."""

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
class ZDRAuditReport:
    """Aggregated Zero-Data-Retention & residency audit summary."""

    total_interactions: int
    llm_interactions: int
    issues: list[ZDRAuditIssue]
    observed_hosts: list[str]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dict."""
        return {
            "total_interactions": self.total_interactions,
            "llm_interactions": self.llm_interactions,
            "issues": [issue.to_dict() for issue in self.issues],
            "observed_hosts": list(self.observed_hosts),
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
        raise TapeNotFoundError(f"ZDR audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _host_matches_patterns(hostname: str, patterns: Sequence[str]) -> bool:
    lowered = hostname.lower()
    for pat in patterns:
        pat_l = pat.strip().lower()
        if not pat_l:
            continue
        if fnmatch.fnmatchcase(lowered, pat_l):
            return True
        if pat_l.startswith("*.") and lowered == pat_l[2:]:
            return True
    return False


def _is_openai_store_endpoint(path: str) -> bool:
    norm = path.rstrip("/").lower()
    return norm.endswith("/chat/completions") or norm.endswith("/responses")


def _has_truthy_string(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return False


def _audit_single_interaction(
    turn_index: int,
    inter: Interaction,
    *,
    require_explicit_store_false: bool,
    allowed_hosts: Sequence[str] | None,
    required_region: str | None,
    required_headers: Mapping[str, str] | None,
) -> list[ZDRAuditIssue]:
    findings: list[ZDRAuditIssue] = []
    url = inter.request.url
    parsed = urlsplit(url)
    path_lower = (parsed.path or "").lower()
    hostname = (parsed.hostname or "").lower()

    req_body = inter.request.body
    req_dict: Mapping[str, Any] = req_body if isinstance(req_body, Mapping) else {}
    resp_body = inter.response.body
    resp_dict: Mapping[str, Any] = resp_body if isinstance(resp_body, Mapping) else {}

    # ZDR001: retention opt-out (`store: false`) check
    store_val: object = req_dict.get("store")
    if store_val is True:
        findings.append(
            ZDRAuditIssue(
                turn_index=turn_index,
                rule_id="ZDR001",
                severity="error",
                url=url,
                detail="Request sets 'store': true, enabling server-side payload retention.",
            )
        )
    elif require_explicit_store_false and _is_openai_store_endpoint(path_lower):
        if store_val is not False:
            findings.append(
                ZDRAuditIssue(
                    turn_index=turn_index,
                    rule_id="ZDR001",
                    severity="error",
                    url=url,
                    detail=(
                        f"Endpoint {parsed.path or '/'} requires explicit 'store': false for ZDR."
                    ),
                )
            )

    # ZDR002: stateful storage / thread persistence APIs or IDs
    matched_segment = next((seg for seg in _STATEFUL_PATH_SEGMENTS if seg in path_lower), None)
    if matched_segment is not None:
        findings.append(
            ZDRAuditIssue(
                turn_index=turn_index,
                rule_id="ZDR002",
                severity="error",
                url=url,
                detail=(f"Stateful persistence segment {matched_segment!r} forbidden under ZDR."),
            )
        )
    else:
        for key in _STATEFUL_BODY_KEYS:
            req_val = req_dict.get(key)
            resp_val = resp_dict.get(key)
            has_req = isinstance(req_val, str) and bool(req_val.strip())
            has_resp = isinstance(resp_val, str) and bool(resp_val.strip())
            if has_req or has_resp:
                findings.append(
                    ZDRAuditIssue(
                        turn_index=turn_index,
                        rule_id="ZDR002",
                        severity="error",
                        url=url,
                        detail=f"Stateful server-side persistence field {key!r} present.",
                    )
                )
                break

    # ZDR003: host allowlist and sovereign region check
    host_allowed = allowed_hosts is not None and _host_matches_patterns(hostname, allowed_hosts)
    if allowed_hosts is not None and not host_allowed:
        findings.append(
            ZDRAuditIssue(
                turn_index=turn_index,
                rule_id="ZDR003",
                severity="error",
                url=url,
                detail=f"Target host {hostname!r} is not in allowed ZDR host allowlist.",
            )
        )
    elif required_region is not None:
        region_tokens = REGION_HOST_TOKENS[required_region]
        in_region = any(tok in hostname for tok in region_tokens)
        if not in_region and not host_allowed:
            findings.append(
                ZDRAuditIssue(
                    turn_index=turn_index,
                    rule_id="ZDR003",
                    severity="error",
                    url=url,
                    detail=(
                        f"Host {hostname!r} does not satisfy required sovereign residency "
                        f"region {required_region!r}."
                    ),
                )
            )

    # ZDR004: training opt-in markers and required ZDR headers
    lower_headers = {k.lower(): str(v) for k, v in inter.request.headers.items()}
    for hdr_name in _OPT_IN_HEADERS:
        if hdr_name in lower_headers and _has_truthy_string(lower_headers[hdr_name]):
            findings.append(
                ZDRAuditIssue(
                    turn_index=turn_index,
                    rule_id="ZDR004",
                    severity="error",
                    url=url,
                    detail=f"Forbidden training opt-in header {hdr_name!r} set.",
                )
            )

    meta_obj = req_dict.get("metadata")
    if isinstance(meta_obj, Mapping) and meta_obj.get("allow_training") is True:
        findings.append(
            ZDRAuditIssue(
                turn_index=turn_index,
                rule_id="ZDR004",
                severity="error",
                url=url,
                detail="Request metadata sets 'allow_training': true.",
            )
        )

    if required_headers:
        for req_k, req_v in required_headers.items():
            actual = lower_headers.get(req_k.lower())
            if actual is None or not actual.strip():
                findings.append(
                    ZDRAuditIssue(
                        turn_index=turn_index,
                        rule_id="ZDR004",
                        severity="error",
                        url=url,
                        detail=f"Missing required ZDR header {req_k!r}.",
                    )
                )
            elif req_v != "*" and actual.strip() != req_v:
                findings.append(
                    ZDRAuditIssue(
                        turn_index=turn_index,
                        rule_id="ZDR004",
                        severity="error",
                        url=url,
                        detail=(
                            f"Required ZDR header {req_k!r} has value {actual!r}; "
                            f"expected {req_v!r}."
                        ),
                    )
                )

    return findings


def audit_zdr_compliance(
    cassette: Cassette | Path | str,
    *,
    require_explicit_store_false: bool = True,
    allowed_hosts: Sequence[str] | None = None,
    required_region: str | None = None,
    required_headers: Mapping[str, str] | None = None,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> ZDRAuditReport:
    """Audit cassette interactions for Zero-Data-Retention and sovereign residency compliance."""
    norm_region: str | None = None
    if required_region is not None:
        norm_region = required_region.strip().lower()
        if norm_region not in REGION_HOST_TOKENS:
            valid = ", ".join(sorted(REGION_HOST_TOKENS))
            raise ValueError(
                f"Unknown required_region {required_region!r}; expected one of: {valid}."
            )

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[ZDRAuditIssue] = []
    hosts_seen: set[str] = set()
    total_interactions = 0
    llm_interactions = 0

    for item in cassettes:
        for inter in item.interactions:
            host = (urlsplit(inter.request.url).hostname or "").lower()
            if host:
                hosts_seen.add(host)
            summary = inter.llm
            if summary.provider != "unknown" or summary.model is not None:
                llm_interactions += 1
            issues.extend(
                _audit_single_interaction(
                    total_interactions,
                    inter,
                    require_explicit_store_false=require_explicit_store_false,
                    allowed_hosts=allowed_hosts,
                    required_region=norm_region,
                    required_headers=required_headers,
                )
            )
            total_interactions += 1

    has_error = any(issue.severity == "error" for issue in issues)
    passed = True if warn_only else not has_error
    return ZDRAuditReport(
        total_interactions=total_interactions,
        llm_interactions=llm_interactions,
        issues=issues,
        observed_hosts=sorted(hosts_seen),
        passed=passed,
    )


def render_zdr_text(report: ZDRAuditReport) -> str:
    """Format ZDRAuditReport as human-readable plain text."""
    status = "PASS" if report.passed else "FAIL"
    hosts_str = ", ".join(report.observed_hosts) if report.observed_hosts else "none"
    lines = [
        f"ZDR & Sovereign Residency Audit: {status}",
        f"  Interactions    : {report.total_interactions} (LLM: {report.llm_interactions})",
        f"  Observed Hosts  : {hosts_str}",
        f"  Issues Found    : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_zdr_markdown(report: ZDRAuditReport) -> str:
    """Format ZDRAuditReport as a Markdown report."""
    status = "PASS" if report.passed else "FAIL"
    hosts_str = (
        ", ".join(f"`{h}`" for h in report.observed_hosts) if report.observed_hosts else "none"
    )
    lines = [
        f"## ZDR & Sovereign Residency Audit: `{status}`",
        "",
        f"- **Interactions**: {report.total_interactions} (LLM: {report.llm_interactions})",
        f"- **Observed Hosts**: {hosts_str}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Severity | Detail |",
                "| --- | ---: | --- | --- |",
            ]
        )
        for issue in report.issues:
            lines.append(
                f"| `{issue.rule_id}` | {issue.turn_index} | `{issue.severity}` | {issue.detail} |"
            )
    return "\n".join(lines)


def _parse_header_specs(raw_headers: Sequence[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_headers or ():
        if "=" not in item:
            raise ValueError(f"Invalid --require-header {item!r}: expected KEY=VALUE.")
        k, v = item.split("=", 1)
        key = k.strip()
        if not key:
            raise ValueError(f"Invalid --require-header {item!r}: empty header name.")
        parsed[key] = v.strip()
    return parsed


def run_zdr_audit_cli(
    target: Path,
    *,
    require_explicit_store_false: bool = True,
    allowed_hosts: Sequence[str] | None = None,
    required_region: str | None = None,
    require_header_specs: Sequence[str] | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute ZDR & residency audit via CLI."""
    req_headers = _parse_header_specs(require_header_specs)
    report = audit_zdr_compliance(
        target,
        require_explicit_store_false=require_explicit_store_false,
        allowed_hosts=list(allowed_hosts) if allowed_hosts else None,
        required_region=required_region,
        required_headers=req_headers or None,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_zdr_markdown(report)
    else:
        rendered = render_zdr_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

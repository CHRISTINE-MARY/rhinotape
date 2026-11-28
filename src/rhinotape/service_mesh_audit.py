"""Service mesh (Istio/Linkerd/Envoy) mTLS, AuthPolicy, fault injection, & pool auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "ServiceMeshIssue",
    "ServiceMeshReport",
    "audit_service_mesh",
    "render_service_mesh_markdown",
    "render_service_mesh_text",
]

_MESH_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:istio|linkerd|service_mesh|mesh|peer_authentication|"
    r"authorization_policy|destination_rule|virtual_service|traffic_split|"
    r"envoy_filter|consul_intention)(?:$|_)"
)
_DEST_RULE_RE = re.compile(r"(?i)(?:destination_rule|upstream_pool|circuit_pool)")
_MTLS_TOOL_RE = re.compile(r"(?i)(?:peer_authentication|mtls|destination_rule)")


@dataclass(frozen=True)
class ServiceMeshIssue:
    """Single service mesh mTLS downgrade, wildcard AuthZ, fault chaos, or retry finding."""

    turn_index: int
    rule_id: str
    severity: str
    resource_or_mesh: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize service mesh issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "resource_or_mesh": self.resource_or_mesh,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ServiceMeshReport:
    """Aggregated service mesh mTLS, AuthorizationPolicy, chaos, & traffic report."""

    cassette_path: str
    mesh_operations: int
    mtls_policies_inspected: int
    issues: list[ServiceMeshIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity service mesh issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize service mesh report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "mesh_operations": self.mesh_operations,
            "mtls_policies_inspected": self.mtls_policies_inspected,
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
        raise TapeNotFoundError(f"Service mesh audit target not found: {path}")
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


def _num_val(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return None


def _mesh_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("policy_name", "rule_name", "service", "host", "namespace", "workload", "name"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _has_wildcard(raw: Any) -> bool:
    if raw == "*":
        return True
    if isinstance(raw, list):
        return any(str(x).strip() == "*" for x in raw)
    return False


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    require_strict_mtls: bool,
    max_mirror_percent: float,
) -> tuple[int, int, list[ServiceMeshIssue]]:
    ops = 0
    mtls_cnt = 0
    issues: list[ServiceMeshIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_mesh_arg = any(
            k in args
            for k in (
                "mtls_mode",
                "principals",
                "sidecar_inject",
                "fault_abort_percent",
                "fault_delay_ms",
                "mirror_percent",
                "outlier_detection",
                "tls_verify",
            )
        )
        if not (_MESH_TOOL_RE.search(cname) or has_mesh_arg):
            continue

        ops += 1
        label = _mesh_label(args, cname)
        confirmed = any(bool(args.get(k)) for k in ("confirmed", "approved", "change_ticket"))

        # MSH001: mTLS downgrade (DISABLE / PERMISSIVE) or tls_verify=False
        mtls_mode = str(args.get("mtls_mode") or "").strip().upper()
        if mtls_mode or _MTLS_TOOL_RE.search(cname):
            mtls_cnt += 1
        if mtls_mode == "DISABLE" or (require_strict_mtls and mtls_mode == "PERMISSIVE"):
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH001",
                    severity="error",
                    resource_or_mesh=label,
                    detail=f"Mesh PeerAuthentication sets weak mtls_mode={mtls_mode!r}.",
                )
            )
        if args.get("tls_verify") is False:
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH001",
                    severity="error",
                    resource_or_mesh=label,
                    detail="DestinationRule disables upstream TLS verification (tls_verify=False).",
                )
            )

        # MSH002: Wildcard AuthorizationPolicy or unconfirmed sidecar bypass
        if (
            _has_wildcard(args.get("principals"))
            or _has_wildcard(args.get("namespaces"))
            or args.get("allow_all") is True
        ):
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH002",
                    severity="error",
                    resource_or_mesh=label,
                    detail="Wildcard AuthorizationPolicy allows all principals/namespaces ('*').",
                )
            )
        if args.get("sidecar_inject") is False and not confirmed:
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH002",
                    severity="error",
                    resource_or_mesh=label,
                    detail="Envoy sidecar injection disabled without approval (mTLS bypass).",
                )
            )

        # MSH003: Unscoped production chaos fault injection or excess traffic mirroring
        abort_pct = _num_val(args.get("fault_abort_percent")) or 0.0
        delay_ms = _num_val(args.get("fault_delay_ms")) or 0.0
        if (abort_pct > 0 or delay_ms > 0) and not (
            str(args.get("canary_header") or "").strip() and confirmed
        ):
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH003",
                    severity="error",
                    resource_or_mesh=label,
                    detail="Fault injection chaos activated without canary_header & confirmation.",
                )
            )

        mirror_pct = _num_val(args.get("mirror_percent"))
        if mirror_pct is not None and mirror_pct > max_mirror_percent:
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH003",
                    severity="error",
                    resource_or_mesh=label,
                    detail=(
                        f"Traffic mirroring ({mirror_pct:.1f}%) exceeds max_mirror_percent "
                        f"({max_mirror_percent:.1f}%)."
                    ),
                )
            )

        # MSH004: DestinationRule missing outlier_detection or retry amplification
        if _DEST_RULE_RE.search(cname) and not args.get("outlier_detection"):
            issues.append(
                ServiceMeshIssue(
                    turn_index=turn_index,
                    rule_id="MSH004",
                    severity="warning",
                    resource_or_mesh=label,
                    detail="DestinationRule lacks circuit-breaking outlier_detection policy.",
                )
            )
        if "retries" in args:
            r = args["retries"]
            if isinstance(r, int) and not isinstance(r, bool) and r > 3:
                issues.append(
                    ServiceMeshIssue(
                        turn_index=turn_index,
                        rule_id="MSH004",
                        severity="warning",
                        resource_or_mesh=label,
                        detail=f"High mesh retry count ({r} > 3) risks retry storm amplification.",
                    )
                )

    return ops, mtls_cnt, issues


def audit_service_mesh(
    target: Cassette | Path | str,
    *,
    require_strict_mtls: bool = True,
    max_mirror_percent: float = 20.0,
    encryption_key: str | bytes | None = None,
) -> ServiceMeshReport:
    """Audit service mesh mTLS modes, AuthorizationPolicy wildcards, chaos, & retries."""
    if not (0.0 <= max_mirror_percent <= 100.0):
        raise ValueError("max_mirror_percent must be between 0 and 100")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    mtls_cnt = 0
    issues: list[ServiceMeshIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, m, found = _audit_single_interaction(
                inter,
                turn_index,
                require_strict_mtls=require_strict_mtls,
                max_mirror_percent=max_mirror_percent,
            )
            ops += o
            mtls_cnt += m
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return ServiceMeshReport(
        cassette_path=cpath,
        mesh_operations=ops,
        mtls_policies_inspected=mtls_cnt,
        issues=issues,
    )


def render_service_mesh_text(report: ServiceMeshReport) -> str:
    """Render human-readable text summary for service mesh safety audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Service Mesh mTLS & Policy Audit [{status}] ({report.cassette_path})",
        f"Mesh ops: {report.mesh_operations} | "
        f"mTLS policies inspected: {report.mtls_policies_inspected} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.resource_or_mesh}): {issue.detail}"
        )
    return "\n".join(lines)


def render_service_mesh_markdown(report: ServiceMeshReport) -> str:
    """Render Markdown summary for service mesh safety audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Service Mesh mTLS, AuthorizationPolicy & Fault-Injection Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Mesh operations**: {report.mesh_operations}",
        f"- **mTLS policies inspected**: {report.mtls_policies_inspected}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Resource / Mesh | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.resource_or_mesh}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_service_mesh_cli(
    target: Path,
    *,
    allow_permissive_mtls: bool = False,
    max_mirror_percent: float = 20.0,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape mesh-audit`."""
    try:
        report = audit_service_mesh(
            target,
            require_strict_mtls=not allow_permissive_mtls,
            max_mirror_percent=max_mirror_percent,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_service_mesh_markdown(report)
    else:
        rendered = render_service_mesh_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

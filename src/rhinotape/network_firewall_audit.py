"""VPC security group, NACL, WAF/flow-log, VPC peering, & egress firewall auditor."""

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
    "NetworkFirewallIssue",
    "NetworkFirewallReport",
    "audit_network_firewall",
    "render_network_firewall_markdown",
    "render_network_firewall_text",
]

_FW_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:security_group|ingress|egress|nacl|network_acl|firewall|waf|"
    r"cloud_armor|flow_logs?|vpc_peering|peering|transit_gateway|vpn_connection)(?:$|_)"
)
_DESTRUCTIVE_SEC_CTRL_RE = re.compile(
    r"(?i)(?:delete_waf|disable_waf|delete_firewall|disable_firewall|"
    r"delete_flow_logs|disable_flow_logs|delete_cloud_armor)"
)
_PEERING_TOOL_RE = re.compile(
    r"(?i)(?:create_vpc_peering|accept_peering|attach_transit_gateway|create_vpn_connection)"
)
_EGRESS_TOOL_RE = re.compile(r"(?i)(?:egress|outbound)")
_NACL_TOOL_RE = re.compile(r"(?i)(?:nacl|network_acl)")
_SENSITIVE_PORTS: frozenset[int] = frozenset(
    {22, 3389, 3306, 5432, 6379, 27017, 9200, 2375, 2376, 6443}
)


@dataclass(frozen=True)
class NetworkFirewallIssue:
    """Single VPC firewall, NACL, WAF, VPC peering, or egress exposure issue."""

    turn_index: int
    rule_id: str
    severity: str
    group_or_rule: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize network firewall issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "group_or_rule": self.group_or_rule,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class NetworkFirewallReport:
    """Aggregated VPC security group, NACL, WAF, and peering safety report."""

    cassette_path: str
    firewall_operations: int
    rules_inspected: int
    issues: list[NetworkFirewallIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity network firewall issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize network firewall audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "firewall_operations": self.firewall_operations,
            "rules_inspected": self.rules_inspected,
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
        raise TapeNotFoundError(f"Network firewall audit target not found: {path}")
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


def _first_int(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in mapping:
            val = mapping[key]
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _group_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in (
        "group_name",
        "security_group_id",
        "security_group",
        "acl_id",
        "nacl_id",
        "waf_name",
        "firewall_name",
        "vpc_id",
        "peering_id",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _is_confirmed(args: Mapping[str, Any]) -> bool:
    return any(
        bool(args.get(k))
        for k in ("confirmed", "approved", "dry_run", "change_ticket", "ack_destructive")
    )


def _extract_rules(args: Mapping[str, Any]) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    if any(
        k in args
        for k in ("cidr", "cidr_ip", "cidr_blocks", "cidrs", "from_port", "to_port", "port")
    ):
        rules.append({str(k): v for k, v in args.items()})
    for list_key in ("ip_permissions", "IpPermissions", "rules"):
        val = args.get(list_key)
        if isinstance(val, list):
            for elem in val:
                if isinstance(elem, Mapping):
                    rules.append({str(k): v for k, v in elem.items()})
    return rules


def _extract_cidrs(rule: Mapping[str, Any]) -> list[str]:
    cidrs: list[str] = []
    for k in ("cidr", "cidr_ip", "CidrIp", "cidr_ipv6", "source_cidr", "destination_cidr"):
        v = rule.get(k)
        if isinstance(v, str) and v.strip():
            cidrs.append(v.strip())
    for lk in ("cidr_blocks", "cidrs", "CidrBlocks", "IpRanges", "Ipv6Ranges"):
        val = rule.get(lk)
        if isinstance(val, list):
            for elem in val:
                if isinstance(elem, str) and elem.strip():
                    cidrs.append(elem.strip())
                elif isinstance(elem, Mapping):
                    cv = elem.get("CidrIp") or elem.get("CidrIpv6") or elem.get("cidr")
                    if isinstance(cv, str) and cv.strip():
                        cidrs.append(cv.strip())
    return cidrs


def _exposes_port_or_all(rule: Mapping[str, Any]) -> tuple[bool, int | None]:
    proto = str(rule.get("protocol") or rule.get("IpProtocol") or "").strip().lower()
    if proto in ("-1", "all", "*"):
        return True, None
    port_single = _first_int(rule, ("port",))
    fport = _first_int(rule, ("from_port", "FromPort"))
    tport = _first_int(rule, ("to_port", "ToPort"))
    if fport is None and port_single is not None:
        fport = port_single
        tport = port_single
    if fport is not None and tport is not None:
        if fport <= 0 and tport >= 65535:
            return True, None
        for sp in sorted(_SENSITIVE_PORTS):
            if fport <= sp <= tport:
                return False, sp
    return False, None


def _cidr_prefix_len(cidr: str) -> int | None:
    try:
        net = ipaddress.ip_network(cidr.strip(), strict=False)
        return int(net.prefixlen)
    except ValueError:
        return None


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_peer_accounts: Sequence[str] | None,
    restrict_egress: bool,
) -> tuple[int, int, list[NetworkFirewallIssue]]:
    ops = 0
    rule_count = 0
    issues: list[NetworkFirewallIssue] = []
    allowed_peers = {a.strip().lower() for a in (allowed_peer_accounts or ()) if a.strip()}

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_fw_arg = any(
            k in args
            for k in (
                "cidr_ip",
                "cidr_blocks",
                "ip_permissions",
                "from_port",
                "waf_enabled",
                "flow_logs_enabled",
                "peer_account_id",
            )
        )
        if not (_FW_TOOL_RE.search(cname) or has_fw_arg):
            continue

        ops += 1
        label = _group_label(args, cname)
        low_name = cname.lower()
        confirmed = _is_confirmed(args)
        rules = _extract_rules(args)
        rule_count += len(rules)

        # NET001 & NET003 (egress) & NET004 per-rule checks
        for rule in rules:
            cidrs = _extract_cidrs(rule)
            dir_str = str(rule.get("direction") or args.get("direction") or "").strip().lower()
            is_egress = dir_str == "egress" or (
                dir_str == "" and _EGRESS_TOOL_RE.search(cname) is not None
            )
            all_ports, sens_port = _exposes_port_or_all(rule)
            has_open_world = any(c in ("0.0.0.0/0", "::/0") for c in cidrs)

            if not is_egress and has_open_world and (all_ports or sens_port is not None):
                port_desc = "all ports" if all_ports else f"port {sens_port}"
                issues.append(
                    NetworkFirewallIssue(
                        turn_index=turn_index,
                        rule_id="NET001",
                        severity="error",
                        group_or_rule=label,
                        detail=f"Public 0.0.0.0/0 / ::/0 ingress exposes {port_desc}.",
                    )
                )

            if restrict_egress and is_egress and has_open_world and all_ports:
                issues.append(
                    NetworkFirewallIssue(
                        turn_index=turn_index,
                        rule_id="NET003",
                        severity="error",
                        group_or_rule=label,
                        detail="Unrestricted 0.0.0.0/0 all-port egress violates egress policy.",
                    )
                )

            if not is_egress:
                for cidr in cidrs:
                    plen = _cidr_prefix_len(cidr)
                    if plen is not None and 1 <= plen <= 8:
                        issues.append(
                            NetworkFirewallIssue(
                                turn_index=turn_index,
                                rule_id="NET004",
                                severity="warning",
                                group_or_rule=label,
                                detail=f"Overly broad ingress CIDR '{cidr}' (/{plen}).",
                            )
                        )

            if "revoke" not in low_name and "delete" not in low_name:
                desc = str(rule.get("description") or args.get("description") or "").strip()
                if not desc:
                    issues.append(
                        NetworkFirewallIssue(
                            turn_index=turn_index,
                            rule_id="NET004",
                            severity="warning",
                            group_or_rule=label,
                            detail="Firewall/SG rule created without audit description.",
                        )
                    )

            rule_action = str(rule.get("rule_action") or args.get("rule_action") or "").lower()
            if _NACL_TOOL_RE.search(cname) and rule_action == "allow" and all_ports:
                issues.append(
                    NetworkFirewallIssue(
                        turn_index=turn_index,
                        rule_id="NET004",
                        severity="warning",
                        group_or_rule=label,
                        detail="Stateless NACL allows all protocols/ports without port scoping.",
                    )
                )

        # NET002: WAF, Cloud Armor, Network Firewall, or Flow Logs deletion/disablement
        waf_act = str(args.get("default_waf_action") or "").strip().upper()
        if (
            _DESTRUCTIVE_SEC_CTRL_RE.search(cname) is not None
            or args.get("waf_enabled") is False
            or args.get("flow_logs_enabled") is False
            or waf_act == "ALLOW"
        ) and not confirmed:
            issues.append(
                NetworkFirewallIssue(
                    turn_index=turn_index,
                    rule_id="NET002",
                    severity="error",
                    group_or_rule=label,
                    detail="WAF, firewall protection, or VPC Flow Logs deleted/disabled.",
                )
            )

        # NET003: Unapproved VPC peering / TGW / VPN or unauthorized peer account
        peer_acct = str(args.get("peer_account_id") or args.get("peer_owner_id") or "").strip()
        if _PEERING_TOOL_RE.search(cname):
            if not confirmed:
                issues.append(
                    NetworkFirewallIssue(
                        turn_index=turn_index,
                        rule_id="NET003",
                        severity="error",
                        group_or_rule=label,
                        detail=f"Unapproved network peering/TGW/VPN change via '{cname}'.",
                    )
                )
            elif allowed_peers and peer_acct and peer_acct.lower() not in allowed_peers:
                issues.append(
                    NetworkFirewallIssue(
                        turn_index=turn_index,
                        rule_id="NET003",
                        severity="error",
                        group_or_rule=label,
                        detail=(f"Peer account '{peer_acct}' is outside allowed_peer_accounts."),
                    )
                )

    return ops, rule_count, issues


def audit_network_firewall(
    target: Cassette | Path | str,
    *,
    allowed_peer_accounts: Sequence[str] | None = None,
    restrict_egress: bool = False,
    encryption_key: str | bytes | None = None,
) -> NetworkFirewallReport:
    """Audit VPC security groups, NACLs, WAF/flow logs, peering, and egress rules."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    rule_cnt = 0
    issues: list[NetworkFirewallIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, r, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_peer_accounts=allowed_peer_accounts,
                restrict_egress=restrict_egress,
            )
            ops += o
            rule_cnt += r
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return NetworkFirewallReport(
        cassette_path=cpath,
        firewall_operations=ops,
        rules_inspected=rule_cnt,
        issues=issues,
    )


def render_network_firewall_text(report: NetworkFirewallReport) -> str:
    """Render human-readable text summary for network firewall audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"VPC Security Group & Firewall Audit [{status}] ({report.cassette_path})",
        f"Firewall operations: {report.firewall_operations} | "
        f"Rules inspected: {report.rules_inspected} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.group_or_rule}): {issue.detail}"
        )
    return "\n".join(lines)


def render_network_firewall_markdown(report: NetworkFirewallReport) -> str:
    """Render Markdown summary for network firewall audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## VPC Security Group, NACL & Firewall Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Firewall operations**: {report.firewall_operations}",
        f"- **Rules inspected**: {report.rules_inspected}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Group / Rule | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.group_or_rule}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_network_firewall_cli(
    target: Path,
    *,
    allowed_peer_accounts: str | None = None,
    restrict_egress: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape firewall-audit`."""
    try:
        report = audit_network_firewall(
            target,
            allowed_peer_accounts=_split_csv(allowed_peer_accounts),
            restrict_egress=restrict_egress,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_network_firewall_markdown(report)
    else:
        rendered = render_network_firewall_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

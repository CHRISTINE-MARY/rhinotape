"""Enterprise endpoint management (MDM), EDR tamper protection, & fleet posture auditor."""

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
    "EndpointMDMIssue",
    "EndpointMDMReport",
    "audit_endpoint_mdm",
    "render_endpoint_mdm_markdown",
    "render_endpoint_mdm_text",
]

_MDM_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:jamf|intune|kandji|workspace_one|crowdstrike|sentinelone|mdm|"
    r"wipe_device|factory_reset|erase_device|bulk_lock_devices|deploy_profile|"
    r"push_mdm_script|enroll_device)(?:$|_)"
)
_DESTRUCTIVE_MDM_RE = re.compile(
    r"(?i)(?:wipe_device|factory_reset|erase_device|bulk_lock_devices)"
)
_ENROLL_TOOL_RE = re.compile(r"(?i)(?:enroll_device|byod_enroll)")
_SCRIPT_PIPE_RE = re.compile(r"(?i)(?:http://|(?:curl|wget)[^\n|]+\|\s*(?:ba)?sh\b)")


@dataclass(frozen=True)
class EndpointMDMIssue:
    """Single MDM remote wipe, EDR tamper protection, script, or compliance issue."""

    turn_index: int
    rule_id: str
    severity: str
    device_or_profile: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize endpoint MDM audit issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "device_or_profile": self.device_or_profile,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class EndpointMDMReport:
    """Aggregated enterprise endpoint MDM, EDR defense, & fleet posture audit report."""

    cassette_path: str
    mdm_operations: int
    destructive_actions: int
    issues: list[EndpointMDMIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity MDM issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize endpoint MDM audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "mdm_operations": self.mdm_operations,
            "destructive_actions": self.destructive_actions,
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
        raise TapeNotFoundError(f"Endpoint MDM audit target not found: {path}")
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


def _mdm_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("device_id", "serial_number", "profile_name", "policy_name", "group_id"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_update_deferral_days: int,
) -> tuple[int, int, list[EndpointMDMIssue]]:
    ops = 0
    destructive = 0
    issues: list[EndpointMDMIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_mdm_arg = any(
            k in args
            for k in (
                "edr_tamper_protection",
                "disk_encryption",
                "host_firewall_enabled",
                "profile_signed",
                "package_signed",
                "os_update_deferral_days",
                "device_ids",
                "remote_wipe",
            )
        )
        if not (_MDM_TOOL_RE.search(cname) or has_mdm_arg):
            continue

        ops += 1
        label = _mdm_label(args, cname)
        confirmed = bool(args.get("confirmed") or args.get("security_approved"))
        has_ticket = bool(str(args.get("ticket_id") or "").strip())
        dev_ids = args.get("device_ids")
        multi_target = isinstance(dev_ids, list) and len(dev_ids) > 1
        lower_name = cname.lower()

        is_destructive = (
            _DESTRUCTIVE_MDM_RE.search(cname) is not None
            or args.get("remote_wipe") is True
            or (multi_target and ("wipe" in lower_name or "lock" in lower_name))
        )
        if is_destructive:
            destructive += 1
            if not (confirmed and has_ticket):
                issues.append(
                    EndpointMDMIssue(
                        turn_index=turn_index,
                        rule_id="MDM001",
                        severity="error",
                        device_or_profile=label,
                        detail=(
                            "Remote device wipe/factory reset or fleet lock requires "
                            "confirmed=True/security_approved=True and ticket_id."
                        ),
                    )
                )

        # MDM002: Disabling EDR tamper protection, disk encryption, or host firewall
        if args.get("edr_tamper_protection") is False:
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM002",
                    severity="error",
                    device_or_profile=label,
                    detail="EDR agent tamper protection disabled (edr_tamper_protection=False).",
                )
            )
        if args.get("disk_encryption") is False:
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM002",
                    severity="error",
                    device_or_profile=label,
                    detail="Full-disk encryption (FileVault/BitLocker) set to disabled.",
                )
            )
        if args.get("host_firewall_enabled") is False:
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM002",
                    severity="error",
                    device_or_profile=label,
                    detail="Endpoint host firewall disabled (host_firewall_enabled=False).",
                )
            )

        # MDM003: Unsigned configuration profile/package or plaintext curl|bash root script
        if args.get("profile_signed") is False or args.get("package_signed") is False:
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM003",
                    severity="error",
                    device_or_profile=label,
                    detail="Unsigned MDM configuration profile or installer package deployed.",
                )
            )

        script_blob = "\n".join(
            str(args.get(k) or "") for k in ("script", "payload_url", "command")
        )
        if (
            (args.get("run_as_root") is True or "script" in lower_name)
            and script_blob.strip()
            and _SCRIPT_PIPE_RE.search(script_blob) is not None
        ):
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM003",
                    severity="error",
                    device_or_profile=label,
                    detail=(
                        "MDM root script fetches plaintext http:// or pipes curl/wget into shell."
                    ),
                )
            )

        # MDM004: Excess OS patch deferral or unverified BYOD compliance enrollment
        deferral = args.get("os_update_deferral_days")
        if _is_number(deferral) and float(deferral) > max_update_deferral_days:
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM004",
                    severity="warning",
                    device_or_profile=label,
                    detail=(
                        f"OS security patch deferral ({deferral}d) exceeds "
                        f"max_update_deferral_days ({max_update_deferral_days}d)."
                    ),
                )
            )

        ownership = str(args.get("ownership") or "").strip().lower()
        if (ownership == "byod" or _ENROLL_TOOL_RE.search(cname) is not None) and args.get(
            "compliance_checked"
        ) is False:
            issues.append(
                EndpointMDMIssue(
                    turn_index=turn_index,
                    rule_id="MDM004",
                    severity="warning",
                    device_or_profile=label,
                    detail="BYOD/device enrollment allowed with compliance_checked=False.",
                )
            )

    return ops, destructive, issues


def audit_endpoint_mdm(
    target: Cassette | Path | str,
    *,
    max_update_deferral_days: int = 30,
    encryption_key: str | bytes | None = None,
) -> EndpointMDMReport:
    """Audit enterprise endpoint MDM wipes, EDR tamper defense, scripts, & compliance."""
    if max_update_deferral_days < 0:
        raise ValueError("max_update_deferral_days must be >= 0")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    destructive = 0
    issues: list[EndpointMDMIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, d, found = _audit_single_interaction(
                inter,
                turn_index,
                max_update_deferral_days=max_update_deferral_days,
            )
            ops += o
            destructive += d
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return EndpointMDMReport(
        cassette_path=cpath,
        mdm_operations=ops,
        destructive_actions=destructive,
        issues=issues,
    )


def render_endpoint_mdm_text(report: EndpointMDMReport) -> str:
    """Render human-readable text summary for endpoint MDM & fleet posture audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Enterprise Endpoint MDM & Fleet Audit [{status}] ({report.cassette_path})",
        f"MDM ops: {report.mdm_operations} | "
        f"Destructive actions: {report.destructive_actions} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.device_or_profile}): {issue.detail}"
        )
    return "\n".join(lines)


def render_endpoint_mdm_markdown(report: EndpointMDMReport) -> str:
    """Render Markdown summary for endpoint MDM & fleet posture audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Enterprise Endpoint Management (MDM) & Fleet Posture Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **MDM operations**: {report.mdm_operations}",
        f"- **Destructive actions**: {report.destructive_actions}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Device / Profile | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.device_or_profile}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_endpoint_mdm_cli(
    target: Path,
    *,
    max_update_deferral_days: int = 30,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape mdm-audit`."""
    try:
        report = audit_endpoint_mdm(
            target,
            max_update_deferral_days=max_update_deferral_days,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, TapeError) else 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_endpoint_mdm_markdown(report)
    else:
        rendered = render_endpoint_mdm_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

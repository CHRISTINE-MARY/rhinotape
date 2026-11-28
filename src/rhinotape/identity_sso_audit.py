"""Enterprise IdP, workforce MFA, SAML/OIDC federation, & standing super-admin auditor."""

from __future__ import annotations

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
    "IdentitySSOIssue",
    "IdentitySSOReport",
    "audit_identity_sso",
    "render_identity_sso_markdown",
    "render_identity_sso_text",
]

_IDP_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:okta|entra|ping_id|onelogin|scim|saml|idp|disable_mfa|"
    r"reset_all_factors|assign_admin_role|configure_saml|configure_oidc|"
    r"disable_conditional_access|create_scim_token|invite_guest|sso_policy)(?:$|_)"
)
_MFA_BYPASS_TOOL_RE = re.compile(r"(?i)(?:disable_mfa|reset_all_factors|bypass_mfa)")
_COND_ACCESS_DISABLE_RE = re.compile(r"(?i)(?:disable_conditional_access|delete_ca_policy)")
_GUEST_INVITE_RE = re.compile(r"(?i)(?:invite_guest|create_guest)")
_SUPER_ROLES: frozenset[str] = frozenset({"global_admin", "super_admin", "org_admin"})


@dataclass(frozen=True)
class IdentitySSOIssue:
    """Single workforce MFA bypass, standing super-admin, SAML/OIDC, or SCIM issue."""

    turn_index: int
    rule_id: str
    severity: str
    identity_or_app: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize IdP/SSO issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "identity_or_app": self.identity_or_app,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IdentitySSOReport:
    """Aggregated enterprise IdP, workforce MFA, federation, & admin privilege report."""

    cassette_path: str
    idp_operations: int
    admin_grants: int
    issues: list[IdentitySSOIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity IdP/SSO issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize IdP/SSO audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "idp_operations": self.idp_operations,
            "admin_grants": self.admin_grants,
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
        raise TapeNotFoundError(f"Identity/SSO audit target not found: {path}")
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


def _idp_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("user_id", "app_name", "policy_name", "role", "issuer_domain", "token_name"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _domain_allowed(domain: str, allowed_domains: Sequence[str]) -> bool:
    low = domain.strip().lower()
    for pat in allowed_domains:
        p = pat.strip().lower().lstrip("*.")
        if p and (low == p or low.endswith(f".{p}")):
            return True
    return False


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    allowed_idp_domains: Sequence[str] | None,
    max_token_ttl_days: int,
) -> tuple[int, int, list[IdentitySSOIssue]]:
    ops = 0
    admins = 0
    issues: list[IdentitySSOIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_idp_arg = any(
            k in args
            for k in (
                "mfa_policy",
                "pim_timebound_hours",
                "want_assertions_signed",
                "redirect_uris",
                "issuer_domain",
                "trusted_ips",
                "non_expiring_token",
                "token_ttl_days",
                "max_session_hours",
            )
        )
        if not (_IDP_TOOL_RE.search(cname) or has_idp_arg):
            continue

        ops += 1
        label = _idp_label(args, cname)
        sec_ok = bool(args.get("security_approved") or args.get("confirmed"))

        # IDP001: Workforce MFA bypass or permanent standing super-admin privilege
        mfa_pol = str(args.get("mfa_policy") or "").strip().upper()
        if (
            _MFA_BYPASS_TOOL_RE.search(cname) is not None or mfa_pol in ("OPTIONAL", "DISABLED")
        ) and not sec_ok:
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP001",
                    severity="error",
                    identity_or_app=label,
                    detail="Workforce MFA disabled/weakened without security_approved=True.",
                )
            )

        role = str(args.get("role") or "").strip().lower()
        if role in _SUPER_ROLES:
            admins += 1
            pim_h = args.get("pim_timebound_hours")
            has_pim = isinstance(pim_h, int) and not isinstance(pim_h, bool) and pim_h > 0
            if not (has_pim and sec_ok):
                issues.append(
                    IdentitySSOIssue(
                        turn_index=turn_index,
                        rule_id="IDP001",
                        severity="error",
                        identity_or_app=label,
                        detail=(
                            f"Permanent standing '{role}' privilege granted without "
                            "PIM timebound duration & security approval."
                        ),
                    )
                )

        # IDP002: Unsafe SAML/OIDC federation (unsigned assertions, wildcard redirect, rogue IdP)
        if args.get("want_assertions_signed") is False:
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP002",
                    severity="error",
                    identity_or_app=label,
                    detail="SAML federation sets want_assertions_signed=False.",
                )
            )
        redirs = args.get("redirect_uris")
        if isinstance(redirs, list) and any("*" in str(u) for u in redirs):
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP002",
                    severity="error",
                    identity_or_app=label,
                    detail="OIDC application configures wildcard '*' redirect URI.",
                )
            )
        issuer = str(args.get("issuer_domain") or "").strip()
        if allowed_idp_domains and issuer and not _domain_allowed(issuer, allowed_idp_domains):
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP002",
                    severity="error",
                    identity_or_app=label,
                    detail=f"IdP issuer_domain '{issuer}' is outside allowed_idp_domains.",
                )
            )

        # IDP003: Conditional access disable/0.0.0.0/0 trust or non-expiring/excess SCIM token
        trusted_ips = args.get("trusted_ips")
        has_open_ip = isinstance(trusted_ips, list) and any(
            str(ip).strip() in ("0.0.0.0/0", "::/0") for ip in trusted_ips
        )
        if (
            _COND_ACCESS_DISABLE_RE.search(cname) is not None
            or args.get("conditional_access_enabled") is False
            or has_open_ip
        ) and not sec_ok:
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP003",
                    severity="error",
                    identity_or_app=label,
                    detail="Conditional Access disabled or trusts global 0.0.0.0/0.",
                )
            )

        ttl_days = args.get("token_ttl_days")
        if args.get("non_expiring_token") is True or (
            isinstance(ttl_days, int)
            and not isinstance(ttl_days, bool)
            and ttl_days > max_token_ttl_days
        ):
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP003",
                    severity="error",
                    identity_or_app=label,
                    detail=(
                        f"SCIM/admin API token is non-expiring or exceeds "
                        f"max_token_ttl_days ({max_token_ttl_days}d)."
                    ),
                )
            )

        # IDP004: Excess SSO session lifetime or indefinite guest account
        sess_h = args.get("max_session_hours")
        if isinstance(sess_h, int) and not isinstance(sess_h, bool) and sess_h > 24:
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP004",
                    severity="warning",
                    identity_or_app=label,
                    detail=f"Excessive SSO session lifetime ({sess_h}h > 24h).",
                )
            )

        utype = str(args.get("user_type") or "").strip().lower()
        if (_GUEST_INVITE_RE.search(cname) is not None or utype == "guest") and not str(
            args.get("expiration_date") or ""
        ).strip():
            issues.append(
                IdentitySSOIssue(
                    turn_index=turn_index,
                    rule_id="IDP004",
                    severity="warning",
                    identity_or_app=label,
                    detail="External guest identity provisioned without expiration_date.",
                )
            )

    return ops, admins, issues


def audit_identity_sso(
    target: Cassette | Path | str,
    *,
    allowed_idp_domains: Sequence[str] | None = None,
    max_token_ttl_days: int = 90,
    encryption_key: str | bytes | None = None,
) -> IdentitySSOReport:
    """Audit workforce MFA, SAML/OIDC federation, standing admin PIM, & SCIM tokens."""
    if max_token_ttl_days < 1:
        raise ValueError("max_token_ttl_days must be >= 1")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    admins = 0
    issues: list[IdentitySSOIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, a, found = _audit_single_interaction(
                inter,
                turn_index,
                allowed_idp_domains=allowed_idp_domains,
                max_token_ttl_days=max_token_ttl_days,
            )
            ops += o
            admins += a
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return IdentitySSOReport(
        cassette_path=cpath,
        idp_operations=ops,
        admin_grants=admins,
        issues=issues,
    )


def render_identity_sso_text(report: IdentitySSOReport) -> str:
    """Render human-readable text summary for enterprise IdP & SSO audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Enterprise IdP & SSO Security Audit [{status}] ({report.cassette_path})",
        f"IdP ops: {report.idp_operations} | "
        f"Admin grants: {report.admin_grants} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.identity_or_app}): {issue.detail}"
        )
    return "\n".join(lines)


def render_identity_sso_markdown(report: IdentitySSOReport) -> str:
    """Render Markdown summary for enterprise IdP & SSO audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Enterprise IdP, Workforce MFA & Federation Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **IdP operations**: {report.idp_operations}",
        f"- **Super-admin grants**: {report.admin_grants}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Identity / App | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.identity_or_app}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_identity_sso_cli(
    target: Path,
    *,
    allowed_idp_domains: str | None = None,
    max_token_ttl_days: int = 90,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape idp-audit`."""
    try:
        report = audit_identity_sso(
            target,
            allowed_idp_domains=_split_csv(allowed_idp_domains),
            max_token_ttl_days=max_token_ttl_days,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_identity_sso_markdown(report)
    else:
        rendered = render_identity_sso_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

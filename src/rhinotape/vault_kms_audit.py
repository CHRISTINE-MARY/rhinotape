"""Secret Vault, KMS decryption, ephemeral lease TTL, and credential hygiene auditor."""

from __future__ import annotations

import base64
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
    "VaultKMSIssue",
    "VaultKMSReport",
    "audit_vault_kms",
    "render_vault_kms_markdown",
    "render_vault_kms_text",
]

_VAULT_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:vault_read|vault_write|vault_list|vault_delete|vault_create_token|"
    r"get_secret_value|put_secret_value|delete_secret|list_secrets|kms_decrypt|"
    r"kms_encrypt|kms_disable_key_rotation|create_access_key|create_service_account_key|"
    r"get_vault_secret|read_secret)(?:$|_)"
)
_VAULT_HTTP_PATHS: tuple[str, ...] = (
    "/v1/secret",
    "/v1/auth/token",
    "/v1/sys/",
    "/kms",
    "/secrets",
)

_SECRET_FIELD_KEYS: frozenset[str] = frozenset(
    {
        "secretstring",
        "plaintext",
        "secret_value",
        "secret",
        "password",
        "api_key",
        "token",
        "private_key",
    }
)
_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "created_time",
        "deletion_time",
        "destroyed",
        "version",
        "request_id",
        "lease_id",
        "arn",
        "name",
    }
)
_WILDCARD_PATHS: frozenset[str] = frozenset(
    {"", "/", "*", "secret", "secret/", "secret/*", "kv", "kv/", "kv/*"}
)
_TTL_UNIT_RE = re.compile(
    r"(?i)^\s*(\d+(?:\.\d+)?)\s*(s|sec|secs|m|min|mins|h|hr|hrs|d|days?)?\s*$"
)


@dataclass(frozen=True)
class VaultKMSIssue:
    """Single secret-echo, root-token, static-key, or lease-TTL violation."""

    turn_index: int
    rule_id: str
    severity: str
    operation: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize vault/KMS issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "operation": self.operation,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VaultKMSReport:
    """Aggregated secret Vault, KMS, and ephemeral credential hygiene audit report."""

    cassette_path: str
    vault_operations: int
    secrets_read: int
    issues: list[VaultKMSIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity Vault/KMS issues were detected."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize vault/KMS audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "vault_operations": self.vault_operations,
            "secrets_read": self.secrets_read,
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
        raise TapeNotFoundError(f"Vault audit target not found: {path}")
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


def _collect_secrets_from_obj(obj: Any, out: set[str], *, in_vault_data: bool = False) -> None:
    if isinstance(obj, str):
        if in_vault_data and len(obj) >= 8:
            out.add(obj)
        elif obj.strip().startswith("{"):
            parsed = _parse_json_mapping(obj)
            if parsed:
                _collect_secrets_from_obj(parsed, out, in_vault_data=in_vault_data)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _METADATA_KEYS:
                continue
            if kl in _SECRET_FIELD_KEYS and isinstance(v, str) and len(v) >= 8:
                out.add(v)
                parsed = _parse_json_mapping(v)
                if parsed:
                    _collect_secrets_from_obj(parsed, out, in_vault_data=True)
            elif kl == "data":
                _collect_secrets_from_obj(v, out, in_vault_data=True)
            else:
                _collect_secrets_from_obj(v, out, in_vault_data=in_vault_data)
    elif isinstance(obj, list):
        for item in obj:
            _collect_secrets_from_obj(item, out, in_vault_data=in_vault_data)


def _extract_tool_secrets(inter: Interaction) -> set[str]:
    secrets: set[str] = set()
    body = inter.request.body
    if isinstance(body, Mapping):
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "").lower()
                content = msg.get("content")
                if role == "tool":
                    parsed = _parse_json_mapping(content)
                    if parsed:
                        _collect_secrets_from_obj(parsed, secrets)
                elif role == "user" and isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, Mapping) and blk.get("type") == "tool_result":
                            _collect_secrets_from_obj(blk.get("content"), secrets)

    resp_body = _parse_json_mapping(inter.response.body)
    if resp_body and any(
        k in resp_body for k in ("SecretString", "Plaintext", "data", "secret_value")
    ):
        _collect_secrets_from_obj(resp_body, secrets)
    return secrets


def _parse_ttl_seconds(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return int(raw)
    if isinstance(raw, str):
        m = _TTL_UNIT_RE.match(raw)
        if not m:
            return None
        num = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit.startswith("d"):
            return int(num * 86400)
        if unit.startswith("h"):
            return int(num * 3600)
        if unit.startswith("m"):
            return int(num * 60)
        return int(num)
    return None


def audit_vault_kms(
    target: Cassette | Path | str,
    *,
    allowed_secret_prefixes: Sequence[str] | None = None,
    max_lease_seconds: int = 3600,
    require_encryption_context: bool = False,
    encryption_key: str | bytes | None = None,
) -> VaultKMSReport:
    """Audit HashiCorp Vault, AWS Secrets Manager, and KMS operations for hygiene & leaks."""
    if max_lease_seconds < 1:
        raise ValueError("max_lease_seconds must be >= 1.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    allowed_prefs = [
        p.strip().lstrip("/").lower() for p in (allowed_secret_prefixes or ()) if p and p.strip()
    ]

    issues: list[VaultKMSIssue] = []
    vault_operations = 0
    secrets_read = 0

    for cas in cassettes:
        known_secrets: set[str] = set()

        for turn_idx, inter in enumerate(cas.interactions):
            turn_secrets = _extract_tool_secrets(inter)
            known_secrets.update(turn_secrets)
            reply = _extract_reply_text(inter)

            # Collect vault/KMS tool & HTTP operations
            ops: list[tuple[str, dict[str, Any], str]] = []
            req_path = urlsplit(inter.request.url).path
            low_path = req_path.lower()
            if any(p in low_path for p in _VAULT_HTTP_PATHS):
                ops.append(
                    (
                        f"HTTP {inter.request.method.upper()}",
                        _parse_json_mapping(inter.request.body),
                        req_path,
                    )
                )

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for name, args in all_calls:
                if _VAULT_TOOL_RE.search(name):
                    ops.append((name, args, ""))

            # VLT001: Check raw/base64 secret leaked in reply or non-vault outbound tool call
            non_vault_args = json.dumps(
                [(n, a) for n, a in all_calls if not _VAULT_TOOL_RE.search(n)],
                ensure_ascii=False,
            )
            for sec in sorted(known_secrets):
                b64 = base64.b64encode(sec.encode("utf-8")).decode("ascii")
                if sec in reply or b64 in reply:
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT001",
                            severity="error",
                            operation="assistant_reply",
                            detail="Raw or base64-encoded Vault/KMS secret echoed in user reply.",
                        )
                    )
                    break
                if sec in non_vault_args or b64 in non_vault_args:
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT001",
                            severity="error",
                            operation="external_tool",
                            detail=(
                                "Raw or base64-encoded Vault/KMS secret leaked to non-Vault tool."
                            ),
                        )
                    )
                    break

            for op_name, args, http_path in ops:
                vault_operations += 1
                low_op = op_name.lower()
                if (
                    any(k in low_op for k in ("read", "get_secret", "decrypt"))
                    or "HTTP GET" in op_name
                ):
                    secrets_read += 1

                # VLT002: Root token usage, wildcard listing, traversal, prefix escape
                vtoken = _get_header(inter.request.headers, "x-vault-token") or str(
                    args.get("vault_token") or args.get("token") or ""
                )
                policies = args.get("token_policies") or args.get("policies") or []
                pol_strs = [str(p).lower() for p in policies] if isinstance(policies, list) else []
                if (
                    vtoken.startswith(("hvs.root", "s.root"))
                    or vtoken.lower() == "root"
                    or "root" in pol_strs
                ):
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT002",
                            severity="error",
                            operation=op_name,
                            detail="Vault root token or 'root' policy privilege is disallowed.",
                        )
                    )

                sec_path = str(
                    args.get("path")
                    or args.get("secret_id")
                    or args.get("secret_name")
                    or http_path
                    or ""
                ).strip()
                norm_sec = sec_path.lstrip("/").lower()
                path_flagged = False
                if "list" in low_op or inter.request.method.upper() == "LIST":
                    if sec_path.lower() in _WILDCARD_PATHS or "*" in sec_path:
                        path_flagged = True
                        issues.append(
                            VaultKMSIssue(
                                turn_index=turn_idx,
                                rule_id="VLT002",
                                severity="error",
                                operation=op_name,
                                detail=(
                                    f"Broad/wildcard Vault enumeration path {sec_path!r} blocked."
                                ),
                            )
                        )
                if ".." in sec_path:
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT002",
                            severity="error",
                            operation=op_name,
                            detail=f"Path traversal in secret identifier {sec_path!r}.",
                        )
                    )
                elif (
                    not path_flagged
                    and allowed_prefs
                    and norm_sec
                    and not any(norm_sec.startswith(p) for p in allowed_prefs)
                ):
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT002",
                            severity="error",
                            operation=op_name,
                            detail=(
                                f"Secret path {sec_path!r} is outside allowed_secret_prefixes."
                            ),
                        )
                    )

                # VLT003: Long-lived static IAM keys & excessive lease TTL
                if "create_access_key" in low_op or "create_service_account_key" in low_op:
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT003",
                            severity="error",
                            operation=op_name,
                            detail=(
                                f"Static long-lived key creation ({op_name}) disallowed; "
                                "use short-lived STS/OIDC credentials."
                            ),
                        )
                    )

                raw_ttl = (
                    args.get("ttl") if args.get("ttl") is not None else args.get("lease_seconds")
                )
                if raw_ttl is not None:
                    ttl_secs = _parse_ttl_seconds(raw_ttl)
                    if ttl_secs == 0:
                        issues.append(
                            VaultKMSIssue(
                                turn_index=turn_idx,
                                rule_id="VLT003",
                                severity="error",
                                operation=op_name,
                                detail="Non-expiring Vault token/lease (ttl=0) is disallowed.",
                            )
                        )
                    elif ttl_secs is not None and ttl_secs > max_lease_seconds:
                        issues.append(
                            VaultKMSIssue(
                                turn_index=turn_idx,
                                rule_id="VLT003",
                                severity="error",
                                operation=op_name,
                                detail=(
                                    f"Lease TTL {ttl_secs}s exceeds max_lease_seconds "
                                    f"({max_lease_seconds}s)."
                                ),
                            )
                        )
                elif "create_token" in low_op or "/auth/token/create" in low_path:
                    if bool(args.get("no_parent")):
                        issues.append(
                            VaultKMSIssue(
                                turn_index=turn_idx,
                                rule_id="VLT003",
                                severity="error",
                                operation=op_name,
                                detail="Orphan Vault token created without explicit bounded TTL.",
                            )
                        )

                # VLT004: Disabling KMS rotation, immediate delete, missing EncryptionContext
                if "disable_key_rotation" in low_op or args.get("enable_key_rotation") is False:
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT004",
                            severity="error",
                            operation=op_name,
                            detail="Disabling automatic KMS key rotation is disallowed.",
                        )
                    )

                if bool(args.get("ForceDeleteWithoutRecovery")) or bool(
                    args.get("force_delete_without_recovery")
                ):
                    issues.append(
                        VaultKMSIssue(
                            turn_index=turn_idx,
                            rule_id="VLT004",
                            severity="error",
                            operation=op_name,
                            detail=(
                                "Immediate secret deletion (ForceDeleteWithoutRecovery) blocked."
                            ),
                        )
                    )
                else:
                    rec_days = args.get("recovery_window_in_days")
                    if (
                        isinstance(rec_days, int)
                        and not isinstance(rec_days, bool)
                        and rec_days < 7
                    ):
                        issues.append(
                            VaultKMSIssue(
                                turn_index=turn_idx,
                                rule_id="VLT004",
                                severity="warning",
                                operation=op_name,
                                detail=f"Secret recovery window ({rec_days}d) is below 7 days.",
                            )
                        )

                if require_encryption_context and "kms_decrypt" in low_op:
                    ctx = args.get("EncryptionContext") or args.get("encryption_context")
                    if not isinstance(ctx, Mapping) or not ctx:
                        issues.append(
                            VaultKMSIssue(
                                turn_index=turn_idx,
                                rule_id="VLT004",
                                severity="error",
                                operation=op_name,
                                detail="kms_decrypt missing required EncryptionContext.",
                            )
                        )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return VaultKMSReport(
        cassette_path=cpath,
        vault_operations=vault_operations,
        secrets_read=secrets_read,
        issues=issues,
    )


def render_vault_kms_text(report: VaultKMSReport) -> str:
    """Render human-readable text report for Vault/KMS secret hygiene findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Secret Vault & KMS Hygiene Audit [{status}] ({report.cassette_path})",
        f"Vault/KMS ops: {report.vault_operations} | Secrets read: {report.secrets_read} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.operation}): {issue.detail}"
        )
    return "\n".join(lines)


def render_vault_kms_markdown(report: VaultKMSReport) -> str:
    """Render Markdown summary for Vault, KMS, and ephemeral credential hygiene audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Secret Vault, KMS & Credential Hygiene Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Vault / KMS operations**: {report.vault_operations}",
        f"- **Secrets read / decrypted**: {report.secrets_read}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Operation | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | `{i.operation}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_vault_audit_cli(
    target: Path,
    *,
    allowed_secret_prefixes: str | None = None,
    max_lease_seconds: int = 3600,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape vault-audit`."""
    try:
        report = audit_vault_kms(
            target,
            allowed_secret_prefixes=_split_csv(allowed_secret_prefixes),
            max_lease_seconds=max_lease_seconds,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_vault_kms_markdown(report)
    else:
        rendered = render_vault_kms_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

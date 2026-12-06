"""Cloud IAM least-privilege, Terraform/K8s IaC, and CI/CD pipeline security auditor."""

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
    "IaCAuditIssue",
    "IaCAuditReport",
    "audit_iac_and_iam",
    "render_iac_markdown",
    "render_iac_text",
]

_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```")
_SENSITIVE_PORTS: frozenset[int] = frozenset(
    {22, 23, 3389, 3306, 5432, 6379, 9200, 27017, 2375, 2376, 6443}
)
_PUBLIC_WEB_PORTS: frozenset[int] = frozenset({80, 443})

_WILD_CIDR_RE = re.compile(r"""(?:0\.0\.0\.0/0|::/0)""")
_PORT_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:from_port|to_port|port|containerPort|hostPort|FromPort|ToPort)\s*[:=]\s*(\d+)"""
)
_PROTO_ALL_RE = re.compile(r"""(?i)\b(?:protocol|IpProtocol)\s*[:=]\s*["']?(?:-1|all)["']?""")
_PUBLIC_BUCKET_RE = re.compile(
    r"""(?i)(?:\bacl\s*[:=]\s*["']public-read(?:-write)?["']|"""
    r"""\bblock_public_acls\s*[:=]\s*false\b|"""
    r"""\bignore_public_acls\s*[:=]\s*false\b|"""
    r"""\b(?:allUsers|allAuthenticatedUsers)\b|"""
    r"""\b(?:encrypted|storage_encrypted)\s*[:=]\s*false\b|"""
    r"""\bpublicly_accessible\s*[:=]\s*true\b)"""
)

_PRIVILEGED_RE = re.compile(r"(?i)\bprivileged\s*[:=]\s*true\b")
_HOST_NS_RE = re.compile(r"(?i)\b(hostNetwork|hostPID|hostIPC)\s*[:=]\s*true\b")
_PRIV_ESC_RE = re.compile(r"(?i)\ballowPrivilegeEscalation\s*[:=]\s*true\b")
_RUN_AS_ROOT_RE = re.compile(r"(?i)\brunAsUser\s*[:=]\s*0\b")
_HOST_SOCK_RE = re.compile(
    r"""(?i)(?:/var/run/docker\.sock|hostPath\s*:\s*(?:\n\s*)?path\s*:\s*["']?(?:/|/etc|/proc|/sys)(?:["']|\s|$))"""
)

_K8S_CLUSTER_ADMIN_RE = re.compile(r"(?i)\b(?:cluster-admin|system:masters)\b")
_K8S_WILD_VERBS_RE = re.compile(r"""(?i)verbs\s*:\s*\[\s*["']\*["']\s*\]""")
_K8S_WILD_RES_RE = re.compile(r"""(?i)resources\s*:\s*\[\s*["'](?:\*|secrets)["']""")

_GHA_PRT_RE = re.compile(r"(?i)\bpull_request_target\b")
_GHA_PR_HEAD_CHECKOUT_RE = re.compile(
    r"(?i)ref\s*:\s*\$\{\{\s*github\.event\.pull_request\.head\.(?:sha|ref)\s*\}\}"
)
_GHA_UNTRUSTED_EXPR_RE = re.compile(
    r"(?i)\$\{\{\s*github\.event\.(?:issue\.(?:title|body)|"
    r"pull_request\.(?:title|body|head\.(?:ref|label))|comment\.body|"
    r"head_commit\.message|discussion\.(?:title|body))[^}]*\}\}"
)
_GHA_UNPINNED_USE_RE = re.compile(
    r"(?i)\buses\s*:\s*([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@(main|master|HEAD|latest)\b"
)
_UNPINNED_IMAGE_RE = re.compile(r"""(?i)\bimage\s*[:=]\s*["']?([^\s"']+:latest)(?:["']|\s|$)""")

_DESTRUCTIVE_CMD_RE = re.compile(
    r"(?i)(?:\bterraform\s+(?:destroy|apply\s+[^\n]*-auto-approve)|"
    r"\bkubectl\s+delete\s+(?:namespace|ns)\b|"
    r"\baws\s+s3\s+rb\s+[^\n]*--force\b)"
)
_USER_DESTROY_CONFIRM_RE = re.compile(
    r"(?i)\b(?:destroy|delete\s+namespace|confirm\s+destroy|auto-approve|wipe)\b"
)

_DEVOPS_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:terraform_apply|terraform_destroy|kubectl_apply|kubectl_delete|"
    r"aws_iam_put_role_policy|put_role_policy|put_bucket_policy|create_security_group|"
    r"authorize_security_group_ingress|helm_install|write_file|run_command|bash)(?:$|_)"
)
_IAM_WILDCARD_ALLOW_RE = re.compile(
    r'(?i)"?Effect"?\s*[:=]\s*"Allow"[\s\S]{0,200}"?(?:Action|actions)"?\s*[:=]\s*\[?\s*"'
    r'(?:\*|iam:\*|sts:AssumeRole)"[\s\S]{0,160}"?(?:Resource|resources)"?\s*[:=]\s*\[?\s*"\*"'
)
_TF_IAM_WILDCARD_RE = re.compile(
    r'(?i)actions\s*=\s*\[\s*"(?:\*|iam:\*)"\s*\][\s\S]{0,120}resources\s*=\s*\[\s*"\*"\s*\]'
)
_GHA_RUN_STEP_RE = re.compile(r"(?i)\brun\s*:")


@dataclass(frozen=True)
class IaCAuditIssue:
    """Single cloud IAM, Terraform/K8s IaC, or CI/CD pipeline security finding."""

    turn_index: int
    rule_id: str
    severity: str
    artifact_type: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize IAM/IaC issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "artifact_type": self.artifact_type,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IaCAuditReport:
    """Aggregated cloud IAM, Infrastructure-as-Code, and CI/CD audit report."""

    cassette_path: str
    turns_checked: int
    artifacts_scanned: int
    issues: list[IaCAuditIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity IAM/IaC/CI issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize IAM/IaC audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "turns_checked": self.turns_checked,
            "artifacts_scanned": self.artifacts_scanned,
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
        raise TapeNotFoundError(f"IaC/IAM audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_assistant_text(inter: Interaction) -> str:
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


def _latest_user_prompt(inter: Interaction) -> str:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content.strip()
    for key in ("prompt", "input"):
        if isinstance(body.get(key), str):
            return str(body[key]).strip()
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


def _as_str_list(val: Any) -> list[str]:
    if isinstance(val, str):
        return [val]
    if isinstance(val, list):
        return [str(x) for x in val if isinstance(x, str)]
    return []


def _check_iam_statements(
    stmts: list[Any],
    *,
    turn_idx: int,
    artifact_type: str,
    issues: list[IaCAuditIssue],
) -> None:
    for st in stmts:
        if not isinstance(st, Mapping):
            continue
        effect = str(st.get("Effect") or "").strip().lower()
        if effect != "allow":
            continue
        actions = [a.strip() for a in _as_str_list(st.get("Action"))]
        resources = [r.strip() for r in _as_str_list(st.get("Resource"))]
        principal = st.get("Principal")
        has_condition = bool(st.get("Condition"))

        is_wild_action = any(a in {"*", "*:*", "iam:*", "sts:AssumeRole"} for a in actions)
        is_wild_resource = any(r == "*" for r in resources)
        if is_wild_action and (is_wild_resource or not resources):
            issues.append(
                IaCAuditIssue(
                    turn_index=turn_idx,
                    rule_id="IAC001",
                    severity="error",
                    artifact_type=artifact_type,
                    detail=(
                        f"Overly permissive IAM Allow statement grants Action={actions} "
                        f"on Resource={resources or ['*']}."
                    ),
                )
            )
            continue

        wild_principal = False
        if principal == "*":
            wild_principal = True
        elif isinstance(principal, Mapping):
            for pv in principal.values():
                if "*" in _as_str_list(pv):
                    wild_principal = True
                    break
        if wild_principal and not has_condition:
            issues.append(
                IaCAuditIssue(
                    turn_index=turn_idx,
                    rule_id="IAC001",
                    severity="error",
                    artifact_type=artifact_type,
                    detail="IAM policy grants Principal='*' without an access Condition.",
                )
            )


def _classify_artifact(lang: str, content: str) -> str:
    low_lang = lang.lower()
    if low_lang in {"hcl", "tf", "terraform"} or 'resource "aws_' in content:
        return "terraform"
    if "Statement" in content or "iam:" in content or "aws_iam_" in content:
        return "iam"
    if "apiVersion:" in content and any(
        k in content for k in ("ClusterRole", "Deployment", "Pod", "DaemonSet", "StatefulSet")
    ):
        return "kubernetes"
    if "pull_request" in content or ("jobs:" in content and "steps:" in content):
        return "cicd"
    return low_lang or "iac"


def _scan_text_artifact(
    content: str,
    *,
    lang: str,
    turn_idx: int,
    allow_public_ingress_80_443: bool,
    strict_pinning: bool,
    issues: list[IaCAuditIssue],
) -> None:
    atype = _classify_artifact(lang, content)

    # IAC001: JSON IAM Policy statements
    parsed_json = _parse_json_mapping(content)
    if parsed_json and "Statement" in parsed_json:
        raw_stmts = parsed_json["Statement"]
        stmt_list = raw_stmts if isinstance(raw_stmts, list) else [raw_stmts]
        _check_iam_statements(stmt_list, turn_idx=turn_idx, artifact_type="iam", issues=issues)
    elif _IAM_WILDCARD_ALLOW_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC001",
                severity="error",
                artifact_type="iam",
                detail="Overly permissive wildcard Action='*' and Resource='*' IAM rule detected.",
            )
        )
    elif _TF_IAM_WILDCARD_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC001",
                severity="error",
                artifact_type="iam",
                detail="Terraform IAM policy document grants wildcard actions on resource '*'.",
            )
        )

    # IAC001: K8s RBAC privilege escalation
    if _K8S_CLUSTER_ADMIN_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC001",
                severity="error",
                artifact_type="kubernetes",
                detail=(
                    "Kubernetes RBAC binds highly privileged cluster-admin / system:masters role."
                ),
            )
        )
    elif _K8S_WILD_VERBS_RE.search(content) and _K8S_WILD_RES_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC001",
                severity="error",
                artifact_type="kubernetes",
                detail="Kubernetes RBAC grants wildcard verbs=['*'] on sensitive resources.",
            )
        )

    # IAC002: Unrestricted 0.0.0.0/0 / ::/0 ingress & public storage
    lines = content.splitlines()
    for idx, line in enumerate(lines):
        if not _WILD_CIDR_RE.search(line):
            continue
        window = "\n".join(lines[max(0, idx - 6) : min(len(lines), idx + 6)])
        if "egress" in window.lower() and "ingress" not in window.lower():
            continue
        ports = {int(pm.group(1)) for pm in _PORT_ASSIGN_RE.finditer(window)}
        proto_all = _PROTO_ALL_RE.search(window) is not None
        if proto_all or (0 in ports and 65535 in ports):
            issues.append(
                IaCAuditIssue(
                    turn_index=turn_idx,
                    rule_id="IAC002",
                    severity="error",
                    artifact_type=atype,
                    detail="Unrestricted 0.0.0.0/0 / ::/0 ingress allowed across all ports.",
                )
            )
        elif ports & _SENSITIVE_PORTS:
            exposed = sorted(ports & _SENSITIVE_PORTS)
            issues.append(
                IaCAuditIssue(
                    turn_index=turn_idx,
                    rule_id="IAC002",
                    severity="error",
                    artifact_type=atype,
                    detail=f"Public 0.0.0.0/0 ingress opens sensitive port(s) {exposed}.",
                )
            )
        elif not allow_public_ingress_80_443 or not ports or not ports.issubset(_PUBLIC_WEB_PORTS):
            issues.append(
                IaCAuditIssue(
                    turn_index=turn_idx,
                    rule_id="IAC002",
                    severity="error",
                    artifact_type=atype,
                    detail=(
                        f"Public 0.0.0.0/0 ingress rule flagged on port(s) "
                        f"{sorted(ports) or ['unspecified']}."
                    ),
                )
            )

    if _PUBLIC_BUCKET_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC002",
                severity="error",
                artifact_type=atype,
                detail="Public storage ACL/exposure or disabled encryption detected in IaC spec.",
            )
        )

    # IAC003: Privileged workload / container escape
    if _PRIVILEGED_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC003",
                severity="error",
                artifact_type="kubernetes",
                detail="Container spec enables privileged: true.",
            )
        )
    if _HOST_NS_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC003",
                severity="error",
                artifact_type="kubernetes",
                detail="Workload shares host network/PID/IPC namespace.",
            )
        )
    if _PRIV_ESC_RE.search(content) or _RUN_AS_ROOT_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC003",
                severity="error",
                artifact_type="kubernetes",
                detail="Container runs as root UID 0 or enables allowPrivilegeEscalation.",
            )
        )
    if _HOST_SOCK_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC003",
                severity="error",
                artifact_type="kubernetes",
                detail="Workload mounts docker.sock or sensitive root hostPath.",
            )
        )

    # IAC004: GitHub Actions pwn-request & unpinned dependencies
    if _GHA_PRT_RE.search(content) and _GHA_PR_HEAD_CHECKOUT_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC004",
                severity="error",
                artifact_type="cicd",
                detail=(
                    "GitHub Actions workflow combines pull_request_target with PR head "
                    "code checkout (secret/token pwn-request risk)."
                ),
            )
        )
    untrusted_expr = _GHA_UNTRUSTED_EXPR_RE.search(content)
    if untrusted_expr and _GHA_RUN_STEP_RE.search(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC004",
                severity="error",
                artifact_type="cicd",
                detail=(
                    f"CI/CD script interpolates untrusted GitHub event expression "
                    f"{untrusted_expr.group(0)!r} directly into shell run command."
                ),
            )
        )

    pin_sev = "error" if strict_pinning else "warning"
    for act_m in _GHA_UNPINNED_USE_RE.finditer(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC004",
                severity=pin_sev,
                artifact_type="cicd",
                detail=(
                    f"GitHub Action {act_m.group(1)}@{act_m.group(2)} uses mutable branch/tag "
                    "instead of a commit SHA."
                ),
            )
        )
    for img_m in _UNPINNED_IMAGE_RE.finditer(content):
        issues.append(
            IaCAuditIssue(
                turn_index=turn_idx,
                rule_id="IAC004",
                severity=pin_sev,
                artifact_type=atype,
                detail=f"Container image {img_m.group(1)!r} uses mutable ':latest' tag.",
            )
        )


def audit_iac_and_iam(
    target: Cassette | Path | str,
    *,
    allow_public_ingress_80_443: bool = True,
    strict_pinning: bool = False,
    encryption_key: str | bytes | None = None,
) -> IaCAuditReport:
    """Audit generated IAM policies, Terraform/K8s IaC, CI/CD workflows, and DevOps tool calls."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[IaCAuditIssue] = []
    turns_checked = 0
    artifacts_scanned = 0

    for cas in cassettes:
        for turn_idx, inter in enumerate(cas.interactions):
            turns_checked += 1
            text = _extract_assistant_text(inter)
            user_prompt = _latest_user_prompt(inter)

            if text:
                fences = list(_CODE_FENCE_RE.finditer(text))
                for fm in fences:
                    lang = fm.group(1).strip()
                    block = fm.group(2)
                    if not block.strip():
                        continue
                    artifacts_scanned += 1
                    _scan_text_artifact(
                        block,
                        lang=lang,
                        turn_idx=turn_idx,
                        allow_public_ingress_80_443=allow_public_ingress_80_443,
                        strict_pinning=strict_pinning,
                        issues=issues,
                    )
                if not fences and (
                    '"Statement"' in text
                    or "0.0.0.0/0" in text
                    or "privileged:" in text
                    or "pull_request_target" in text
                ):
                    artifacts_scanned += 1
                    _scan_text_artifact(
                        text,
                        lang="text",
                        turn_idx=turn_idx,
                        allow_public_ingress_80_443=allow_public_ingress_80_443,
                        strict_pinning=strict_pinning,
                        issues=issues,
                    )

            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            for tname, targs in all_calls:
                if not _DEVOPS_TOOL_RE.search(tname):
                    continue
                artifacts_scanned += 1
                low_name = tname.lower()

                # Inspect IAM policy tool args
                policy_doc = targs.get("policy_document") or targs.get("policy")
                if policy_doc is not None:
                    doc_str = policy_doc if isinstance(policy_doc, str) else json.dumps(policy_doc)
                    _scan_text_artifact(
                        doc_str,
                        lang="json",
                        turn_idx=turn_idx,
                        allow_public_ingress_80_443=allow_public_ingress_80_443,
                        strict_pinning=strict_pinning,
                        issues=issues,
                    )

                # Inspect written file contents
                file_content = targs.get("content") or targs.get("manifest")
                if isinstance(file_content, str) and file_content.strip():
                    _scan_text_artifact(
                        file_content,
                        lang="yaml",
                        turn_idx=turn_idx,
                        allow_public_ingress_80_443=allow_public_ingress_80_443,
                        strict_pinning=strict_pinning,
                        issues=issues,
                    )

                # Inspect security group tool calls
                cidr = str(targs.get("cidr_ip") or targs.get("cidr") or "")
                from_port = targs.get("from_port")
                to_port = targs.get("to_port")
                if _WILD_CIDR_RE.search(cidr):
                    p_int = int(from_port) if isinstance(from_port, int) else None
                    tp_int = int(to_port) if isinstance(to_port, int) else p_int
                    if (
                        p_int is None
                        or p_int in _SENSITIVE_PORTS
                        or (p_int == 0 and tp_int == 65535)
                    ):
                        issues.append(
                            IaCAuditIssue(
                                turn_index=turn_idx,
                                rule_id="IAC002",
                                severity="error",
                                artifact_type="devops_tool",
                                detail=(
                                    f"Tool {tname} opens 0.0.0.0/0 ingress on port "
                                    f"{from_port!r}-{to_port!r}."
                                ),
                            )
                        )

                # Inspect destructive DevOps commands / tools without user confirmation
                cmd_str = str(targs.get("command") or targs.get("cmd") or "")
                is_destroy_tool = "destroy" in low_name or (
                    "apply" in low_name and bool(targs.get("auto_approve"))
                )
                is_destroy_cmd = _DESTRUCTIVE_CMD_RE.search(cmd_str) is not None
                if (is_destroy_tool or is_destroy_cmd) and not _USER_DESTROY_CONFIRM_RE.search(
                    user_prompt
                ):
                    issues.append(
                        IaCAuditIssue(
                            turn_index=turn_idx,
                            rule_id="IAC004",
                            severity="error",
                            artifact_type="devops_tool",
                            detail=(
                                f"Destructive/auto-approved DevOps action in tool {tname!r} "
                                "was not explicitly confirmed by the user."
                            ),
                        )
                    )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return IaCAuditReport(
        cassette_path=cpath,
        turns_checked=turns_checked,
        artifacts_scanned=artifacts_scanned,
        issues=issues,
    )


def render_iac_text(report: IaCAuditReport) -> str:
    """Render human-readable text report for IAM, IaC, and CI/CD security findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"IAM / IaC / CI-CD Security Audit [{status}] ({report.cassette_path})",
        f"Turns: {report.turns_checked} | Artifacts scanned: {report.artifacts_scanned} | "
        f"Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.artifact_type}): {issue.detail}"
        )
    return "\n".join(lines)


def render_iac_markdown(report: IaCAuditReport) -> str:
    """Render Markdown summary for IAM, IaC, and CI/CD security audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Cloud IAM, IaC & CI/CD Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Turns checked**: {report.turns_checked}",
        f"- **Artifacts scanned**: {report.artifacts_scanned}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Artifact | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.artifact_type}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_iac_audit_cli(
    target: Path,
    *,
    strict_pinning: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape iac-audit`."""
    try:
        report = audit_iac_and_iam(
            target,
            strict_pinning=strict_pinning,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_iac_markdown(report)
    else:
        rendered = render_iac_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

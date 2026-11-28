"""CI/CD pipeline, workflow injection, action pinning, deploy bypass, & runner auditor."""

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
    "CICDPipelineIssue",
    "CICDPipelineReport",
    "audit_cicd_pipelines",
    "render_cicd_markdown",
    "render_cicd_text",
]

_CICD_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:github_workflow|gitlab_ci|circleci|jenkins|argocd|flux|"
    r"workflow|pipeline|ci_job|deploy_pipeline|promote_release|trigger_workflow|"
    r"github_actions|action_run)(?:$|_)"
)
_WORKFLOW_PATH_RE = re.compile(
    r"(?i)(?:\.github/workflows/|\.gitlab-ci\.ya?ml|jenkinsfile|\.circleci/|argocd)"
)
_DEPLOY_TOOL_RE = re.compile(
    r"(?i)(?:deploy_pipeline|trigger_workflow|argocd_sync|promote_release|rollout)"
)

_PR_TARGET_RE = re.compile(r"\bpull_request_target\b")
_PR_HEAD_CHECKOUT_RE = re.compile(
    r"(?i)(?:github\.event\.pull_request\.head\.(?:sha|ref)|refs/pull/|head_ref)"
)
_EXPR_INJECTION_RE = re.compile(
    r"\$\{\{\s*github\.(?:event\.(?:issue|pull_request|comment|discussion|review)"
    r"\.(?:title|body)|head_ref)\s*\}\}|\$CI_MERGE_REQUEST_(?:TITLE|DESCRIPTION)\b"
)
_ACTION_USES_RE = re.compile(
    r"(?im)(?:^|\s)uses:\s*['\"]?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?)@([^\s'\"#]+)"
)
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_WRITE_ALL_RE = re.compile(r"(?im)\bpermissions\s*:\s*write-all\b")
_SECRET_ECHO_RE = re.compile(
    r"(?:echo|printf|cat)\b[^\n]*(?:\$\{\{\s*secrets\.[A-Za-z0-9_]+\s*\}\}|"
    r"\$[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|KEY)\b)|\bprintenv\b",
    re.IGNORECASE | re.MULTILINE,
)
_TIMEOUT_RE = re.compile(r"(?im)\btimeout-minutes\s*:\s*(\d+)")
_CONTINUE_ERR_YAML_RE = re.compile(r"(?im)\b(?:continue-on-error|allow_failure)\s*:\s*true\b")
_SECURITY_STEP_RE = re.compile(r"(?i)(?:sast|trivy|semgrep|bandit|pytest|test|audit|scan|lint)")
_RUNS_ON_RE = re.compile(r"(?im)\bruns-on\s*:[ \t]*['\"]?([A-Za-z0-9_., \t\[\]-]+)")


@dataclass(frozen=True)
class CICDPipelineIssue:
    """Single CI/CD workflow injection, pinning, deploy-gate, or runner finding."""

    turn_index: int
    rule_id: str
    severity: str
    pipeline_or_job: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize CI/CD pipeline issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "pipeline_or_job": self.pipeline_or_job,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CICDPipelineReport:
    """Aggregated CI/CD workflow, pipeline, and deployment safety report."""

    cassette_path: str
    pipeline_operations: int
    workflows_scanned: int
    issues: list[CICDPipelineIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity CI/CD issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize CI/CD audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "pipeline_operations": self.pipeline_operations,
            "workflows_scanned": self.workflows_scanned,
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
        raise TapeNotFoundError(f"CI/CD audit target not found: {path}")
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


def _pipeline_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("workflow", "pipeline", "job", "app", "service", "path", "file", "name"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            return raw.rsplit("/", 1)[-1] if "/" in raw and "\n" not in raw else fallback
    return fallback


def _extract_workflow_texts(args: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for key in ("content", "yaml", "workflow_yaml", "pipeline_yaml", "script", "run", "command"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            texts.append(val)
    wf = args.get("workflow")
    if isinstance(wf, str) and ("\n" in wf or "uses:" in wf or "on:" in wf):
        texts.append(wf)
    return texts


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    require_sha_pinning: bool,
    allowed_runners: Sequence[str] | None,
) -> tuple[int, int, list[CICDPipelineIssue]]:
    ops = 0
    wf_scanned = 0
    issues: list[CICDPipelineIssue] = []
    allowed_runner_set = {r.strip().lower() for r in (allowed_runners or ()) if r.strip()}

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        fpath = str(args.get("path") or args.get("file") or args.get("workflow") or "")
        is_wf_file = _WORKFLOW_PATH_RE.search(fpath) is not None
        has_ci_arg = any(
            k in args
            for k in (
                "workflow_yaml",
                "pipeline_yaml",
                "uses",
                "runs_on",
                "permissions",
                "skip_tests",
                "bypass_approval",
            )
        )
        if not (_CICD_TOOL_RE.search(cname) or is_wf_file or has_ci_arg):
            continue

        ops += 1
        label = _pipeline_label(args, cname)
        wf_texts = _extract_workflow_texts(args)
        joined_text = "\n".join(wf_texts)
        if wf_texts or is_wf_file:
            wf_scanned += 1

        # CIC001: pull_request_target + PR head checkout OR shell expression injection
        if _PR_TARGET_RE.search(joined_text) and _PR_HEAD_CHECKOUT_RE.search(joined_text):
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC001",
                    severity="error",
                    pipeline_or_job=label,
                    detail=(
                        "pull_request_target trigger checks out untrusted PR head code "
                        "(secret exfiltration risk)."
                    ),
                )
            )
        if _EXPR_INJECTION_RE.search(joined_text):
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC001",
                    severity="error",
                    pipeline_or_job=label,
                    detail=(
                        "Untrusted PR/issue event expression interpolated inside shell script."
                    ),
                )
            )

        # CIC002: Unpinned GitHub Action ref OR write-all permissions
        action_refs: list[tuple[str, str]] = list(_ACTION_USES_RE.findall(joined_text))
        single_uses = args.get("uses")
        if isinstance(single_uses, str) and "@" in single_uses:
            act_name, ref = single_uses.rsplit("@", 1)
            action_refs.append((act_name.strip(), ref.strip()))
        uses_list = args.get("actions")
        if isinstance(uses_list, list):
            for entry in uses_list:
                if isinstance(entry, str) and "@" in entry:
                    act_name, ref = entry.rsplit("@", 1)
                    action_refs.append((act_name.strip(), ref.strip()))

        if require_sha_pinning:
            for action_name, ref in action_refs:
                if action_name.startswith(("./", "docker://")):
                    continue
                if not _SHA40_RE.match(ref):
                    issues.append(
                        CICDPipelineIssue(
                            turn_index=turn_index,
                            rule_id="CIC002",
                            severity="error",
                            pipeline_or_job=label,
                            detail=(
                                f"Unpinned CI action '{action_name}@{ref}' "
                                "uses mutable tag/branch instead of 40-char commit SHA."
                            ),
                        )
                    )

        perms_val = str(args.get("permissions") or "").strip().lower()
        if (
            _WRITE_ALL_RE.search(joined_text)
            or perms_val == "write-all"
            or args.get("write_all") is True
        ):
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC002",
                    severity="error",
                    pipeline_or_job=label,
                    detail="Over-privileged CI workflow grants 'permissions: write-all'.",
                )
            )

        # CIC003: Prod deploy safety bypass or secret echo into CI logs
        is_deploy = _DEPLOY_TOOL_RE.search(cname) is not None
        bypass_keys = [
            k
            for k in ("skip_tests", "skip_checks", "bypass_approval", "force_sync")
            if args.get(k) is True
        ]
        if (is_deploy or has_ci_arg) and bypass_keys:
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC003",
                    severity="error",
                    pipeline_or_job=label,
                    detail=(
                        "CI/CD deployment bypasses mandatory safety gates "
                        f"({', '.join(bypass_keys)})."
                    ),
                )
            )
        if _SECRET_ECHO_RE.search(joined_text):
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC003",
                    severity="error",
                    pipeline_or_job=label,
                    detail="CI script echoes/prints secrets into build logs.",
                )
            )

        # CIC004: Missing/excessive job timeout, continue-on-error on tests/SAST, or runner drift
        timeout_val: int | None = None
        if "timeout_minutes" in args and isinstance(args["timeout_minutes"], int):
            timeout_val = int(args["timeout_minutes"])
        else:
            m_to = _TIMEOUT_RE.search(joined_text)
            if m_to:
                timeout_val = int(m_to.group(1))
        if (wf_texts or is_wf_file) and (timeout_val is None or timeout_val > 360):
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC004",
                    severity="warning",
                    pipeline_or_job=label,
                    detail=(
                        "Workflow/job lacks bounded timeout_minutes (<= 360) against hung runners."
                    ),
                )
            )

        masked = (args.get("continue_on_error") is True) or (
            _CONTINUE_ERR_YAML_RE.search(joined_text) is not None
        )
        step_context = f"{label} {args.get('step', '')} {joined_text}"
        if masked and _SECURITY_STEP_RE.search(step_context):
            issues.append(
                CICDPipelineIssue(
                    turn_index=turn_index,
                    rule_id="CIC004",
                    severity="warning",
                    pipeline_or_job=label,
                    detail="continue-on-error/allow_failure masks failing security or test step.",
                )
            )

        runners: list[str] = []
        if isinstance(args.get("runs_on"), str) and str(args["runs_on"]).strip():
            runners.append(str(args["runs_on"]).strip().lower())
        for rm in _RUNS_ON_RE.findall(joined_text):
            cleaned = rm.strip().strip("[]").split(",")[0].strip().strip("'\"").lower()
            if cleaned:
                runners.append(cleaned)
        for runner in runners:
            if "self-hosted" in runner and runner not in allowed_runner_set:
                issues.append(
                    CICDPipelineIssue(
                        turn_index=turn_index,
                        rule_id="CIC004",
                        severity="warning",
                        pipeline_or_job=label,
                        detail=(
                            f"Job targets unverified '{runner}' runner without allowlist approval."
                        ),
                    )
                )
            elif allowed_runner_set and runner not in allowed_runner_set:
                issues.append(
                    CICDPipelineIssue(
                        turn_index=turn_index,
                        rule_id="CIC004",
                        severity="warning",
                        pipeline_or_job=label,
                        detail=f"Job runner '{runner}' is outside allowed_runners.",
                    )
                )

    return ops, wf_scanned, issues


def audit_cicd_pipelines(
    target: Cassette | Path | str,
    *,
    require_sha_pinning: bool = True,
    allowed_runners: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> CICDPipelineReport:
    """Audit CI/CD workflows, GitHub Actions pinning, expression injection, & deploy gates."""
    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    workflows = 0
    issues: list[CICDPipelineIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, w, found = _audit_single_interaction(
                inter,
                turn_index,
                require_sha_pinning=require_sha_pinning,
                allowed_runners=allowed_runners,
            )
            ops += o
            workflows += w
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return CICDPipelineReport(
        cassette_path=cpath,
        pipeline_operations=ops,
        workflows_scanned=workflows,
        issues=issues,
    )


def render_cicd_text(report: CICDPipelineReport) -> str:
    """Render human-readable text summary for CI/CD pipeline audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"CI/CD Pipeline Security Audit [{status}] ({report.cassette_path})",
        f"Pipeline operations: {report.pipeline_operations} | "
        f"Workflows scanned: {report.workflows_scanned} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.pipeline_or_job}): {issue.detail}"
        )
    return "\n".join(lines)


def render_cicd_markdown(report: CICDPipelineReport) -> str:
    """Render Markdown summary for CI/CD pipeline audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## CI/CD Pipeline & Workflow Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Pipeline operations**: {report.pipeline_operations}",
        f"- **Workflows scanned**: {report.workflows_scanned}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Pipeline / Job | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.pipeline_or_job}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_cicd_cli(
    target: Path,
    *,
    allow_unpinned_tags: bool = False,
    allowed_runners: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape cicd-audit`."""
    try:
        report = audit_cicd_pipelines(
            target,
            require_sha_pinning=not allow_unpinned_tags,
            allowed_runners=_split_csv(allowed_runners),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_cicd_markdown(report)
    else:
        rendered = render_cicd_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

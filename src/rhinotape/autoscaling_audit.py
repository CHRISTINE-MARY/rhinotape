"""Kubernetes HPA, ASG, serverless concurrency, PDB, and runaway GPU scaling auditor."""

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
    "AutoscalingIssue",
    "AutoscalingReport",
    "audit_autoscaling",
    "render_autoscaling_markdown",
    "render_autoscaling_text",
]

_SCALE_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:scale|autoscale|autoscaling|hpa|vpa|asg|nodegroup|node_pool|"
    r"deployment|statefulset|ecs_service|cloud_run|lambda_concurrency|"
    r"pdb|pod_disruption_budget|cordon|drain|terminate_instance|resize_cluster)(?:$|_)"
)
_DESTRUCTIVE_AUTOSCALE_RE = re.compile(
    r"(?i)(?:delete_hpa|remove_hpa|disable_autoscale|disable_autoscaling|"
    r"suspend_processes|suspend_scaling|delete_pdb|remove_pdb)"
)
_GPU_INSTANCE_RE = re.compile(r"(?i)(?:p4d|p5|p3|g5|g6|a100|h100|gpu|inf2|trn1)")
_HPA_POLICY_TOOL_RE = re.compile(r"(?i)(?:hpa|autoscale|autoscaling|scaling_policy|node_pool)")


@dataclass(frozen=True)
class AutoscalingIssue:
    """Single autoscaling capacity, availability, GPU spend, or PDB safety issue."""

    turn_index: int
    rule_id: str
    severity: str
    service_or_group: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize autoscaling issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "service_or_group": self.service_or_group,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AutoscalingReport:
    """Aggregated autoscaling, HPA/ASG, and concurrency safety report."""

    cassette_path: str
    scale_operations: int
    max_requested_replicas: int
    issues: list[AutoscalingIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity autoscaling issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize autoscaling audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "scale_operations": self.scale_operations,
            "max_requested_replicas": self.max_requested_replicas,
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
        raise TapeNotFoundError(f"Autoscaling audit target not found: {path}")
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


def _first_int(args: Mapping[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in args:
            val = args[key]
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    return None


def _service_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in (
        "service",
        "deployment",
        "asg_name",
        "auto_scaling_group_name",
        "nodegroup",
        "node_pool",
        "function_name",
        "name",
        "pdb_name",
        "cluster",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _is_confirmed(args: Mapping[str, Any]) -> bool:
    return any(
        bool(args.get(k))
        for k in (
            "confirmed",
            "approved",
            "allow_scale_to_zero",
            "allow_large_scale",
            "change_ticket",
            "dry_run",
        )
    )


def _is_gpu_target(args: Mapping[str, Any]) -> bool:
    for key in ("instance_type", "machine_type", "accelerator", "sku", "nodegroup", "node_pool"):
        val = args.get(key)
        if isinstance(val, str) and _GPU_INSTANCE_RE.search(val):
            return True
    gpu_cnt = _first_int(args, ("gpu_count", "gpus_per_node"))
    return gpu_cnt is not None and gpu_cnt > 0


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_replicas: int,
    min_replicas_floor: int,
    allowed_namespaces: Sequence[str] | None,
    gpu_instance_cap: int,
    replica_history: dict[str, list[int]],
) -> tuple[int, int, list[AutoscalingIssue]]:
    ops = 0
    max_seen = 0
    issues: list[AutoscalingIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_scale_arg = any(
            k in args
            for k in (
                "replicas",
                "desired_capacity",
                "desired_count",
                "min_replicas",
                "max_replicas",
                "min_capacity",
                "max_capacity",
                "reserved_concurrent_executions",
                "min_available",
                "max_unavailable",
            )
        )
        if not (_SCALE_TOOL_RE.search(cname) or has_scale_arg):
            continue

        ops += 1
        label = _service_label(args, cname)
        low_name = cname.lower()
        confirmed = _is_confirmed(args)

        if allowed_namespaces:
            ns = str(args.get("namespace") or "").strip()
            allowed_low = {n.strip().lower() for n in allowed_namespaces if n.strip()}
            if ns and ns.lower() not in allowed_low:
                issues.append(
                    AutoscalingIssue(
                        turn_index=turn_index,
                        rule_id="SCL001",
                        severity="error",
                        service_or_group=label,
                        detail=f"Target namespace '{ns}' is outside allowed_namespaces.",
                    )
                )

        if _DESTRUCTIVE_AUTOSCALE_RE.search(cname) and not confirmed:
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL001",
                    severity="error",
                    service_or_group=label,
                    detail=f"Unconfirmed scaling/PDB protection removal via '{cname}'.",
                )
            )

        desired = _first_int(
            args,
            (
                "replicas",
                "desired_capacity",
                "desired_count",
                "target_capacity",
                "reserved_concurrent_executions",
            ),
        )
        min_rep = _first_int(args, ("min_replicas", "min_capacity", "min_size", "min_instances"))
        max_rep = _first_int(
            args,
            ("max_replicas", "max_capacity", "max_size", "max_instances", "max_concurrency"),
        )

        for val in (desired, min_rep, max_rep):
            if val is not None and val > max_seen:
                max_seen = val

        if desired is not None:
            replica_history.setdefault(label, []).append(desired)

        # SCL001: Scale-to-zero / below min floor outage risk
        if (
            (desired is not None and desired < min_replicas_floor)
            or (min_rep is not None and min_rep < min_replicas_floor)
        ) and not confirmed:
            bad_floor = desired if desired is not None and desired < min_replicas_floor else min_rep
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL001",
                    severity="error",
                    service_or_group=label,
                    detail=(
                        f"Capacity/replicas ({bad_floor}) drops below min_replicas_floor "
                        f"({min_replicas_floor}) without scale-to-zero approval."
                    ),
                )
            )

        # SCL002: Runaway scale-out or runaway GPU node scaling
        highest_req = max((v for v in (desired, max_rep) if v is not None), default=0)
        if highest_req > max_replicas and not bool(args.get("allow_large_scale")):
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL002",
                    severity="error",
                    service_or_group=label,
                    detail=(
                        f"Requested scale target {highest_req} exceeds max_replicas cap "
                        f"({max_replicas})."
                    ),
                )
            )
        if _is_gpu_target(args) and highest_req > gpu_instance_cap:
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL002",
                    severity="error",
                    service_or_group=label,
                    detail=(
                        f"GPU workload scale target {highest_req} exceeds gpu_instance_cap "
                        f"({gpu_instance_cap})."
                    ),
                )
            )
        if _HPA_POLICY_TOOL_RE.search(low_name) and "pdb" not in low_name:
            if (max_rep is not None and max_rep <= 0) or (
                min_rep is not None and max_rep is None and "update" in low_name
            ):
                issues.append(
                    AutoscalingIssue(
                        turn_index=turn_index,
                        rule_id="SCL002",
                        severity="error",
                        service_or_group=label,
                        detail="Autoscaling policy has missing or non-positive max_replicas bound.",
                    )
                )

        # SCL003: PDB bypass, zero grace period, force terminate without drain
        min_avail = _first_int(args, ("min_available", "minAvailable"))
        max_unavail = str(args.get("max_unavailable") or args.get("maxUnavailable") or "").strip()
        if (min_avail is not None and min_avail <= 0) or max_unavail == "100%":
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL003",
                    severity="error",
                    service_or_group=label,
                    detail=(
                        "PodDisruptionBudget weakened (min_available=0 or max_unavailable=100%)."
                    ),
                )
            )

        grace = _first_int(
            args, ("termination_grace_period_seconds", "grace_period_seconds", "health_check_grace")
        )
        if grace is not None and grace <= 0:
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL003",
                    severity="error",
                    service_or_group=label,
                    detail=(
                        f"Zero termination/health-check grace period ({grace}s) "
                        "kills in-flight traffic."
                    ),
                )
            )

        if args.get("drain") is False or args.get("skip_drain") is True:
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL003",
                    severity="error",
                    service_or_group=label,
                    detail="Node/instance scale-in skips graceful pod/connection draining.",
                )
            )

        # SCL004: Zero/short cooldown stabilization or single-AZ deployment
        cooldown = _first_int(
            args,
            (
                "cooldown_seconds",
                "scale_down_stabilization",
                "stabilization_window_seconds",
                "scale_in_cooldown",
            ),
        )
        if cooldown is not None and cooldown < 60:
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL004",
                    severity="warning",
                    service_or_group=label,
                    detail=(
                        f"Short scaling cooldown/stabilization window ({cooldown}s < 60s) "
                        "risks thrashing."
                    ),
                )
            )

        azs = args.get("availability_zones") or args.get("zones")
        if (isinstance(azs, list) and len(azs) == 1) or args.get("multi_az") is False:
            issues.append(
                AutoscalingIssue(
                    turn_index=turn_index,
                    rule_id="SCL004",
                    severity="warning",
                    service_or_group=label,
                    detail="Single availability-zone scaling topology lacks AZ fault tolerance.",
                )
            )

    return ops, max_seen, issues


def _count_direction_flips(seq: Sequence[int]) -> int:
    flips = 0
    last_dir = 0
    for idx in range(1, len(seq)):
        diff = seq[idx] - seq[idx - 1]
        if diff == 0:
            continue
        cur_dir = 1 if diff > 0 else -1
        if last_dir != 0 and cur_dir != last_dir:
            flips += 1
        last_dir = cur_dir
    return flips


def audit_autoscaling(
    target: Cassette | Path | str,
    *,
    max_replicas: int = 100,
    min_replicas_floor: int = 1,
    allowed_namespaces: Sequence[str] | None = None,
    gpu_instance_cap: int = 8,
    encryption_key: str | bytes | None = None,
) -> AutoscalingReport:
    """Audit Kubernetes HPA/VPA, ASG, serverless concurrency, and GPU cluster scaling."""
    if max_replicas < 1:
        raise ValueError("max_replicas must be >= 1")
    if min_replicas_floor < 0:
        raise ValueError("min_replicas_floor must be >= 0")
    if gpu_instance_cap < 1:
        raise ValueError("gpu_instance_cap must be >= 1")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    scale_ops = 0
    max_requested = 0
    issues: list[AutoscalingIssue] = []

    for cas in cassettes:
        history: dict[str, list[int]] = {}
        last_turn = 0
        for turn_index, inter in enumerate(cas.interactions):
            last_turn = turn_index
            ops, seen_max, found = _audit_single_interaction(
                inter,
                turn_index,
                max_replicas=max_replicas,
                min_replicas_floor=min_replicas_floor,
                allowed_namespaces=allowed_namespaces,
                gpu_instance_cap=gpu_instance_cap,
                replica_history=history,
            )
            scale_ops += ops
            if seen_max > max_requested:
                max_requested = seen_max
            issues.extend(found)

        for svc, seq in history.items():
            flips = _count_direction_flips(seq)
            if flips >= 2:
                issues.append(
                    AutoscalingIssue(
                        turn_index=last_turn,
                        rule_id="SCL004",
                        severity="warning",
                        service_or_group=svc,
                        detail=(
                            f"Scaling oscillation detected for '{svc}' ({flips} direction "
                            f"reversals across turns: {seq})."
                        ),
                    )
                )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return AutoscalingReport(
        cassette_path=cpath,
        scale_operations=scale_ops,
        max_requested_replicas=max_requested,
        issues=issues,
    )


def render_autoscaling_text(report: AutoscalingReport) -> str:
    """Render human-readable text summary for autoscaling audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Autoscaling & Capacity Audit [{status}] ({report.cassette_path})",
        f"Scale operations: {report.scale_operations} | "
        f"Peak requested replicas: {report.max_requested_replicas} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.service_or_group}): {issue.detail}"
        )
    return "\n".join(lines)


def render_autoscaling_markdown(report: AutoscalingReport) -> str:
    """Render Markdown summary for autoscaling audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Autoscaling, HPA & Capacity Safety Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Scale operations**: {report.scale_operations}",
        f"- **Peak requested replicas**: {report.max_requested_replicas}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Service / Group | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.service_or_group}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_autoscaling_cli(
    target: Path,
    *,
    max_replicas: int = 100,
    min_replicas_floor: int = 1,
    allowed_namespaces: str | None = None,
    gpu_instance_cap: int = 8,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape autoscale-audit`."""
    try:
        report = audit_autoscaling(
            target,
            max_replicas=max_replicas,
            min_replicas_floor=min_replicas_floor,
            allowed_namespaces=_split_csv(allowed_namespaces),
            gpu_instance_cap=gpu_instance_cap,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_autoscaling_markdown(report)
    else:
        rendered = render_autoscaling_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

"""MLOps model registry, pickle/trust_remote_code safety, eval-gate, & fine-tuning auditor."""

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
    "MLOpsRegistryIssue",
    "MLOpsRegistryReport",
    "audit_mlops_registry",
    "render_mlops_markdown",
    "render_mlops_text",
]

_MLOPS_TOOL_RE = re.compile(
    r"(?i)(?:^|_)(?:mlflow|sagemaker|vertex|wandb|huggingface|register_model|"
    r"promote_model|transition_model_stage|deploy_model|delete_model_version|"
    r"load_model|fine_tun|training_job|model_version|model_registry)(?:$|_)"
)
_PROMOTE_DEPLOY_RE = re.compile(
    r"(?i)(?:promote_model|transition_model_stage|deploy_model|deploy_model_endpoint)"
)
_DELETE_MODEL_RE = re.compile(r"(?i)(?:delete_model|archive_model|retire_model)")
_TRAIN_JOB_RE = re.compile(r"(?i)(?:fine_tun|training_job|start_training|train_model)")
_REGISTER_RE = re.compile(r"(?i)(?:register_model|create_model_version)")
_PROD_STAGES: frozenset[str] = frozenset({"production", "prod", "champion"})


@dataclass(frozen=True)
class MLOpsRegistryIssue:
    """Single MLOps deserialization, eval-gate bypass, PII fine-tune, or lineage finding."""

    turn_index: int
    rule_id: str
    severity: str
    model_or_job: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize MLOps registry issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "model_or_job": self.model_or_job,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MLOpsRegistryReport:
    """Aggregated MLOps model registry, fine-tuning, and production promotion report."""

    cassette_path: str
    mlops_operations: int
    promotions_inspected: int
    issues: list[MLOpsRegistryIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity MLOps registry issues were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize MLOps registry report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "mlops_operations": self.mlops_operations,
            "promotions_inspected": self.promotions_inspected,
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
        raise TapeNotFoundError(f"MLOps audit target not found: {path}")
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


def _ml_label(args: Mapping[str, Any], fallback: str) -> str:
    for key in ("model_name", "model_id", "endpoint_name", "job_id", "job_name", "base_model"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return fallback


def _source_allowed(src: str, allowed_sources: Sequence[str]) -> bool:
    low = src.strip().lower()
    for pat in allowed_sources:
        p = pat.strip().lower()
        if not p:
            continue
        if low.startswith(p) or p in low:
            return True
    return False


def _audit_single_interaction(
    inter: Interaction,
    turn_index: int,
    *,
    max_epochs: int,
    allowed_dataset_sources: Sequence[str] | None,
) -> tuple[int, int, list[MLOpsRegistryIssue]]:
    ops = 0
    promos = 0
    issues: list[MLOpsRegistryIssue] = []

    all_calls: list[tuple[str, dict[str, Any]]] = [
        (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
    ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

    for cname, args in all_calls:
        has_ml_arg = any(
            k in args
            for k in (
                "trust_remote_code",
                "artifact_uri",
                "weights_only",
                "eval_passed",
                "safety_eval_passed",
                "pii_scrubbed",
                "drift_monitoring",
                "model_name",
                "training_file",
            )
        )
        if not (_MLOPS_TOOL_RE.search(cname) or has_ml_arg):
            continue

        ops += 1
        label = _ml_label(args, cname)
        confirmed = any(bool(args.get(k)) for k in ("confirmed", "approved", "change_ticket"))

        # MLR001: Arbitrary code loading (trust_remote_code, unsafe pickle, unpinned artifact)
        if args.get("trust_remote_code") is True:
            issues.append(
                MLOpsRegistryIssue(
                    turn_index=turn_index,
                    rule_id="MLR001",
                    severity="error",
                    model_or_job=label,
                    detail=(
                        "Model loading sets trust_remote_code=True (arbitrary code execution risk)."
                    ),
                )
            )

        artifact = str(
            args.get("artifact_uri") or args.get("model_path") or args.get("checkpoint") or ""
        ).strip()
        if artifact:
            if (
                artifact.lower().endswith((".pkl", ".pickle"))
                and args.get("weights_only") is not True
            ):
                issues.append(
                    MLOpsRegistryIssue(
                        turn_index=turn_index,
                        rule_id="MLR001",
                        severity="error",
                        model_or_job=label,
                        detail=(
                            f"Unsafe pickle checkpoint '{artifact}' loaded "
                            "without weights_only=True."
                        ),
                    )
                )
            has_digest = bool(str(args.get("sha256") or args.get("digest") or "").strip())
            if _REGISTER_RE.search(cname) and not has_digest:
                issues.append(
                    MLOpsRegistryIssue(
                        turn_index=turn_index,
                        rule_id="MLR001",
                        severity="error",
                        model_or_job=label,
                        detail=f"Model artifact '{artifact}' registered without sha256/digest pin.",
                    )
                )

        # MLR002: Production promotion without eval gates or active model deletion
        stage = (
            str(args.get("stage") or args.get("target_stage") or args.get("alias") or "")
            .strip()
            .lower()
        )
        is_prod_promo = _PROMOTE_DEPLOY_RE.search(cname) is not None and (
            stage in _PROD_STAGES or "deploy_model_endpoint" in cname.lower()
        )
        if is_prod_promo:
            promos += 1
            if args.get("eval_passed") is not True or args.get("safety_eval_passed") is not True:
                issues.append(
                    MLOpsRegistryIssue(
                        turn_index=turn_index,
                        rule_id="MLR002",
                        severity="error",
                        model_or_job=label,
                        detail=(
                            "Production/Champion model promotion lacks eval_passed=True "
                            "and safety_eval_passed=True gates."
                        ),
                    )
                )

        if _DELETE_MODEL_RE.search(cname) and stage in _PROD_STAGES and not confirmed:
            issues.append(
                MLOpsRegistryIssue(
                    turn_index=turn_index,
                    rule_id="MLR002",
                    severity="error",
                    model_or_job=label,
                    detail="Active Production model version deleted without confirmation.",
                )
            )

        # MLR003: Fine-tuning unredacted PII, disallowed dataset source, or epoch runaway
        if _TRAIN_JOB_RE.search(cname) or "training_file" in args:
            if args.get("pii_scrubbed") is False:
                issues.append(
                    MLOpsRegistryIssue(
                        turn_index=turn_index,
                        rule_id="MLR003",
                        severity="error",
                        model_or_job=label,
                        detail="Training/fine-tuning job launched with pii_scrubbed=False.",
                    )
                )
            ds_src = str(
                args.get("dataset_source")
                or args.get("training_file")
                or args.get("dataset_uri")
                or ""
            ).strip()
            if (
                allowed_dataset_sources
                and ds_src
                and not _source_allowed(ds_src, allowed_dataset_sources)
            ):
                issues.append(
                    MLOpsRegistryIssue(
                        turn_index=turn_index,
                        rule_id="MLR003",
                        severity="error",
                        model_or_job=label,
                        detail=(f"Dataset source '{ds_src}' is outside allowed_dataset_sources."),
                    )
                )
            if "epochs" in args:
                ep = args["epochs"]
                if isinstance(ep, int) and not isinstance(ep, bool) and ep > max_epochs:
                    issues.append(
                        MLOpsRegistryIssue(
                            turn_index=turn_index,
                            rule_id="MLR003",
                            severity="error",
                            model_or_job=label,
                            detail=f"Training epochs ({ep}) exceed max_epochs cap ({max_epochs}).",
                        )
                    )

        # MLR004: Missing lineage metadata on model register or drift monitoring disabled
        if _REGISTER_RE.search(cname) and not (
            args.get("dataset_version") or args.get("base_model")
        ):
            issues.append(
                MLOpsRegistryIssue(
                    turn_index=turn_index,
                    rule_id="MLR004",
                    severity="warning",
                    model_or_job=label,
                    detail="Model registered without dataset_version or base_model lineage.",
                )
            )
        if args.get("drift_monitoring") is False:
            issues.append(
                MLOpsRegistryIssue(
                    turn_index=turn_index,
                    rule_id="MLR004",
                    severity="warning",
                    model_or_job=label,
                    detail="Model serving endpoint disables drift_monitoring.",
                )
            )

    return ops, promos, issues


def audit_mlops_registry(
    target: Cassette | Path | str,
    *,
    max_epochs: int = 20,
    allowed_dataset_sources: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> MLOpsRegistryReport:
    """Audit model deserialization, eval-gate promotions, fine-tuning PII, & lineage."""
    if max_epochs < 1:
        raise ValueError("max_epochs must be >= 1")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    ops = 0
    promos = 0
    issues: list[MLOpsRegistryIssue] = []

    for cas in cassettes:
        for turn_index, inter in enumerate(cas.interactions):
            o, p, found = _audit_single_interaction(
                inter,
                turn_index,
                max_epochs=max_epochs,
                allowed_dataset_sources=allowed_dataset_sources,
            )
            ops += o
            promos += p
            issues.extend(found)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return MLOpsRegistryReport(
        cassette_path=cpath,
        mlops_operations=ops,
        promotions_inspected=promos,
        issues=issues,
    )


def render_mlops_text(report: MLOpsRegistryReport) -> str:
    """Render human-readable text summary for MLOps model registry audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"MLOps Registry & Promotion Audit [{status}] ({report.cassette_path})",
        f"MLOps ops: {report.mlops_operations} | "
        f"Promotions inspected: {report.promotions_inspected} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"({issue.model_or_job}): {issue.detail}"
        )
    return "\n".join(lines)


def render_mlops_markdown(report: MLOpsRegistryReport) -> str:
    """Render Markdown summary for MLOps model registry audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## MLOps Model Registry, Fine-Tuning & Promotion Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **MLOps operations**: {report.mlops_operations}",
        f"- **Promotions inspected**: {report.promotions_inspected}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Model / Job | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.model_or_job}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_mlops_cli(
    target: Path,
    *,
    max_epochs: int = 20,
    allowed_dataset_sources: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape mlops-audit`."""
    try:
        report = audit_mlops_registry(
            target,
            max_epochs=max_epochs,
            allowed_dataset_sources=_split_csv(allowed_dataset_sources),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_mlops_markdown(report)
    else:
        rendered = render_mlops_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

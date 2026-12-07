"""Unified 8-pillar production readiness health scorecard and prescriptions."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.context_window import inspect_context_window
from rhinotape.guardrails import scan_guardrails
from rhinotape.mcp_audit import audit_mcp_security
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import get_deprecation_notice
from rhinotape.scrubbing import BUILTIN_SECRET_PATTERNS, resolve_pii_patterns
from rhinotape.stream_profile import profile_streams

__all__ = [
    "DoctorCheckResult",
    "DoctorReport",
    "render_doctor_markdown",
    "render_doctor_text",
    "run_doctor",
]


@dataclass(frozen=True)
class DoctorCheckResult:
    """Single weighted pillar score and remediation prescription."""

    pillar: str
    weight: float
    score: float
    status: str  # "pass" | "warn" | "fail"
    findings: int
    prescription: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pillar": self.pillar,
            "weight": self.weight,
            "score": round(self.score, 2),
            "status": self.status,
            "findings": self.findings,
            "prescription": self.prescription,
        }


@dataclass(frozen=True)
class DoctorReport:
    """Composite production readiness scorecard across 8 reliability & safety pillars."""

    target: str
    cassettes_checked: int
    total_calls: int
    overall_score: float
    grade: str
    checks: tuple[DoctorCheckResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "cassettes_checked": self.cassettes_checked,
            "total_calls": self.total_calls,
            "overall_score": round(self.overall_score, 2),
            "grade": self.grade,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
        }


def _iter_strings(node: Any) -> Iterable[str]:
    if isinstance(node, str):
        if node:
            yield node
    elif isinstance(node, dict):
        for val in node.values():
            yield from _iter_strings(val)
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _iter_strings(item)


def _count_secrets_and_pii(interactions: list[Interaction]) -> int:
    secret_res = [pat for _, pat in BUILTIN_SECRET_PATTERNS]
    pii_res = list(resolve_pii_patterns("all"))
    all_res = [*secret_res, *pii_res]
    hits = 0
    for inter in interactions:
        texts: list[str] = [
            inter.request.url,
            *inter.request.headers.values(),
            *inter.response.headers.values(),
        ]
        texts.extend(_iter_strings(inter.request.body))
        texts.extend(_iter_strings(inter.response.body))
        if inter.response.stream_chunks is not None:
            texts.extend(inter.response.stream_chunks)
        for text in texts:
            for regex in all_res:
                if regex.search(text):
                    hits += 1
                    break
    return hits


def _grade_for_score(score: float) -> str:
    if score >= 90.0:
        return "A"
    if score >= 80.0:
        return "B"
    if score >= 70.0:
        return "C"
    if score >= 60.0:
        return "D"
    return "F"


def run_doctor(
    target: Cassette | Path | str,
    *,
    min_score: float = 80.0,
    encryption_key: str | None = None,
) -> DoctorReport:
    """Evaluate 8 weighted production readiness pillars on cassette(s)."""
    ms_obj: object = min_score
    if isinstance(ms_obj, bool) or not math.isfinite(min_score) or not (0.0 <= min_score <= 100.0):
        raise ValueError("min_score must be in [0.0, 100.0].")

    if isinstance(target, Cassette):
        label = str(target.path)
        cassettes = [target]
    else:
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        label = str(path)
        if path.is_file():
            cassettes = [Cassette.load(path, encryption_key=encryption_key)]
        else:
            files = sorted(iter_cassette_files(path))
            if not files:
                raise TapeNotFoundError(f"No cassette files found under {path}")
            cassettes = [Cassette.load(fp, encryption_key=encryption_key) for fp in files]
    return _evaluate_doctor(label, cassettes, min_score=min_score)


def _evaluate_doctor(
    label: str,
    cassettes: Sequence[Cassette],
    *,
    min_score: float = 80.0,
    guardrail_findings_total: int | None = None,
) -> DoctorReport:
    """Evaluate 8 weighted readiness pillars on pre-loaded cassette objects."""
    all_inters = [inter for cas in cassettes for inter in cas.interactions]
    total_calls = len(all_inters)

    schema_issues = sum(len(cas.validate()) for cas in cassettes)
    schema_score = 100.0 if schema_issues == 0 else 0.0
    check_schema = DoctorCheckResult(
        pillar="schema_integrity",
        weight=15.0,
        score=schema_score,
        status="pass" if schema_issues == 0 else "fail",
        findings=schema_issues,
        prescription="OK" if schema_issues == 0 else f"Run rhinotape verify {label} --strict.",
    )

    sec_hits = _count_secrets_and_pii(all_inters)
    sec_score = max(0.0, 100.0 - 50.0 * sec_hits)
    check_secrets = DoctorCheckResult(
        pillar="secrets_and_pii",
        weight=20.0,
        score=sec_score,
        status="pass" if sec_hits == 0 else "fail",
        findings=sec_hits,
        prescription=("OK" if sec_hits == 0 else f"Run rhinotape redact {label} --pii all."),
    )

    guard_hits = (
        guardrail_findings_total
        if guardrail_findings_total is not None
        else sum(len(scan_guardrails(cas).findings) for cas in cassettes)
    )
    guard_score = max(0.0, 100.0 - 40.0 * guard_hits)
    check_guardrails = DoctorCheckResult(
        pillar="output_guardrails",
        weight=15.0,
        score=guard_score,
        status="pass" if guard_hits == 0 else ("warn" if guard_score >= 50.0 else "fail"),
        findings=guard_hits,
        prescription="OK" if guard_hits == 0 else f"Inspect via rhinotape guardrails {label}.",
    )

    mcp_hits = sum(len(audit_mcp_security(cas).findings) for cas in cassettes)
    mcp_score = 100.0 if mcp_hits == 0 else 0.0
    check_mcp = DoctorCheckResult(
        pillar="mcp_security",
        weight=10.0,
        score=mcp_score,
        status="pass" if mcp_hits == 0 else "fail",
        findings=mcp_hits,
        prescription="OK" if mcp_hits == 0 else f"Run rhinotape mcp-audit {label}.",
    )

    ctx_reps = [inspect_context_window(cas) for cas in cassettes]
    trunc_count = sum(len(r.truncated_turns) for r in ctx_reps)
    peak_util = max((r.peak_utilization for r in ctx_reps), default=0.0)
    if trunc_count > 0:
        ctx_score, ctx_status = 20.0, "fail"
        ctx_rx = f"Increase max_tokens or run rhinotape compact-history on {label}."
    elif peak_util >= 0.90:
        ctx_score, ctx_status = 60.0, "warn"
        ctx_rx = f"High context utilization ({peak_util:.1%}); inspect via rhinotape context."
    else:
        ctx_score, ctx_status = 100.0, "pass"
        ctx_rx = "OK"
    check_ctx = DoctorCheckResult(
        pillar="context_and_truncation",
        weight=10.0,
        score=ctx_score,
        status=ctx_status,
        findings=trunc_count,
        prescription=ctx_rx,
    )

    stream_reps = [profile_streams(cas) for cas in cassettes]
    stream_issues = sum(len(r.issues) for r in stream_reps)
    stream_score = 100.0 if stream_issues == 0 else 40.0
    check_stream = DoctorCheckResult(
        pillar="streaming_fidelity",
        weight=10.0,
        score=stream_score,
        status="pass" if stream_issues == 0 else "warn",
        findings=stream_issues,
        prescription="OK" if stream_issues == 0 else f"Run rhinotape stream-profile {label}.",
    )

    dep_count = sum(
        1 for inter in all_inters if get_deprecation_notice(inter.llm.model) is not None
    )
    dep_score = 100.0 if dep_count == 0 else 40.0
    check_lifecycle = DoctorCheckResult(
        pillar="model_lifecycle",
        weight=10.0,
        score=dep_score,
        status="pass" if dep_count == 0 else "warn",
        findings=dep_count,
        prescription=(
            "OK" if dep_count == 0 else "Migrate deprecated models and re-record cassettes."
        ),
    )

    err_calls = sum(1 for inter in all_inters if inter.response.status_code >= 400)
    err_rate = (err_calls / total_calls) if total_calls > 0 else 0.0
    if err_calls == 0:
        rel_score, rel_status = 100.0, "pass"
        rel_rx = "OK"
    elif err_rate <= 0.05:
        rel_score, rel_status = 60.0, "warn"
        rel_rx = f"Low error rate ({err_rate:.1%}); verify retry/failover via rhinotape failover."
    else:
        rel_score, rel_status = 0.0, "fail"
        rel_rx = f"Error rate {err_rate:.1%} exceeds 5%; investigate upstream failures."
    check_reliability = DoctorCheckResult(
        pillar="upstream_reliability",
        weight=10.0,
        score=rel_score,
        status=rel_status,
        findings=err_calls,
        prescription=rel_rx,
    )

    checks = (
        check_schema,
        check_secrets,
        check_guardrails,
        check_mcp,
        check_ctx,
        check_stream,
        check_lifecycle,
        check_reliability,
    )
    total_w = sum(c.weight for c in checks)
    overall = round(sum(c.weight * c.score for c in checks) / total_w, 2) if total_w > 0 else 0.0
    grade = _grade_for_score(overall)
    critical_ok = all(
        c.status != "fail" for c in checks if c.pillar in {"schema_integrity", "secrets_and_pii"}
    )
    passed = overall >= min_score and critical_ok

    return DoctorReport(
        target=label,
        cassettes_checked=len(cassettes),
        total_calls=total_calls,
        overall_score=overall,
        grade=grade,
        checks=checks,
        passed=passed,
    )


def render_doctor_text(report: DoctorReport) -> str:
    """Render concise plain-text 8-pillar production readiness scorecard."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"rhinotape Doctor [{status} | Grade {report.grade} | {report.overall_score:.1f}/100]: "
        f"{report.target}",
        f"Cassettes: {report.cassettes_checked} | Calls: {report.total_calls}",
    ]
    for chk in report.checks:
        lines.append(
            f"  [{chk.status.upper():4s}] {chk.pillar:<22s} score={chk.score:5.1f} "
            f"(w={chk.weight:4.1f}, findings={chk.findings}) -> {chk.prescription}"
        )
    return "\n".join(lines) + "\n"


def render_doctor_markdown(report: DoctorReport) -> str:
    """Render GFM Markdown 8-pillar production readiness report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Production Readiness Doctor (`{report.target}`) — {status} "
        f"(Grade {report.grade}, {report.overall_score:.1f}/100)",
        "",
        f"- **Cassettes / Calls:** {report.cassettes_checked} / {report.total_calls}",
        "",
        "| Pillar | Weight | Score | Status | Findings | Prescription |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for chk in report.checks:
        rx = chk.prescription.replace("|", "\\|")
        lines.append(
            f"| {chk.pillar} | {chk.weight:.0f} | {chk.score:.1f} | "
            f"{chk.status.upper()} | {chk.findings} | {rx} |"
        )
    return "\n".join(lines) + "\n"


def run_doctor_cli(
    target: Path,
    *,
    min_score: float = 80.0,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape doctor` CLI subcommand."""
    report = run_doctor(target, min_score=min_score, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_doctor_markdown(report)
    else:
        rendered = render_doctor_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if warn_only or report.passed:
        return 0
    return 1

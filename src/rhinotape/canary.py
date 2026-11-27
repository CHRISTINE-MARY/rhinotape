"""Progressive canary rollout promotion, hold, and rollback decision gate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.drift import detect_cohort_drift
from rhinotape.guardrails import scan_guardrails
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd
from rhinotape.slo import percentile

__all__ = [
    "CanaryGateDecision",
    "CanaryPolicy",
    "evaluate_canary_gate",
    "render_canary_markdown",
    "render_canary_text",
]


@dataclass(frozen=True)
class CanaryPolicy:
    """Thresholds governing automated canary promotion, hold, and rollback decisions."""

    min_canary_calls: int = 10
    max_error_rate_delta: float = 0.02
    max_hard_error_rate: float = 0.10
    max_p95_latency_increase_pct: float = 25.0
    max_cost_per_call_increase_pct: float = 20.0
    max_output_js_divergence: float = 0.35
    allow_new_guardrail_findings: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_canary_calls": self.min_canary_calls,
            "max_error_rate_delta": self.max_error_rate_delta,
            "max_hard_error_rate": self.max_hard_error_rate,
            "max_p95_latency_increase_pct": self.max_p95_latency_increase_pct,
            "max_cost_per_call_increase_pct": self.max_cost_per_call_increase_pct,
            "max_output_js_divergence": self.max_output_js_divergence,
            "allow_new_guardrail_findings": self.allow_new_guardrail_findings,
        }


@dataclass(frozen=True)
class CanaryGateDecision:
    """Canary rollout gate outcome (`PROMOTE`, `HOLD`, or `ROLLBACK`) with cohort telemetry."""

    baseline: str
    canary: str
    decision: str
    baseline_calls: int
    canary_calls: int
    baseline_error_rate: float
    canary_error_rate: float
    baseline_p95_latency_ms: float
    canary_p95_latency_ms: float
    baseline_avg_cost_usd: float
    canary_avg_cost_usd: float
    baseline_guardrail_findings: int
    canary_guardrail_findings: int
    output_js_divergence: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "canary": self.canary,
            "decision": self.decision,
            "baseline_calls": self.baseline_calls,
            "canary_calls": self.canary_calls,
            "baseline_error_rate": round(self.baseline_error_rate, 6),
            "canary_error_rate": round(self.canary_error_rate, 6),
            "baseline_p95_latency_ms": round(self.baseline_p95_latency_ms, 2),
            "canary_p95_latency_ms": round(self.canary_p95_latency_ms, 2),
            "baseline_avg_cost_usd": round(self.baseline_avg_cost_usd, 8),
            "canary_avg_cost_usd": round(self.canary_avg_cost_usd, 8),
            "baseline_guardrail_findings": self.baseline_guardrail_findings,
            "canary_guardrail_findings": self.canary_guardrail_findings,
            "output_js_divergence": round(self.output_js_divergence, 6),
            "reasons": list(self.reasons),
        }


def _validate_policy(policy: CanaryPolicy) -> None:
    min_calls_obj: object = policy.min_canary_calls
    if (
        isinstance(min_calls_obj, bool)
        or not isinstance(min_calls_obj, int)
        or (policy.min_canary_calls < 0)
    ):
        raise ValueError("min_canary_calls must be a non-negative integer.")
    for name, val in (
        ("max_error_rate_delta", policy.max_error_rate_delta),
        ("max_hard_error_rate", policy.max_hard_error_rate),
        ("max_p95_latency_increase_pct", policy.max_p95_latency_increase_pct),
        ("max_cost_per_call_increase_pct", policy.max_cost_per_call_increase_pct),
        ("max_output_js_divergence", policy.max_output_js_divergence),
    ):
        obj: object = val
        if isinstance(obj, bool) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.")


def _load_cohort(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Canary target not found: {path}")
    if path.is_file():
        cas = Cassette.load(path, encryption_key=encryption_key)
        return (str(path), list(cas.interactions))
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    merged: list[Interaction] = []
    for fpath in files:
        merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
    return (str(path), merged)


def _interaction_cost_usd(inter: Interaction) -> float:
    if inter.llm.model:
        est = estimate_cost_usd(
            inter.llm.model,
            inter.llm.usage.input_tokens,
            inter.llm.usage.output_tokens,
            cached_input_tokens=inter.llm.usage.cached_input_tokens,
        )
        if math.isfinite(est) and est > 0.0:
            return est
    fallback = inter.llm.estimated_cost_usd
    if math.isfinite(fallback) and fallback > 0.0:
        return float(fallback)
    return 0.0


def _summarize_cohort(
    interactions: list[Interaction],
    *,
    cohort_name: str,
) -> tuple[int, float, float, float, int, Cassette]:
    calls = len(interactions)
    cas = Cassette(path=Path(f"{cohort_name}.tape.json"), interactions=list(interactions))
    if calls == 0:
        return (0, 0.0, 0.0, 0.0, 0, cas)
    errors = sum(1 for i in interactions if i.response.status_code >= 400)
    error_rate = errors / calls
    latencies = [float(i.latency_ms) for i in interactions if math.isfinite(i.latency_ms)]
    p95_lat = percentile(latencies, 95.0) if latencies else 0.0
    total_cost = sum(_interaction_cost_usd(i) for i in interactions)
    avg_cost = total_cost / calls
    findings = len(scan_guardrails(cas).findings)
    return (calls, error_rate, p95_lat, avg_cost, findings, cas)


def evaluate_canary_gate(
    baseline: Cassette | Path | str,
    canary: Cassette | Path | str,
    *,
    policy: CanaryPolicy | None = None,
    encryption_key: str | bytes | None = None,
) -> CanaryGateDecision:
    """Evaluate baseline vs canary cohorts and return `PROMOTE`, `HOLD`, or `ROLLBACK`."""
    pol = policy or CanaryPolicy()
    _validate_policy(pol)

    base_label, base_inters = _load_cohort(baseline, encryption_key=encryption_key)
    can_label, can_inters = _load_cohort(canary, encryption_key=encryption_key)

    (
        base_calls,
        base_err,
        base_p95,
        base_cost,
        base_findings,
        base_cas,
    ) = _summarize_cohort(base_inters, cohort_name="baseline")
    (
        can_calls,
        can_err,
        can_p95,
        can_cost,
        can_findings,
        can_cas,
    ) = _summarize_cohort(can_inters, cohort_name="canary")

    js_div = (
        detect_cohort_drift(base_cas, can_cas).output_js_divergence
        if base_calls > 0 and can_calls > 0
        else 0.0
    )

    reasons: list[str] = []
    if can_calls > 0:
        if can_err > pol.max_hard_error_rate:
            reasons.append(
                f"Canary error rate {can_err:.2%} exceeds hard limit {pol.max_hard_error_rate:.2%}."
            )
        if (can_err - base_err) > pol.max_error_rate_delta:
            reasons.append(
                f"Canary error rate delta +{can_err - base_err:.2%} exceeds "
                f"+{pol.max_error_rate_delta:.2%}."
            )
        if not pol.allow_new_guardrail_findings and can_findings > base_findings:
            reasons.append(
                f"New guardrail findings detected in canary ({can_findings} vs {base_findings})."
            )
        if base_p95 > 0.0:
            lat_inc_pct = ((can_p95 - base_p95) / base_p95) * 100.0
            if lat_inc_pct > pol.max_p95_latency_increase_pct:
                reasons.append(
                    f"Canary p95 latency +{lat_inc_pct:.1f}% ({can_p95:.1f}ms vs "
                    f"{base_p95:.1f}ms) exceeds +{pol.max_p95_latency_increase_pct:.1f}%."
                )
        if base_cost > 0.0:
            cost_inc_pct = ((can_cost - base_cost) / base_cost) * 100.0
            if cost_inc_pct > pol.max_cost_per_call_increase_pct:
                reasons.append(
                    f"Canary avg cost +{cost_inc_pct:.1f}% (${can_cost:.6f} vs "
                    f"${base_cost:.6f}) exceeds +{pol.max_cost_per_call_increase_pct:.1f}%."
                )
        if base_calls > 0 and js_div > pol.max_output_js_divergence:
            reasons.append(
                f"Output JS divergence {js_div:.4f} exceeds max {pol.max_output_js_divergence:.4f}."
            )

    if reasons:
        decision = "ROLLBACK"
    elif base_calls == 0 or can_calls < pol.min_canary_calls:
        decision = "HOLD"
        reasons.append(
            f"Insufficient cohort sample size for promotion (baseline_calls={base_calls}, "
            f"canary_calls={can_calls} < min_canary_calls={pol.min_canary_calls})."
        )
    else:
        decision = "PROMOTE"
        reasons.append(f"Canary met all health and drift gates across {can_calls} calls.")

    return CanaryGateDecision(
        baseline=base_label,
        canary=can_label,
        decision=decision,
        baseline_calls=base_calls,
        canary_calls=can_calls,
        baseline_error_rate=base_err,
        canary_error_rate=can_err,
        baseline_p95_latency_ms=base_p95,
        canary_p95_latency_ms=can_p95,
        baseline_avg_cost_usd=base_cost,
        canary_avg_cost_usd=can_cost,
        baseline_guardrail_findings=base_findings,
        canary_guardrail_findings=can_findings,
        output_js_divergence=js_div,
        reasons=tuple(reasons),
    )


def render_canary_text(result: CanaryGateDecision) -> str:
    """Format a CanaryGateDecision as a concise terminal report."""
    lines = [
        f"Canary Gate Decision: {result.decision}",
        f"  Baseline : {result.baseline} ({result.baseline_calls} calls)",
        f"  Canary   : {result.canary} ({result.canary_calls} calls)",
        (
            f"  Error Rate : {result.canary_error_rate:.2%} "
            f"(baseline {result.baseline_error_rate:.2%})"
        ),
        (
            f"  P95 Latency: {result.canary_p95_latency_ms:.1f}ms "
            f"(baseline {result.baseline_p95_latency_ms:.1f}ms)"
        ),
        (
            f"  Avg Cost   : ${result.canary_avg_cost_usd:.6f} "
            f"(baseline ${result.baseline_avg_cost_usd:.6f})"
        ),
        (
            f"  Guardrails : {result.canary_guardrail_findings} findings "
            f"(baseline {result.baseline_guardrail_findings})"
        ),
        f"  JS Diverg. : {result.output_js_divergence:.4f}",
        "Reasons:",
    ]
    for reason in result.reasons:
        lines.append(f"  - {reason}")
    return "\n".join(lines)


def render_canary_markdown(result: CanaryGateDecision) -> str:
    """Format a CanaryGateDecision as Markdown suitable for PR or deployment notes."""
    lines = [
        f"## Canary Rollout Gate: `{result.decision}`",
        "",
        "| Metric | Baseline | Canary |",
        "| --- | ---: | ---: |",
        f"| Calls | {result.baseline_calls} | {result.canary_calls} |",
        f"| Error Rate | {result.baseline_error_rate:.2%} | {result.canary_error_rate:.2%} |",
        (
            f"| P95 Latency | {result.baseline_p95_latency_ms:.1f}ms | "
            f"{result.canary_p95_latency_ms:.1f}ms |"
        ),
        (
            f"| Avg Cost / Call | ${result.baseline_avg_cost_usd:.6f} | "
            f"${result.canary_avg_cost_usd:.6f} |"
        ),
        (
            f"| Guardrail Findings | {result.baseline_guardrail_findings} | "
            f"{result.canary_guardrail_findings} |"
        ),
        "",
        f"- **Output JS Divergence**: `{result.output_js_divergence:.4f}`",
        "",
        "### Reasons",
    ]
    for reason in result.reasons:
        lines.append(f"- {reason}")
    return "\n".join(lines)


def run_canary_gate_cli(
    baseline: Path,
    canary: Path,
    *,
    min_calls: int = 10,
    max_error_delta: float = 0.02,
    max_latency_increase_pct: float = 25.0,
    max_cost_increase_pct: float = 20.0,
    max_js_divergence: float = 0.35,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run canary gate evaluation from the CLI and write formatted output."""
    policy = CanaryPolicy(
        min_canary_calls=min_calls,
        max_error_rate_delta=max_error_delta,
        max_p95_latency_increase_pct=max_latency_increase_pct,
        max_cost_per_call_increase_pct=max_cost_increase_pct,
        max_output_js_divergence=max_js_divergence,
    )
    decision = evaluate_canary_gate(
        baseline,
        canary,
        policy=policy,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(decision.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_canary_markdown(decision)
    else:
        rendered = render_canary_text(decision)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    if warn_only or decision.decision == "PROMOTE":
        return 0
    if decision.decision == "HOLD":
        return 2
    return 1

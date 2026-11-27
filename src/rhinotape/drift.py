"""Statistical cohort drift and regression detector (two-sample KS & Jensen-Shannon)."""

from __future__ import annotations

import json
import math
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.slo import percentile

__all__ = [
    "DriftMetricResult",
    "DriftReport",
    "detect_cohort_drift",
    "jensen_shannon_divergence",
    "ks_two_sample",
    "render_drift_markdown",
    "render_drift_text",
]

_WORD_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True)
class DriftMetricResult:
    """Distribution shift comparison for one numeric metric across baseline vs candidate."""

    metric: str
    baseline_mean: float
    candidate_mean: float
    baseline_p95: float
    candidate_p95: float
    delta_pct: float
    ks_stat: float
    drifted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline_mean": round(self.baseline_mean, 6),
            "candidate_mean": round(self.candidate_mean, 6),
            "baseline_p95": round(self.baseline_p95, 6),
            "candidate_p95": round(self.candidate_p95, 6),
            "delta_pct": round(self.delta_pct, 2),
            "ks_stat": round(self.ks_stat, 6),
            "drifted": self.drifted,
        }


@dataclass(frozen=True)
class DriftReport:
    """Cohort drift summary comparing baseline and candidate cassette sets."""

    baseline: str
    candidate: str
    baseline_calls: int
    candidate_calls: int
    output_js_divergence: float
    error_rate_delta: float
    metrics: tuple[DriftMetricResult, ...]
    regressions: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "candidate": self.candidate,
            "baseline_calls": self.baseline_calls,
            "candidate_calls": self.candidate_calls,
            "output_js_divergence": round(self.output_js_divergence, 6),
            "error_rate_delta": round(self.error_rate_delta, 6),
            "metrics": [m.to_dict() for m in self.metrics],
            "regressions": list(self.regressions),
            "passed": self.passed,
        }


def ks_two_sample(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Compute exact two-sample Kolmogorov-Smirnov supremum statistic D in `[0, 1]`."""
    a_vals = sorted(float(x) for x in sample_a if math.isfinite(x))
    b_vals = sorted(float(x) for x in sample_b if math.isfinite(x))
    if not a_vals or not b_vals:
        return 0.0
    n_a = len(a_vals)
    n_b = len(b_vals)
    grid = sorted(set(a_vals) | set(b_vals))
    max_diff = 0.0
    for x in grid:
        cdf_a = bisect_right(a_vals, x) / n_a
        cdf_b = bisect_right(b_vals, x) / n_b
        diff = abs(cdf_a - cdf_b)
        if diff > max_diff:
            max_diff = diff
    return round(min(1.0, max_diff), 6)


def jensen_shannon_divergence(texts_a: Sequence[str], texts_b: Sequence[str]) -> float:
    """Compute symmetric bounded Jensen-Shannon divergence (base-2) in `[0, 1]`."""
    counts_a: Counter[str] = Counter()
    counts_b: Counter[str] = Counter()
    for text in texts_a:
        counts_a.update(_WORD_RE.findall(text.lower()))
    for text in texts_b:
        counts_b.update(_WORD_RE.findall(text.lower()))

    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())
    if total_a == 0 and total_b == 0:
        return 0.0

    vocab = set(counts_a) | set(counts_b)
    js = 0.0
    for word in vocab:
        p = (counts_a[word] / total_a) if total_a > 0 else 0.0
        q = (counts_b[word] / total_b) if total_b > 0 else 0.0
        m = 0.5 * (p + q)
        if m <= 0.0:
            continue
        if p > 0.0:
            js += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            js += 0.5 * q * math.log2(q / m)
    return round(min(1.0, max(0.0, js)), 6)


def _load_interactions(
    target: Cassette | Path | str,
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Cohort target not found: {path}")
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


def detect_cohort_drift(
    baseline: Cassette | Path | str,
    candidate: Cassette | Path | str,
    *,
    max_p95_regression_pct: float = 25.0,
    max_ks_stat: float = 0.50,
    max_js_divergence: float = 0.35,
    max_error_rate_delta: float = 0.05,
    encryption_key: str | None = None,
) -> DriftReport:
    """Compare baseline and candidate cohorts using KS distance and JS vocabulary divergence."""
    for name, val in (
        ("max_p95_regression_pct", max_p95_regression_pct),
        ("max_ks_stat", max_ks_stat),
        ("max_js_divergence", max_js_divergence),
        ("max_error_rate_delta", max_error_rate_delta),
    ):
        obj: object = val
        if isinstance(obj, bool) or not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.")

    base_label, base_inters = _load_interactions(baseline, encryption_key=encryption_key)
    cand_label, cand_inters = _load_interactions(candidate, encryption_key=encryption_key)

    metric_specs: tuple[tuple[str, list[float], list[float]], ...] = (
        (
            "latency_ms",
            [float(i.latency_ms) for i in base_inters],
            [float(i.latency_ms) for i in cand_inters],
        ),
        (
            "input_tokens",
            [float(i.llm.usage.input_tokens) for i in base_inters],
            [float(i.llm.usage.input_tokens) for i in cand_inters],
        ),
        (
            "output_tokens",
            [float(i.llm.usage.output_tokens) for i in base_inters],
            [float(i.llm.usage.output_tokens) for i in cand_inters],
        ),
        (
            "cost_usd",
            [float(i.llm.estimated_cost_usd) for i in base_inters],
            [float(i.llm.estimated_cost_usd) for i in cand_inters],
        ),
    )

    results: list[DriftMetricResult] = []
    regressions: list[str] = []

    for m_name, vals_a, vals_b in metric_specs:
        mean_a = (sum(vals_a) / len(vals_a)) if vals_a else 0.0
        mean_b = (sum(vals_b) / len(vals_b)) if vals_b else 0.0
        p95_a = percentile(vals_a, 95.0) if vals_a else 0.0
        p95_b = percentile(vals_b, 95.0) if vals_b else 0.0
        if p95_a > 0.0:
            delta_pct = ((p95_b - p95_a) / p95_a) * 100.0
        elif p95_b > 0.0:
            delta_pct = 100.0
        else:
            delta_pct = 0.0
        ks = ks_two_sample(vals_a, vals_b)
        drifted = bool(
            (delta_pct > max_p95_regression_pct and ks >= max_ks_stat)
            or (delta_pct > max_p95_regression_pct * 2.0)
        )
        if drifted:
            regressions.append(
                f"{m_name}: P95 shifted {delta_pct:+.1f}% ({p95_a:.4g} -> {p95_b:.4g}), "
                f"KS={ks:.2f}."
            )
        results.append(
            DriftMetricResult(
                metric=m_name,
                baseline_mean=mean_a,
                candidate_mean=mean_b,
                baseline_p95=p95_a,
                candidate_p95=p95_b,
                delta_pct=round(delta_pct, 2),
                ks_stat=ks,
                drifted=drifted,
            )
        )

    texts_a = [i.llm.text for i in base_inters if i.llm.text]
    texts_b = [i.llm.text for i in cand_inters if i.llm.text]
    js_div = jensen_shannon_divergence(texts_a, texts_b)
    if js_div > max_js_divergence:
        regressions.append(
            f"output_js_divergence: {js_div:.3f} exceeds max_js_divergence "
            f"({max_js_divergence:.3f})."
        )

    base_err = (
        sum(1 for i in base_inters if i.response.status_code >= 400) / len(base_inters)
        if base_inters
        else 0.0
    )
    cand_err = (
        sum(1 for i in cand_inters if i.response.status_code >= 400) / len(cand_inters)
        if cand_inters
        else 0.0
    )
    err_delta = round(cand_err - base_err, 6)
    if err_delta > max_error_rate_delta:
        regressions.append(
            f"error_rate: increased by {err_delta:+.1%} ({base_err:.1%} -> {cand_err:.1%})."
        )

    return DriftReport(
        baseline=base_label,
        candidate=cand_label,
        baseline_calls=len(base_inters),
        candidate_calls=len(cand_inters),
        output_js_divergence=js_div,
        error_rate_delta=err_delta,
        metrics=tuple(results),
        regressions=tuple(regressions),
        passed=len(regressions) == 0,
    )


def render_drift_text(report: DriftReport) -> str:
    """Render concise plain-text statistical cohort drift report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Cohort Drift Report [{status}]: {report.baseline} -> {report.candidate}",
        f"Calls: {report.baseline_calls} vs {report.candidate_calls} | "
        f"Output JS Divergence: {report.output_js_divergence:.3f} | "
        f"Error Rate Delta: {report.error_rate_delta:+.2%}",
    ]
    for m in report.metrics:
        flag = " [DRIFT]" if m.drifted else ""
        lines.append(
            f"  {m.metric}: P95 {m.baseline_p95:.3g} -> {m.candidate_p95:.3g} "
            f"({m.delta_pct:+.1f}%), KS={m.ks_stat:.3f}{flag}"
        )
    if report.regressions:
        lines.append("Regressions:")
        for reg in report.regressions:
            lines.append(f"  - {reg}")
    return "\n".join(lines) + "\n"


def render_drift_markdown(report: DriftReport) -> str:
    """Render GFM Markdown cohort drift report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Cohort Drift Report (`{report.baseline}` vs `{report.candidate}`) — {status}",
        "",
        f"- **Calls:** {report.baseline_calls} vs {report.candidate_calls}",
        f"- **Output JS Divergence:** {report.output_js_divergence:.3f}",
        f"- **Error Rate Delta:** {report.error_rate_delta:+.2%}",
        "",
        "| Metric | Base Mean | Cand Mean | Base P95 | Cand P95 | Delta | KS | Drifted |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m in report.metrics:
        lines.append(
            f"| {m.metric} | {m.baseline_mean:.4g} | {m.candidate_mean:.4g} | "
            f"{m.baseline_p95:.4g} | {m.candidate_p95:.4g} | {m.delta_pct:+.1f}% | "
            f"{m.ks_stat:.3f} | {m.drifted} |"
        )
    if report.regressions:
        lines.extend(["", "### Regressions", ""])
        for reg in report.regressions:
            lines.append(f"- {reg}")
    return "\n".join(lines) + "\n"


def run_drift_cli(
    baseline: Path,
    candidate: Path,
    *,
    max_p95_regression_pct: float = 25.0,
    max_ks_stat: float = 0.50,
    max_js_divergence: float = 0.35,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape drift` CLI subcommand."""
    report = detect_cohort_drift(
        baseline,
        candidate,
        max_p95_regression_pct=max_p95_regression_pct,
        max_ks_stat=max_ks_stat,
        max_js_divergence=max_js_divergence,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_drift_markdown(report)
    else:
        rendered = render_drift_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0

"""Statistical A/B experiment significance analyzer with Welch t-test and bootstrap CIs."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd

__all__ = [
    "ExperimentMetricResult",
    "ExperimentReport",
    "analyze_ab_experiment",
    "render_experiment_markdown",
    "render_experiment_text",
    "welch_t_test",
]


@dataclass(frozen=True)
class ExperimentMetricResult:
    """Two-sample statistical comparison for a single operational A/B experiment metric."""

    metric: str
    control_mean: float
    treatment_mean: float
    delta: float
    delta_pct: float
    ci95_low: float
    ci95_high: float
    t_stat: float
    p_value: float
    cohens_d: float
    significant: bool
    recommended_n_per_arm: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "control_mean": round(self.control_mean, 6),
            "treatment_mean": round(self.treatment_mean, 6),
            "delta": round(self.delta, 6),
            "delta_pct": round(self.delta_pct, 2),
            "ci95_low": round(self.ci95_low, 6),
            "ci95_high": round(self.ci95_high, 6),
            "t_stat": round(self.t_stat, 4),
            "p_value": round(self.p_value, 6),
            "cohens_d": round(self.cohens_d, 4),
            "significant": self.significant,
            "recommended_n_per_arm": self.recommended_n_per_arm,
        }


@dataclass(frozen=True)
class ExperimentReport:
    """Control vs treatment A/B experiment hypothesis test and power summary."""

    control: str
    treatment: str
    control_n: int
    treatment_n: int
    alpha: float
    verdict: str
    metrics: tuple[ExperimentMetricResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "control": self.control,
            "treatment": self.treatment,
            "control_n": self.control_n,
            "treatment_n": self.treatment_n,
            "alpha": self.alpha,
            "verdict": self.verdict,
            "metrics": [m.to_dict() for m in self.metrics],
        }


def welch_t_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> tuple[float, float]:
    """Compute Welch's two-sample t-statistic and two-sided p-value (`b - a`)."""
    a = [float(x) for x in sample_a if math.isfinite(x)]
    b = [float(x) for x in sample_b if math.isfinite(x)]
    n = len(a)
    m = len(b)
    if n < 2 or m < 2:
        return (0.0, 1.0)

    mean_a = sum(a) / n
    mean_b = sum(b) / m
    var_a = sum((x - mean_a) ** 2 for x in a) / (n - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (m - 1)
    se_sq = (var_a / n) + (var_b / m)

    if se_sq <= 1e-18:
        diff = mean_b - mean_a
        if abs(diff) <= 1e-12:
            return (0.0, 1.0)
        return (999.0 if diff > 0.0 else -999.0, 0.0)

    t_stat = (mean_b - mean_a) / math.sqrt(se_sq)
    num = se_sq * se_sq
    den = ((var_a / n) ** 2) / (n - 1) + ((var_b / m) ** 2) / (m - 1)
    df = max(1.0, (num / den) if den > 1e-18 else float(n + m - 2))

    # Wallace normal transform for Student's t -> z
    factor = max(0.25, 1.0 - (1.0 / (2.0 * df)))
    z_sq = df * math.log1p((t_stat * t_stat) / df) * factor
    z = math.sqrt(max(0.0, z_sq))
    p_val = min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))
    return (t_stat, p_val)


def _bootstrap_mean_diff_ci(
    a: list[float],
    b: list[float],
    *,
    n_bootstrap: int,
    rng: random.Random,
) -> tuple[float, float]:
    n = len(a)
    m = len(b)
    if n == 0 or m == 0:
        return (0.0, 0.0)
    diffs: list[float] = []
    for _ in range(n_bootstrap):
        boot_a = sum(a[rng.randrange(n)] for _ in range(n)) / n
        boot_b = sum(b[rng.randrange(m)] for _ in range(m)) / m
        diffs.append(boot_b - boot_a)
    diffs.sort()
    lo_idx = int(0.025 * (len(diffs) - 1))
    hi_idx = int(0.975 * (len(diffs) - 1))
    return (diffs[lo_idx], diffs[hi_idx])


def _cohens_d_and_power(a: list[float], b: list[float]) -> tuple[float, int]:
    n = len(a)
    m = len(b)
    if n < 2 or m < 2:
        return (0.0, 10000)
    mean_a = sum(a) / n
    mean_b = sum(b) / m
    var_a = sum((x - mean_a) ** 2 for x in a) / (n - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (m - 1)
    pooled_var = (((n - 1) * var_a) + ((m - 1) * var_b)) / (n + m - 2)
    pooled_sd = math.sqrt(max(0.0, pooled_var))
    if pooled_sd <= 1e-12:
        diff = mean_b - mean_a
        if abs(diff) <= 1e-12:
            return (0.0, 10000)
        d = 10.0 if diff > 0.0 else -10.0
    else:
        d = (mean_b - mean_a) / pooled_sd

    if abs(d) < 0.05:
        rec_n = 10000
    else:
        rec_n = min(10000, max(2, math.ceil((2.0 * 7.849) / (d * d))))
    return (d, rec_n)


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


def _load_interactions(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Experiment target not found: {path}")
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


def analyze_ab_experiment(
    control: Cassette | Path | str,
    treatment: Cassette | Path | str,
    *,
    alpha: float = 0.05,
    seed: int = 42,
    n_bootstrap: int = 400,
    encryption_key: str | bytes | None = None,
) -> ExperimentReport:
    """Compare control vs treatment cohorts with Welch t-tests, 95% bootstrap CIs, and power."""
    alpha_obj: object = alpha
    if isinstance(alpha_obj, bool) or not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0.0 and 1.0.")
    nb_obj: object = n_bootstrap
    if isinstance(nb_obj, bool) or not isinstance(nb_obj, int) or n_bootstrap < 10:
        raise ValueError("n_bootstrap must be an integer >= 10.")

    ctrl_label, ctrl_inters = _load_interactions(control, encryption_key=encryption_key)
    treat_label, treat_inters = _load_interactions(treatment, encryption_key=encryption_key)

    specs: tuple[tuple[str, str, list[float], list[float]], ...] = (
        (
            "latency_ms",
            "lower",
            [float(i.latency_ms) for i in ctrl_inters if math.isfinite(i.latency_ms)],
            [float(i.latency_ms) for i in treat_inters if math.isfinite(i.latency_ms)],
        ),
        (
            "cost_usd",
            "lower",
            [_interaction_cost_usd(i) for i in ctrl_inters],
            [_interaction_cost_usd(i) for i in treat_inters],
        ),
        (
            "output_tokens",
            "neutral",
            [float(i.llm.usage.output_tokens) for i in ctrl_inters],
            [float(i.llm.usage.output_tokens) for i in treat_inters],
        ),
        (
            "success_rate",
            "higher",
            [1.0 if i.response.status_code < 400 else 0.0 for i in ctrl_inters],
            [1.0 if i.response.status_code < 400 else 0.0 for i in treat_inters],
        ),
    )

    rng = random.Random(seed)
    results: list[ExperimentMetricResult] = []
    has_improvement = False
    has_regression = False

    for name, direction, a_vals, b_vals in specs:
        c_mean = (sum(a_vals) / len(a_vals)) if a_vals else 0.0
        t_mean = (sum(b_vals) / len(b_vals)) if b_vals else 0.0
        delta = t_mean - c_mean
        delta_pct = ((delta / c_mean) * 100.0) if abs(c_mean) > 1e-12 else 0.0
        ci_low, ci_high = _bootstrap_mean_diff_ci(a_vals, b_vals, n_bootstrap=n_bootstrap, rng=rng)
        t_stat, p_val = welch_t_test(a_vals, b_vals)
        d_val, rec_n = _cohens_d_and_power(a_vals, b_vals)
        significant = len(a_vals) >= 2 and len(b_vals) >= 2 and p_val < alpha and abs(delta) > 1e-12

        if significant:
            if direction == "higher":
                if delta > 0.0:
                    has_improvement = True
                else:
                    has_regression = True
            elif direction == "lower":
                if delta < 0.0:
                    has_improvement = True
                else:
                    has_regression = True

        results.append(
            ExperimentMetricResult(
                metric=name,
                control_mean=c_mean,
                treatment_mean=t_mean,
                delta=delta,
                delta_pct=delta_pct,
                ci95_low=ci_low,
                ci95_high=ci_high,
                t_stat=t_stat,
                p_value=p_val,
                cohens_d=d_val,
                significant=significant,
                recommended_n_per_arm=rec_n,
            )
        )

    if has_regression:
        verdict = "SIGNIFICANT_REGRESSION"
    elif has_improvement:
        verdict = "SIGNIFICANT_IMPROVEMENT"
    elif min(len(ctrl_inters), len(treat_inters)) < 5:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NEUTRAL"

    return ExperimentReport(
        control=ctrl_label,
        treatment=treat_label,
        control_n=len(ctrl_inters),
        treatment_n=len(treat_inters),
        alpha=alpha,
        verdict=verdict,
        metrics=tuple(results),
    )


def render_experiment_text(report: ExperimentReport) -> str:
    """Format ExperimentReport as plain text."""
    lines = [
        f"A/B Experiment Verdict: {report.verdict}",
        f"  Control   : {report.control} (n={report.control_n})",
        f"  Treatment : {report.treatment} (n={report.treatment_n})",
        f"  Alpha     : {report.alpha}",
    ]
    for m in report.metrics:
        sig_tag = "SIG" if m.significant else "ns"
        lines.append(
            f"  - {m.metric:<14s}: ctrl={m.control_mean:.4f} treat={m.treatment_mean:.4f} "
            f"delta={m.delta:+.4f} ({m.delta_pct:+.1f}%) p={m.p_value:.4f} [{sig_tag}] "
            f"req_n={m.recommended_n_per_arm}"
        )
    return "\n".join(lines)


def render_experiment_markdown(report: ExperimentReport) -> str:
    """Format ExperimentReport as Markdown."""
    lines = [
        f"## A/B Experiment Analysis: `{report.verdict}`",
        "",
        f"- **Control**: `{report.control}` (n={report.control_n})",
        f"- **Treatment**: `{report.treatment}` (n={report.treatment_n})",
        f"- **Alpha**: `{report.alpha}`",
        "",
        "| Metric | Control | Treatment | Delta | 95% CI | p-value | Sig | Req N/Arm |",
        "| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |",
    ]
    for m in report.metrics:
        sig = "yes" if m.significant else "no"
        lines.append(
            f"| `{m.metric}` | {m.control_mean:.4f} | {m.treatment_mean:.4f} | "
            f"{m.delta:+.4f} ({m.delta_pct:+.1f}%) | [{m.ci95_low:.4f}, {m.ci95_high:.4f}] | "
            f"{m.p_value:.4f} | {sig} | {m.recommended_n_per_arm} |"
        )
    return "\n".join(lines)


def run_experiment_cli(
    control: Path,
    treatment: Path,
    *,
    alpha: float = 0.05,
    seed: int = 42,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run statistical A/B experiment comparison from CLI."""
    report = analyze_ab_experiment(
        control,
        treatment,
        alpha=alpha,
        seed=seed,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_experiment_markdown(report)
    else:
        rendered = render_experiment_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)
    return 0

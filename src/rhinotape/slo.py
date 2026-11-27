"""Tail-latency, TTFT/TPS, and error-budget SLO evaluator across cassettes & SQLite stores."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.sqlite_store import SQLiteCassetteStore

__all__ = [
    "SLOBreach",
    "SLOReport",
    "SLOSpec",
    "evaluate_slo",
    "percentile",
    "render_slo_markdown",
    "render_slo_text",
]

_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


@dataclass(frozen=True)
class SLOSpec:
    """Target service-level objectives for latency, streaming speed, cost, and error rate."""

    max_p50_latency_ms: float | None = None
    max_p95_latency_ms: float | None = None
    max_p99_latency_ms: float | None = None
    max_p95_ttft_ms: float | None = None
    min_p10_tps: float | None = None
    max_error_rate: float | None = None
    max_p95_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_p50_latency_ms": self.max_p50_latency_ms,
            "max_p95_latency_ms": self.max_p95_latency_ms,
            "max_p99_latency_ms": self.max_p99_latency_ms,
            "max_p95_ttft_ms": self.max_p95_ttft_ms,
            "min_p10_tps": self.min_p10_tps,
            "max_error_rate": self.max_error_rate,
            "max_p95_cost_usd": self.max_p95_cost_usd,
        }


@dataclass(frozen=True)
class SLOBreach:
    """Single SLO objective violation observed across evaluated LLM calls."""

    metric: str
    threshold: float
    actual: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "threshold": round(self.threshold, 6),
            "actual": round(self.actual, 6),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SLOReport:
    """Aggregate percentile latency, speed, cost, and error-budget evaluation report."""

    target: str
    total_calls: int
    error_rate: float
    p50_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    p95_ttft_ms: float | None
    p10_tps: float | None
    p95_cost_usd: float
    breaches: tuple[SLOBreach, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_calls": self.total_calls,
            "error_rate": round(self.error_rate, 6),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p90_latency_ms": round(self.p90_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "p95_ttft_ms": round(self.p95_ttft_ms, 2) if self.p95_ttft_ms is not None else None,
            "p10_tps": round(self.p10_tps, 2) if self.p10_tps is not None else None,
            "p95_cost_usd": round(self.p95_cost_usd, 8),
            "breaches": [b.to_dict() for b in self.breaches],
            "passed": self.passed,
        }


def percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated `q`-th percentile (`0.0 <= q <= 100.0`)."""
    q_obj: object = q
    if (
        isinstance(q_obj, bool)
        or not isinstance(q_obj, (int, float))
        or not math.isfinite(float(q_obj))
        or not (0.0 <= float(q_obj) <= 100.0)
    ):
        raise ValueError(f"Percentile q must be a finite number in [0.0, 100.0], got {q!r}")

    clean = sorted(float(v) for v in values if math.isfinite(v) and v >= 0.0)
    if not clean:
        return 0.0
    if len(clean) == 1:
        return clean[0]
    rank = (float(q) / 100.0) * (len(clean) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return clean[lo]
    frac = rank - lo
    return clean[lo] + (clean[hi] - clean[lo]) * frac


def _collect_interactions(
    target: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return str(target.path), list(target.interactions)

    target_path = Path(target)
    if not target_path.exists():
        raise TapeNotFoundError(f"SLO target not found: {target_path}")

    interactions: list[Interaction] = []
    if target_path.is_file() and target_path.suffix.lower() in _SQLITE_SUFFIXES:
        with SQLiteCassetteStore(target_path, encryption_key=encryption_key) as store:
            for key in store.list_keys():
                interactions.extend(store.load(key).interactions)
    elif target_path.is_file():
        interactions.extend(Cassette.load(target_path, encryption_key=encryption_key).interactions)
    else:
        for fpath in iter_cassette_files(target_path):
            interactions.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
    return str(target_path), interactions


def evaluate_slo(
    target: Cassette | str | Path,
    spec: SLOSpec,
    *,
    encryption_key: str | bytes | None = None,
) -> SLOReport:
    """Evaluate tail latencies, TTFT/TPS percentiles, cost, and error rate against `spec`."""
    label, interactions = _collect_interactions(target, encryption_key=encryption_key)
    total_calls = len(interactions)
    latencies = [i.latency_ms for i in interactions if math.isfinite(i.latency_ms)]
    costs = [
        i.llm.estimated_cost_usd
        for i in interactions
        if math.isfinite(i.llm.estimated_cost_usd) and i.llm.estimated_cost_usd >= 0.0
    ]
    ttfts = [
        i.llm.ttft_ms
        for i in interactions
        if i.llm.ttft_ms is not None and math.isfinite(i.llm.ttft_ms)
    ]
    tps_vals = [
        i.llm.tokens_per_second
        for i in interactions
        if i.llm.tokens_per_second is not None and math.isfinite(i.llm.tokens_per_second)
    ]
    err_calls = sum(1 for i in interactions if i.response.status_code >= 400)

    error_rate = round(err_calls / total_calls, 6) if total_calls > 0 else 0.0
    p50_lat = round(percentile(latencies, 50.0), 2)
    p90_lat = round(percentile(latencies, 90.0), 2)
    p95_lat = round(percentile(latencies, 95.0), 2)
    p99_lat = round(percentile(latencies, 99.0), 2)
    p95_ttft = round(percentile(ttfts, 95.0), 2) if ttfts else None
    p10_tps = round(percentile(tps_vals, 10.0), 2) if tps_vals else None
    p95_cost = round(percentile(costs, 95.0), 8)

    breaches: list[SLOBreach] = []

    if spec.max_p50_latency_ms is not None and p50_lat > spec.max_p50_latency_ms:
        breaches.append(
            SLOBreach(
                metric="p50_latency_ms",
                threshold=spec.max_p50_latency_ms,
                actual=p50_lat,
                detail=f"P50 latency {p50_lat:.2f}ms exceeds {spec.max_p50_latency_ms:.2f}ms.",
            )
        )
    if spec.max_p95_latency_ms is not None and p95_lat > spec.max_p95_latency_ms:
        breaches.append(
            SLOBreach(
                metric="p95_latency_ms",
                threshold=spec.max_p95_latency_ms,
                actual=p95_lat,
                detail=f"P95 latency {p95_lat:.2f}ms exceeds {spec.max_p95_latency_ms:.2f}ms.",
            )
        )
    if spec.max_p99_latency_ms is not None and p99_lat > spec.max_p99_latency_ms:
        breaches.append(
            SLOBreach(
                metric="p99_latency_ms",
                threshold=spec.max_p99_latency_ms,
                actual=p99_lat,
                detail=f"P99 latency {p99_lat:.2f}ms exceeds {spec.max_p99_latency_ms:.2f}ms.",
            )
        )
    if (
        spec.max_p95_ttft_ms is not None
        and p95_ttft is not None
        and p95_ttft > spec.max_p95_ttft_ms
    ):
        breaches.append(
            SLOBreach(
                metric="p95_ttft_ms",
                threshold=spec.max_p95_ttft_ms,
                actual=p95_ttft,
                detail=f"P95 TTFT {p95_ttft:.2f}ms exceeds {spec.max_p95_ttft_ms:.2f}ms.",
            )
        )
    if spec.min_p10_tps is not None and p10_tps is not None and p10_tps < spec.min_p10_tps:
        breaches.append(
            SLOBreach(
                metric="p10_tps",
                threshold=spec.min_p10_tps,
                actual=p10_tps,
                detail=f"P10 tokens/sec {p10_tps:.2f} is below minimum {spec.min_p10_tps:.2f}.",
            )
        )
    if spec.max_error_rate is not None and error_rate > spec.max_error_rate:
        breaches.append(
            SLOBreach(
                metric="error_rate",
                threshold=spec.max_error_rate,
                actual=error_rate,
                detail=f"Error rate {error_rate:.4f} exceeds budget {spec.max_error_rate:.4f}.",
            )
        )
    if spec.max_p95_cost_usd is not None and p95_cost > spec.max_p95_cost_usd:
        breaches.append(
            SLOBreach(
                metric="p95_cost_usd",
                threshold=spec.max_p95_cost_usd,
                actual=p95_cost,
                detail=f"P95 cost ${p95_cost:.6f} exceeds ${spec.max_p95_cost_usd:.6f}.",
            )
        )

    return SLOReport(
        target=label,
        total_calls=total_calls,
        error_rate=error_rate,
        p50_latency_ms=p50_lat,
        p90_latency_ms=p90_lat,
        p95_latency_ms=p95_lat,
        p99_latency_ms=p99_lat,
        p95_ttft_ms=p95_ttft,
        p10_tps=p10_tps,
        p95_cost_usd=p95_cost,
        breaches=tuple(breaches),
        passed=(len(breaches) == 0),
    )


def render_slo_text(report: SLOReport) -> str:
    """Render plain-text summary of an SLOReport."""
    badge = "PASS" if report.passed else "BREACH"
    ttft_s = f"{report.p95_ttft_ms:.1f}ms" if report.p95_ttft_ms is not None else "n/a"
    tps_s = f"{report.p10_tps:.1f}" if report.p10_tps is not None else "n/a"
    lines = [
        f"SLO Evaluation [{badge}]: {report.target}",
        f"  Calls: {report.total_calls} | Error rate: {report.error_rate:.4f}",
        (
            f"  Latency: P50={report.p50_latency_ms:.1f}ms P90={report.p90_latency_ms:.1f}ms "
            f"P95={report.p95_latency_ms:.1f}ms P99={report.p99_latency_ms:.1f}ms"
        ),
        (f"  P95 TTFT: {ttft_s} | P10 TPS: {tps_s} | P95 Cost: ${report.p95_cost_usd:.6f}"),
    ]
    for b in report.breaches:
        lines.append(f"    - [{b.metric}] {b.detail}")
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_slo_markdown(report: SLOReport) -> str:
    """Render GitHub-Flavored Markdown table for an SLOReport."""
    badge = "PASS" if report.passed else "BREACH"
    lines = [
        f"### SLO Report ({badge}): `{_md_escape(report.target)}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total calls | {report.total_calls} |",
        f"| Error rate | {report.error_rate:.4f} |",
        f"| P50 latency (ms) | {report.p50_latency_ms:.2f} |",
        f"| P95 latency (ms) | {report.p95_latency_ms:.2f} |",
        f"| P99 latency (ms) | {report.p99_latency_ms:.2f} |",
        f"| P95 cost (USD) | ${report.p95_cost_usd:.6f} |",
    ]
    if report.breaches:
        lines.extend(["", "#### SLO Breaches"])
        for b in report.breaches:
            lines.append(f"- `{b.metric}`: {b.detail}")
    return "\n".join(lines)


def run_slo_cli(
    target: Path,
    *,
    max_p50_ms: float | None = None,
    max_p95_ms: float | None = None,
    max_p99_ms: float | None = None,
    max_p95_ttft_ms: float | None = None,
    min_p10_tps: float | None = None,
    max_error_rate: float | None = None,
    max_p95_cost: float | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape slo` CLI subcommand."""
    spec = SLOSpec(
        max_p50_latency_ms=max_p50_ms,
        max_p95_latency_ms=max_p95_ms,
        max_p99_latency_ms=max_p99_ms,
        max_p95_ttft_ms=max_p95_ttft_ms,
        min_p10_tps=min_p10_tps,
        max_error_rate=max_error_rate,
        max_p95_cost_usd=max_p95_cost,
    )
    report = evaluate_slo(target, spec, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_slo_markdown(report)
    else:
        rendered = render_slo_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report.passed else 1

"""Offline HTML5 and inline SVG executive suite operations dashboard generator."""

from __future__ import annotations

import html
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.doctor import _evaluate_doctor
from rhinotape.guardrails import scan_guardrails
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd
from rhinotape.slo import percentile

__all__ = [
    "CassetteDashboardRow",
    "SuiteDashboardSummary",
    "build_suite_dashboard_summary",
    "render_suite_dashboard_html",
]


@dataclass(frozen=True)
class CassetteDashboardRow:
    """Operational telemetry row for one cassette file inside the suite dashboard."""

    name: str
    calls: int
    error_calls: int
    p95_latency_ms: float
    cost_usd: float
    guardrail_findings: int
    status: str  # "healthy" | "warning" | "critical"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "calls": self.calls,
            "error_calls": self.error_calls,
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "cost_usd": round(self.cost_usd, 8),
            "guardrail_findings": self.guardrail_findings,
            "status": self.status,
        }


@dataclass(frozen=True)
class SuiteDashboardSummary:
    """Aggregated suite KPIs, readiness scorecard, model breakdowns, and cassette health rows."""

    target: str
    total_cassettes: int
    total_calls: int
    total_errors: int
    total_cost_usd: float
    p95_latency_ms: float
    readiness_score: float
    readiness_grade: str
    cost_by_model: dict[str, float]
    calls_by_model: dict[str, int]
    cassettes: tuple[CassetteDashboardRow, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_cassettes": self.total_cassettes,
            "total_calls": self.total_calls,
            "total_errors": self.total_errors,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "readiness_score": round(self.readiness_score, 2),
            "readiness_grade": self.readiness_grade,
            "cost_by_model": {k: round(v, 8) for k, v in self.cost_by_model.items()},
            "calls_by_model": dict(self.calls_by_model),
            "cassettes": [c.to_dict() for c in self.cassettes],
        }


def _interaction_cost_usd(inter: Interaction) -> float:
    if inter.llm.model:
        est = estimate_cost_usd(
            inter.llm.model,
            inter.llm.usage.input_tokens,
            inter.llm.usage.output_tokens,
            cached_input_tokens=inter.llm.usage.cached_input_tokens,
            cache_creation_tokens=inter.llm.usage.cache_creation_tokens,
        )
        if math.isfinite(est) and est > 0.0:
            return est
    fallback = inter.llm.estimated_cost_usd
    if math.isfinite(fallback) and fallback > 0.0:
        return float(fallback)
    return 0.0


def build_suite_dashboard_summary(
    target: Path | str,
    *,
    encryption_key: str | None = None,
) -> SuiteDashboardSummary:
    """Aggregate suite-wide cost, latency, guardrails, and readiness score for a path."""
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Dashboard target not found: {path}")

    files = [path] if path.is_file() else sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")

    cassettes = [Cassette.load(fpath, encryption_key=encryption_key) for fpath in files]

    cost_by_model: dict[str, float] = defaultdict(float)
    calls_by_model: Counter[str] = Counter()
    all_latencies: list[float] = []
    rows: list[CassetteDashboardRow] = []
    total_calls = 0
    total_errors = 0
    total_cost = 0.0
    total_guard_hits = 0

    for fpath, cas in zip(files, cassettes, strict=True):
        c_calls = len(cas.interactions)
        c_errors = 0
        c_lats: list[float] = []
        c_cost = 0.0

        for inter in cas.interactions:
            total_calls += 1
            if inter.response.status_code >= 400:
                c_errors += 1
                total_errors += 1
            if math.isfinite(inter.latency_ms):
                lat = float(inter.latency_ms)
                c_lats.append(lat)
                all_latencies.append(lat)
            cost = _interaction_cost_usd(inter)
            c_cost += cost
            total_cost += cost
            model_name = inter.llm.model or "unknown"
            calls_by_model[model_name] += 1
            cost_by_model[model_name] += cost

        c_p95 = percentile(c_lats, 95.0) if c_lats else 0.0
        findings = len(scan_guardrails(cas).findings)
        total_guard_hits += findings
        if c_errors > 0 or findings > 0:
            status = "critical"
        elif c_p95 > 5000.0:
            status = "warning"
        else:
            status = "healthy"

        rows.append(
            CassetteDashboardRow(
                name=fpath.name,
                calls=c_calls,
                error_calls=c_errors,
                p95_latency_ms=c_p95,
                cost_usd=c_cost,
                guardrail_findings=findings,
                status=status,
            )
        )

    doc = _evaluate_doctor(
        str(path),
        cassettes,
        guardrail_findings_total=total_guard_hits,
    )

    suite_p95 = percentile(all_latencies, 95.0) if all_latencies else 0.0
    sorted_models = sorted(
        calls_by_model.keys(),
        key=lambda m: (-cost_by_model[m], -calls_by_model[m], m),
    )

    return SuiteDashboardSummary(
        target=str(path),
        total_cassettes=len(rows),
        total_calls=total_calls,
        total_errors=total_errors,
        total_cost_usd=total_cost,
        p95_latency_ms=suite_p95,
        readiness_score=doc.overall_score,
        readiness_grade=doc.grade,
        cost_by_model={m: cost_by_model[m] for m in sorted_models},
        calls_by_model={m: calls_by_model[m] for m in sorted_models},
        cassettes=tuple(rows),
    )


def _render_horizontal_bar_svg(
    items: list[tuple[str, float, str]],
    *,
    bar_color: str,
    aria_label: str,
) -> str:
    row_h = 28
    pad_top = 12
    label_w = 260
    bar_max_w = 260
    width = 680
    height = max(56, pad_top * 2 + row_h * max(1, len(items)))
    max_val = max((val for _, val, _ in items), default=0.0)
    if max_val <= 0.0:
        max_val = 1.0

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        f'role="img" aria-label="{html.escape(aria_label, quote=True)}">'
    ]
    if not items:
        parts.append(
            '<text x="12" y="32" fill="#94a3b8" font-size="13">No telemetry recorded.</text>'
        )
        parts.append("</svg>")
        return "".join(parts)

    for idx, (label, val, value_text) in enumerate(items):
        y = pad_top + idx * row_h
        bar_w = max(2.0, (val / max_val) * bar_max_w) if val > 0.0 else 2.0
        clipped = f"{label[:37]}..." if len(label) > 40 else label
        safe_label = html.escape(clipped, quote=True)
        safe_full = html.escape(label, quote=True)
        safe_val = html.escape(value_text, quote=True)
        parts.append("<g>")
        parts.append(f"<title>{safe_full}: {safe_val}</title>")
        parts.append(
            f'<text x="4" y="{y + 16}" fill="#e2e8f0" font-size="12" '
            f'font-family="ui-monospace, monospace">{safe_label}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y + 4}" width="{bar_w:.1f}" height="16" rx="4" '
            f'fill="{html.escape(bar_color, quote=True)}" />'
        )
        parts.append(
            f'<text x="{label_w + bar_w + 8:.1f}" y="{y + 16}" fill="#cbd5e1" '
            f'font-size="12">{safe_val}</text>'
        )
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def render_suite_dashboard_html(
    summary: SuiteDashboardSummary,
    *,
    title: str = "rhinotape Suite Operations Dashboard",
) -> str:
    """Render an offline HTML5 + inline SVG executive suite dashboard (XSS-escaped)."""
    safe_title = html.escape(title, quote=True)
    safe_target = html.escape(summary.target, quote=True)
    safe_grade = html.escape(summary.readiness_grade, quote=True)

    model_items = [
        (
            model,
            summary.cost_by_model.get(model, 0.0),
            f"${summary.cost_by_model.get(model, 0.0):.6f} ({calls} calls)",
        )
        for model, calls in summary.calls_by_model.items()
    ]
    latency_items = [
        (
            row.name,
            row.p95_latency_ms,
            f"{row.p95_latency_ms:.1f} ms ({row.calls} calls)",
        )
        for row in summary.cassettes
    ]
    model_svg = _render_horizontal_bar_svg(
        model_items, bar_color="#38bdf8", aria_label="Cost and calls by model"
    )
    latency_svg = _render_horizontal_bar_svg(
        latency_items, bar_color="#818cf8", aria_label="Per-cassette P95 latency"
    )

    row_html: list[str] = []
    for row in summary.cassettes:
        badge_cls = f"badge-{html.escape(row.status, quote=True)}"
        row_html.append(
            "<tr>"
            f"<td><code>{html.escape(row.name, quote=True)}</code></td>"
            f'<td class="num">{row.calls}</td>'
            f'<td class="num">{row.error_calls}</td>'
            f'<td class="num">{row.p95_latency_ms:.1f} ms</td>'
            f'<td class="num">${row.cost_usd:.6f}</td>'
            f'<td class="num">{row.guardrail_findings}</td>'
            f'<td><span class="badge {badge_cls}">'
            f"{html.escape(row.status.upper(), quote=True)}</span></td>"
            "</tr>"
        )

    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8" />',
            '<meta name="viewport" content="width=device-width, initial-scale=1" />',
            f"<title>{safe_title}</title>",
            "<style>",
            ":root { color-scheme: dark; font-family: system-ui, -apple-system, sans-serif; }",
            "body { margin: 0; padding: 24px; background: #0f172a; color: #f8fafc; }",
            "header { margin-bottom: 20px; }",
            "h1 { margin: 0 0 6px 0; font-size: 1.5rem; }",
            ".subtitle { color: #94a3b8; font-size: 0.9rem; }",
            ".kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));"
            " gap: 12px; margin-bottom: 24px; }",
            ".card { background: #1e293b; border: 1px solid #334155; border-radius: 10px;"
            " padding: 14px; }",
            ".kpi-label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; }",
            ".kpi-val { font-size: 1.4rem; font-weight: 700; margin-top: 4px; }",
            ".charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));"
            " gap: 16px; margin-bottom: 24px; }",
            "h2 { margin: 0 0 10px 0; font-size: 1.05rem; color: #e2e8f0; }",
            "table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }",
            "th, td { padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }",
            "th { color: #94a3b8; font-weight: 600; }",
            ".num { text-align: right; font-variant-numeric: tabular-nums; }",
            ".badge { padding: 2px 8px; border-radius: 999px; font-size: 0.75rem;"
            " font-weight: 600; }",
            ".badge-healthy { background: #064e3b; color: #6ee7b7; }",
            ".badge-warning { background: #78350f; color: #fcd34d; }",
            ".badge-critical { background: #7f1d1d; color: #fca5a5; }",
            "</style>",
            "</head>",
            "<body>",
            "<header>",
            f"<h1>{safe_title}</h1>",
            f'<div class="subtitle">Target: <code>{safe_target}</code></div>',
            "</header>",
            '<section class="kpis">',
            '<div class="card"><div class="kpi-label">Cassettes</div>'
            f'<div class="kpi-val">{summary.total_cassettes}</div></div>',
            '<div class="card"><div class="kpi-label">Total Calls</div>'
            f'<div class="kpi-val">{summary.total_calls}</div></div>',
            '<div class="card"><div class="kpi-label">HTTP Errors</div>'
            f'<div class="kpi-val">{summary.total_errors}</div></div>',
            '<div class="card"><div class="kpi-label">Total Cost</div>'
            f'<div class="kpi-val">${summary.total_cost_usd:.6f}</div></div>',
            '<div class="card"><div class="kpi-label">Suite P95 Latency</div>'
            f'<div class="kpi-val">{summary.p95_latency_ms:.1f} ms</div></div>',
            '<div class="card"><div class="kpi-label">Readiness Score</div>'
            f'<div class="kpi-val">{summary.readiness_score:.1f}/100 ({safe_grade})</div></div>',
            "</section>",
            '<section class="charts">',
            f'<div class="card"><h2>Model Cost &amp; Call Breakdown</h2>{model_svg}</div>',
            f'<div class="card"><h2>Cassette P95 Latency</h2>{latency_svg}</div>',
            "</section>",
            '<section class="card">',
            "<h2>Cassette Operations Health</h2>",
            "<table>",
            '<thead><tr><th>Cassette</th><th class="num">Calls</th>'
            '<th class="num">Errors</th><th class="num">P95 Latency</th>'
            '<th class="num">Cost</th><th class="num">Guardrails</th>'
            "<th>Status</th></tr></thead>",
            f"<tbody>{''.join(row_html)}</tbody>",
            "</table>",
            "</section>",
            "</body>",
            "</html>",
            "",
        ]
    )


def run_dashboard_cli(
    target: Path,
    *,
    output: Path | None = None,
    title: str = "rhinotape Suite Operations Dashboard",
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Build executive suite dashboard summary and write HTML5 or JSON from the CLI."""
    summary = build_suite_dashboard_summary(target, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(summary.to_dict(), indent=2) + "\n"
    else:
        rendered = render_suite_dashboard_html(summary, title=title)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered.rstrip("\n"))
    return 0

"""Cost-quality-latency Pareto frontier analyzer and speculative model cascade simulator."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd
from rhinotape.slo import percentile

__all__ = [
    "CascadeSimulationResult",
    "ModelParetoPoint",
    "ParetoFrontierReport",
    "analyze_model_pareto",
    "render_cascade_markdown",
    "render_cascade_text",
    "simulate_model_cascade",
]


@dataclass(frozen=True)
class ModelParetoPoint:
    """Cost, reliability, latency, and Pareto-optimality profile for one model."""

    model: str
    calls: int
    pass_rate: float
    avg_cost_usd: float
    p95_latency_ms: float
    is_pareto_optimal: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize model Pareto point to a JSON-compatible dict."""
        return {
            "model": self.model,
            "calls": self.calls,
            "pass_rate": round(self.pass_rate, 6),
            "avg_cost_usd": round(self.avg_cost_usd, 8),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "is_pareto_optimal": self.is_pareto_optimal,
        }


@dataclass(frozen=True)
class ParetoFrontierReport:
    """Model cost/quality/latency Pareto frontier analysis report."""

    points: list[ModelParetoPoint]
    pareto_models: list[str]
    dominated_models: list[str]
    recommended_cascade: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize Pareto frontier report to a JSON-compatible dict."""
        return {
            "points": [p.to_dict() for p in self.points],
            "pareto_models": list(self.pareto_models),
            "dominated_models": list(self.dominated_models),
            "recommended_cascade": list(self.recommended_cascade),
        }


@dataclass(frozen=True)
class CascadeSimulationResult:
    """Counterfactual savings and quality report for tiered model cascade routing."""

    baseline_model: str
    cascade_order: list[str]
    total_queries: int
    tier_hits: dict[str, int]
    escalation_count: int
    baseline_cost_usd: float
    cascade_cost_usd: float
    cost_savings_usd: float
    savings_pct: float
    baseline_pass_rate: float
    cascade_pass_rate: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize cascade simulation result to a JSON-compatible dict."""
        return {
            "baseline_model": self.baseline_model,
            "cascade_order": list(self.cascade_order),
            "total_queries": self.total_queries,
            "tier_hits": dict(self.tier_hits),
            "escalation_count": self.escalation_count,
            "baseline_cost_usd": round(self.baseline_cost_usd, 8),
            "cascade_cost_usd": round(self.cascade_cost_usd, 8),
            "cost_savings_usd": round(self.cost_savings_usd, 8),
            "savings_pct": round(self.savings_pct, 4),
            "baseline_pass_rate": round(self.baseline_pass_rate, 6),
            "cascade_pass_rate": round(self.cascade_pass_rate, 6),
        }


TargetInput = Cassette | Path | str | Sequence[Cassette | Path | str]


def _resolve_single_target(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Model cascade target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _collect_interactions(
    target: TargetInput,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Interaction]:
    cassettes: list[Cassette] = []
    if isinstance(target, (Cassette, Path, str)):
        cassettes.extend(_resolve_single_target(target, encryption_key=encryption_key))
    else:
        items = list(target)
        if not items:
            raise ValueError("target sequence cannot be empty")
        for item in items:
            cassettes.extend(_resolve_single_target(item, encryption_key=encryption_key))
    out: list[Interaction] = []
    for cas in cassettes:
        out.extend(cas.interactions)
    return out


def _extract_model_name(inter: Interaction) -> str | None:
    if inter.llm.model:
        return inter.llm.model
    body = inter.request.body
    if isinstance(body, Mapping) and isinstance(body.get("model"), str):
        raw = str(body["model"]).strip()
        if raw:
            return raw
    return None


def _interaction_cost_usd(inter: Interaction, model: str) -> float:
    if inter.llm.estimated_cost_usd > 0.0:
        return float(inter.llm.estimated_cost_usd)
    usage = inter.llm.usage
    return float(
        estimate_cost_usd(
            model,
            usage.input_tokens,
            usage.output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
        )
    )


def _is_truncated_response(inter: Interaction) -> bool:
    resp_body = inter.response.body
    if not isinstance(resp_body, Mapping):
        return False
    stop_reason = resp_body.get("stop_reason")
    if isinstance(stop_reason, str) and stop_reason == "max_tokens":
        return True
    choices = resp_body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        if choices[0].get("finish_reason") in {"length", "content_filter"}:
            return True
    return False


def _has_invalid_json_format(inter: Interaction) -> bool:
    req_body = inter.request.body
    if not isinstance(req_body, Mapping):
        return False
    fmt = req_body.get("response_format")
    if not isinstance(fmt, Mapping) or fmt.get("type") not in {"json_object", "json_schema"}:
        return False
    text = inter.llm.text.strip()
    if not text:
        return True
    try:
        json.loads(text)
    except ValueError:
        return True
    return False


def _evaluate_outcome(inter: Interaction) -> tuple[bool, bool, bool, bool]:
    """Return `(passed, is_error, is_empty, is_truncated)` for one recorded interaction."""
    status_ok = 200 <= inter.response.status_code < 400
    body_error = isinstance(inter.response.body, Mapping) and bool(inter.response.body.get("error"))
    is_error = (not status_ok) or body_error
    is_empty = not (inter.llm.text.strip() or inter.llm.tool_calls)
    is_truncated = _is_truncated_response(inter)
    bad_json = _has_invalid_json_format(inter)
    passed = not (is_error or is_empty or is_truncated or bad_json)
    return passed, is_error, is_empty, is_truncated


def _query_key(inter: Interaction) -> str:
    body = inter.request.body
    if isinstance(body, Mapping):
        if isinstance(body.get("messages"), list):
            return "msgs:" + json.dumps(body["messages"], sort_keys=True, ensure_ascii=False)
        for field in ("prompt", "input"):
            if isinstance(body.get(field), str):
                return f"{field}:{body[field]}"
    return f"fp:{inter.request.fingerprint}"


def analyze_model_pareto(
    target: TargetInput,
    *,
    encryption_key: str | bytes | None = None,
) -> ParetoFrontierReport:
    """Compute per-model pass rate, average cost, p95 latency, and Pareto frontier."""
    interactions = _collect_interactions(target, encryption_key=encryption_key)
    grouped: dict[str, list[Interaction]] = defaultdict(list)
    for inter in interactions:
        model = _extract_model_name(inter)
        if model is not None:
            grouped[model].append(inter)

    raw_stats: list[tuple[str, int, float, float, float]] = []
    for model, items in sorted(grouped.items()):
        calls = len(items)
        passes = sum(1 for item in items if _evaluate_outcome(item)[0])
        costs = [_interaction_cost_usd(item, model) for item in items]
        latencies = [float(item.latency_ms) for item in items]
        raw_stats.append(
            (
                model,
                calls,
                passes / calls,
                sum(costs) / calls,
                percentile(latencies, 95.0),
            )
        )

    points: list[ModelParetoPoint] = []
    pareto_models: list[str] = []
    dominated_models: list[str] = []

    for idx, (model, calls, pass_rate, avg_cost, p95_lat) in enumerate(raw_stats):
        dominated = False
        for jdx, (_other_m, _oc, other_pass, other_cost, other_lat) in enumerate(raw_stats):
            if idx == jdx:
                continue
            no_worse = other_cost <= avg_cost and other_pass >= pass_rate and other_lat <= p95_lat
            strictly_better = other_cost < avg_cost or other_pass > pass_rate or other_lat < p95_lat
            if no_worse and strictly_better:
                dominated = True
                break

        pt = ModelParetoPoint(
            model=model,
            calls=calls,
            pass_rate=pass_rate,
            avg_cost_usd=avg_cost,
            p95_latency_ms=p95_lat,
            is_pareto_optimal=not dominated,
        )
        points.append(pt)
        if pt.is_pareto_optimal:
            pareto_models.append(model)
        else:
            dominated_models.append(model)

    points.sort(key=lambda p: (p.avg_cost_usd, -p.pass_rate, p.p95_latency_ms, p.model))
    pareto_sorted = [p.model for p in points if p.is_pareto_optimal]
    dominated_sorted = [p.model for p in points if not p.is_pareto_optimal]
    return ParetoFrontierReport(
        points=points,
        pareto_models=pareto_sorted,
        dominated_models=dominated_sorted,
        recommended_cascade=list(pareto_sorted),
    )


def simulate_model_cascade(
    target: TargetInput,
    *,
    cascade_order: Sequence[str],
    baseline_model: str | None = None,
    escalate_on_empty: bool = True,
    escalate_on_error: bool = True,
    escalate_on_truncation: bool = True,
    encryption_key: str | bytes | None = None,
) -> CascadeSimulationResult:
    """Simulate tiered fallback cascade routing across recorded equivalent queries."""
    tiers = [str(m).strip() for m in cascade_order if str(m).strip()]
    if not tiers:
        raise ValueError("cascade_order must contain at least one non-empty model name.")
    baseline = (baseline_model or tiers[-1]).strip()
    if not baseline:
        raise ValueError("baseline_model must be a non-empty model name.")

    interactions = _collect_interactions(target, encryption_key=encryption_key)
    by_query: dict[str, dict[str, Interaction]] = {}
    for inter in interactions:
        model = _extract_model_name(inter)
        if model is None:
            continue
        qkey = _query_key(inter)
        by_query.setdefault(qkey, {})[model] = inter

    tier_hits: dict[str, int] = {m: 0 for m in tiers}
    escalation_count = 0
    baseline_cost = 0.0
    cascade_cost = 0.0
    baseline_passes = 0
    cascade_passes = 0
    total_queries = 0

    for query_map in by_query.values():
        if not any(m in query_map for m in tiers):
            continue
        total_queries += 1

        base_inter = query_map.get(baseline)
        if base_inter is None:
            for fallback_m in reversed(tiers):
                if fallback_m in query_map:
                    base_inter = query_map[fallback_m]
                    break
        if base_inter is not None:
            base_model_name = _extract_model_name(base_inter) or baseline
            baseline_cost += _interaction_cost_usd(base_inter, base_model_name)
            if _evaluate_outcome(base_inter)[0]:
                baseline_passes += 1

        for idx, tier_model in enumerate(tiers):
            is_last = idx == len(tiers) - 1
            tier_inter = query_map.get(tier_model)
            if tier_inter is None:
                if not is_last:
                    escalation_count += 1
                continue

            cascade_cost += _interaction_cost_usd(tier_inter, tier_model)
            passed, is_err, is_empty, is_trunc = _evaluate_outcome(tier_inter)
            should_escalate = (
                (escalate_on_error and is_err)
                or (escalate_on_empty and is_empty)
                or (escalate_on_truncation and is_trunc)
                or _has_invalid_json_format(tier_inter)
            )
            if should_escalate and not is_last:
                escalation_count += 1
                continue

            tier_hits[tier_model] += 1
            if passed:
                cascade_passes += 1
            break

    savings = baseline_cost - cascade_cost
    savings_pct = (savings / baseline_cost * 100.0) if baseline_cost > 0.0 else 0.0
    base_rate = baseline_passes / total_queries if total_queries else 0.0
    casc_rate = cascade_passes / total_queries if total_queries else 0.0
    return CascadeSimulationResult(
        baseline_model=baseline,
        cascade_order=tiers,
        total_queries=total_queries,
        tier_hits=tier_hits,
        escalation_count=escalation_count,
        baseline_cost_usd=baseline_cost,
        cascade_cost_usd=cascade_cost,
        cost_savings_usd=savings,
        savings_pct=savings_pct,
        baseline_pass_rate=base_rate,
        cascade_pass_rate=casc_rate,
    )


def render_cascade_text(
    report: ParetoFrontierReport | CascadeSimulationResult,
    simulation: CascadeSimulationResult | None = None,
) -> str:
    """Format Pareto frontier and/or cascade simulation results as plain text."""
    lines: list[str] = []
    if isinstance(report, ParetoFrontierReport):
        lines.append("Model Pareto Frontier & Cascade Router")
        lines.append(f"  Models Analyzed     : {len(report.points)}")
        lines.append(f"  Pareto Optimal      : {', '.join(report.pareto_models) or 'none'}")
        lines.append(f"  Dominated           : {', '.join(report.dominated_models) or 'none'}")
        lines.append(f"  Recommended Cascade : {' -> '.join(report.recommended_cascade) or 'none'}")
        for pt in report.points:
            tag = "PARETO" if pt.is_pareto_optimal else "DOMINATED"
            lines.append(
                f"  - {pt.model} [{tag}]: calls={pt.calls}, pass={pt.pass_rate:.1%}, "
                f"avg_cost=${pt.avg_cost_usd:.6f}, p95={pt.p95_latency_ms:.1f}ms"
            )
    sim = report if isinstance(report, CascadeSimulationResult) else simulation
    if sim is not None:
        if lines:
            lines.append("")
        lines.extend(
            [
                f"Cascade Simulation ({' -> '.join(sim.cascade_order)})",
                f"  Baseline Model   : {sim.baseline_model} "
                f"(pass={sim.baseline_pass_rate:.1%}, cost=${sim.baseline_cost_usd:.6f})",
                f"  Cascade Result   : pass={sim.cascade_pass_rate:.1%}, "
                f"cost=${sim.cascade_cost_usd:.6f}",
                f"  Savings          : ${sim.cost_savings_usd:.6f} ({sim.savings_pct:.1f}%)",
                f"  Escalations      : {sim.escalation_count} across {sim.total_queries} queries",
            ]
        )
    return "\n".join(lines)


def render_cascade_markdown(
    report: ParetoFrontierReport | CascadeSimulationResult,
    simulation: CascadeSimulationResult | None = None,
) -> str:
    """Format Pareto frontier and/or cascade simulation results as Markdown."""
    lines: list[str] = []
    if isinstance(report, ParetoFrontierReport):
        pareto_str = ", ".join(f"`{m}`" for m in report.pareto_models) or "_none_"
        rec_str = " -> ".join(f"`{m}`" for m in report.recommended_cascade) or "_none_"
        lines.extend(
            [
                "## Model Pareto Frontier & Cascade Analysis",
                "",
                f"- **Pareto Optimal Models**: {pareto_str}",
                f"- **Recommended Cascade**: {rec_str}",
                "",
                "| Model | Calls | Pass Rate | Avg Cost (USD) | P95 Latency (ms) | Status |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for pt in report.points:
            tag = "`PARETO`" if pt.is_pareto_optimal else "`DOMINATED`"
            lines.append(
                f"| `{pt.model}` | {pt.calls} | {pt.pass_rate:.1%} | "
                f"${pt.avg_cost_usd:.6f} | {pt.p95_latency_ms:.1f} | {tag} |"
            )
    sim = report if isinstance(report, CascadeSimulationResult) else simulation
    if sim is not None:
        if lines:
            lines.append("")
        lines.extend(
            [
                "### Speculative Cascade Simulation",
                "",
                f"- **Cascade Order**: {' -> '.join(f'`{m}`' for m in sim.cascade_order)}",
                f"- **Baseline (`{sim.baseline_model}`)**: cost=${sim.baseline_cost_usd:.6f}, "
                f"pass={sim.baseline_pass_rate:.1%}",
                f"- **Cascade**: cost=${sim.cascade_cost_usd:.6f}, "
                f"pass={sim.cascade_pass_rate:.1%}",
                f"- **Net Savings**: ${sim.cost_savings_usd:.6f} ({sim.savings_pct:.1f}%)",
                f"- **Escalations**: {sim.escalation_count} / {sim.total_queries} queries",
            ]
        )
    return "\n".join(lines)


def run_cascade_sim_cli(
    targets: Sequence[Path],
    *,
    order: str | None = None,
    baseline: str | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run model Pareto analysis and optional cascade simulation via CLI."""
    try:
        frontier = analyze_model_pareto(targets, encryption_key=encryption_key)
        sim: CascadeSimulationResult | None = None
        if order is not None:
            cascade_order = [part.strip() for part in order.split(",") if part.strip()]
            sim = simulate_model_cascade(
                targets,
                cascade_order=cascade_order,
                baseline_model=baseline,
                encryption_key=encryption_key,
            )
        elif frontier.recommended_cascade:
            sim = simulate_model_cascade(
                targets,
                cascade_order=frontier.recommended_cascade,
                baseline_model=baseline,
                encryption_key=encryption_key,
            )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        payload: dict[str, Any] = {"pareto": frontier.to_dict()}
        if sim is not None:
            payload["simulation"] = sim.to_dict()
        rendered = json.dumps(payload, indent=2)
    elif as_markdown:
        rendered = render_cascade_markdown(frontier, sim)
    else:
        rendered = render_cascade_text(frontier, sim)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)
    return 0

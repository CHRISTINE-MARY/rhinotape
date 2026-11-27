"""Guardrail overhead, latency tax, block-rate ROI, and parallelization profiler."""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import estimate_cost_usd
from rhinotape.slo import percentile

__all__ = [
    "GuardrailStageMetrics",
    "GuardrailTaxReport",
    "analyze_guardrail_tax",
    "render_guardrail_tax_markdown",
    "render_guardrail_tax_text",
]

_GUARDRAIL_PATH_RE = re.compile(
    r"(?i)(?:/moderations\b|/guardrail|/content-safety|/prompt-shield|/classify|/safety)"
)
_GUARDRAIL_MODEL_RE = re.compile(
    r"(?i)(?:omni-moderation|text-moderation|llama-guard|shieldgemma|lakera|nemoguard)"
)
_GUARDRAIL_HEADER_ROLES = frozenset({"guardrail", "moderation", "judge", "shield"})


@dataclass(frozen=True)
class GuardrailStageMetrics:
    """Latency, cost, and block-rate metrics for a single guardrail stage."""

    name: str
    calls: int
    blocks: int
    total_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize guardrail stage metrics to a JSON-compatible dict."""
        return {
            "name": self.name,
            "calls": self.calls,
            "blocks": self.blocks,
            "total_cost_usd": round(self.total_cost_usd, 8),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
        }


@dataclass(frozen=True)
class GuardrailTaxReport:
    """Aggregated guardrail latency tax, cost tax, block ROI, and budget report."""

    total_calls: int
    primary_calls: int
    guardrail_calls: int
    blocked_calls: int
    block_rate: float
    primary_cost_usd: float
    guardrail_cost_usd: float
    cost_tax_pct: float
    primary_latency_ms: float
    guardrail_latency_ms: float
    latency_tax_pct: float
    p95_guardrail_latency_ms: float
    parallelizable_ms_saved: float
    stages: list[GuardrailStageMetrics]
    breaches: list[str]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize guardrail tax report to a JSON-compatible dict."""
        return {
            "total_calls": self.total_calls,
            "primary_calls": self.primary_calls,
            "guardrail_calls": self.guardrail_calls,
            "blocked_calls": self.blocked_calls,
            "block_rate": round(self.block_rate, 6),
            "primary_cost_usd": round(self.primary_cost_usd, 8),
            "guardrail_cost_usd": round(self.guardrail_cost_usd, 8),
            "cost_tax_pct": round(self.cost_tax_pct, 4),
            "primary_latency_ms": round(self.primary_latency_ms, 2),
            "guardrail_latency_ms": round(self.guardrail_latency_ms, 2),
            "latency_tax_pct": round(self.latency_tax_pct, 4),
            "p95_guardrail_latency_ms": round(self.p95_guardrail_latency_ms, 2),
            "parallelizable_ms_saved": round(self.parallelizable_ms_saved, 2),
            "stages": [s.to_dict() for s in self.stages],
            "breaches": list(self.breaches),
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
        raise TapeNotFoundError(f"Guardrail tax target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_model_name(inter: Interaction) -> str | None:
    if inter.llm.model:
        return inter.llm.model
    body = inter.request.body
    if isinstance(body, Mapping) and isinstance(body.get("model"), str):
        raw = str(body["model"]).strip()
        if raw:
            return raw
    return None


def _get_header(headers: Mapping[str, str], name: str) -> str | None:
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return v
    return None


def _is_guardrail_interaction(inter: Interaction, custom_models: frozenset[str] | None) -> bool:
    role_hdr = _get_header(inter.request.headers, "x-rhinotape-role")
    if role_hdr is not None and role_hdr.strip().lower() in _GUARDRAIL_HEADER_ROLES:
        return True
    req_path = urlsplit(inter.request.url).path
    if _GUARDRAIL_PATH_RE.search(req_path) is not None:
        return True
    model = _extract_model_name(inter)
    if model is not None:
        if custom_models is not None and model.lower() in custom_models:
            return True
        if _GUARDRAIL_MODEL_RE.search(model) is not None:
            return True
    return False


def _is_primary_interaction(inter: Interaction) -> bool:
    return inter.llm.provider != "unknown" or inter.llm.model is not None


def _is_blocked_guardrail(inter: Interaction) -> bool:
    if inter.response.status_code in {400, 403, 422}:
        return True
    body = inter.response.body
    if isinstance(body, Mapping):
        if body.get("flagged") is True:
            return True
        action = str(body.get("action") or "").strip().upper()
        if action in {"BLOCKED", "GUARDRAIL_INTERVENED"}:
            return True
        results = body.get("results")
        if isinstance(results, list):
            for entry in results:
                if isinstance(entry, Mapping) and entry.get("flagged") is True:
                    return True
    reply = inter.llm.text.strip().upper()
    return reply.startswith("UNSAFE")


def _interaction_cost_usd(inter: Interaction, model: str | None) -> float:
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


def _validate_pct(name: str, val: float | None) -> None:
    if val is None:
        return
    if isinstance(val, bool) or not math.isfinite(val) or not (0.0 <= val <= 100.0):
        raise ValueError(f"{name} must be a finite percentage in [0.0, 100.0], got {val!r}")


def analyze_guardrail_tax(
    cassette: Cassette | Path | str,
    *,
    guardrail_models: Sequence[str] | None = None,
    max_latency_tax_pct: float | None = None,
    max_cost_tax_pct: float | None = None,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> GuardrailTaxReport:
    """Profile guardrail latency tax, cost tax, block ROI, and pre-flight overlap savings."""
    _validate_pct("max_latency_tax_pct", max_latency_tax_pct)
    _validate_pct("max_cost_tax_pct", max_cost_tax_pct)

    custom_models = (
        frozenset(m.strip().lower() for m in guardrail_models if m.strip())
        if guardrail_models is not None
        else None
    )
    if guardrail_models is not None and not custom_models:
        raise ValueError("guardrail_models cannot be empty when specified.")

    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    primary_calls = 0
    guardrail_calls = 0
    blocked_calls = 0
    primary_cost = 0.0
    guardrail_cost = 0.0
    primary_lat = 0.0
    guardrail_lat = 0.0
    parallelizable_ms = 0.0
    all_guardrail_latencies: list[float] = []
    stage_data: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "blocks": 0, "cost": 0.0, "latencies": []}
    )

    for item in cassettes:
        pending_pre_guardrail_ms = 0.0

        for inter in item.interactions:
            model = _extract_model_name(inter)
            cost = _interaction_cost_usd(inter, model)
            lat = max(0.0, float(inter.latency_ms))

            if _is_guardrail_interaction(inter, custom_models):
                guardrail_calls += 1
                guardrail_cost += cost
                guardrail_lat += lat
                all_guardrail_latencies.append(lat)
                blocked = _is_blocked_guardrail(inter)
                if blocked:
                    blocked_calls += 1
                    pending_pre_guardrail_ms = 0.0
                else:
                    pending_pre_guardrail_ms += lat

                stage_name = model or urlsplit(inter.request.url).path or "guardrail"
                bucket = stage_data[stage_name]
                bucket["calls"] += 1
                if blocked:
                    bucket["blocks"] += 1
                bucket["cost"] += cost
                bucket["latencies"].append(lat)
            elif _is_primary_interaction(inter):
                primary_calls += 1
                primary_cost += cost
                primary_lat += lat
                if pending_pre_guardrail_ms > 0.0:
                    parallelizable_ms += pending_pre_guardrail_ms
                    pending_pre_guardrail_ms = 0.0
            else:
                pending_pre_guardrail_ms = 0.0

    stages: list[GuardrailStageMetrics] = []
    for name in sorted(stage_data):
        b = stage_data[name]
        lats: list[float] = b["latencies"]
        calls = int(b["calls"])
        stages.append(
            GuardrailStageMetrics(
                name=name,
                calls=calls,
                blocks=int(b["blocks"]),
                total_cost_usd=float(b["cost"]),
                avg_latency_ms=sum(lats) / calls if calls else 0.0,
                p95_latency_ms=percentile(lats, 95.0),
            )
        )

    total_calls = primary_calls + guardrail_calls
    total_cost = primary_cost + guardrail_cost
    total_lat = primary_lat + guardrail_lat
    block_rate = blocked_calls / guardrail_calls if guardrail_calls else 0.0
    cost_tax_pct = (guardrail_cost / total_cost * 100.0) if total_cost > 0.0 else 0.0
    latency_tax_pct = (guardrail_lat / total_lat * 100.0) if total_lat > 0.0 else 0.0
    p95_gr = percentile(all_guardrail_latencies, 95.0)

    breaches: list[str] = []
    if max_latency_tax_pct is not None and latency_tax_pct > max_latency_tax_pct:
        breaches.append(
            f"Guardrail latency tax {latency_tax_pct:.2f}% exceeds budget "
            f"{max_latency_tax_pct:.2f}%."
        )
    if max_cost_tax_pct is not None and cost_tax_pct > max_cost_tax_pct:
        breaches.append(
            f"Guardrail cost tax {cost_tax_pct:.2f}% exceeds budget {max_cost_tax_pct:.2f}%."
        )

    passed = True if warn_only else len(breaches) == 0
    return GuardrailTaxReport(
        total_calls=total_calls,
        primary_calls=primary_calls,
        guardrail_calls=guardrail_calls,
        blocked_calls=blocked_calls,
        block_rate=block_rate,
        primary_cost_usd=primary_cost,
        guardrail_cost_usd=guardrail_cost,
        cost_tax_pct=cost_tax_pct,
        primary_latency_ms=primary_lat,
        guardrail_latency_ms=guardrail_lat,
        latency_tax_pct=latency_tax_pct,
        p95_guardrail_latency_ms=p95_gr,
        parallelizable_ms_saved=parallelizable_ms,
        stages=stages,
        breaches=breaches,
        passed=passed,
    )


def render_guardrail_tax_text(report: GuardrailTaxReport) -> str:
    """Format GuardrailTaxReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Guardrail Latency & Cost Tax Profiler: {status}",
        f"  Primary Calls         : {report.primary_calls}",
        f"  Guardrail Calls       : {report.guardrail_calls} "
        f"(blocked={report.blocked_calls}, block_rate={report.block_rate:.1%})",
        f"  Cost Tax              : ${report.guardrail_cost_usd:.6f} / "
        f"${report.primary_cost_usd + report.guardrail_cost_usd:.6f} "
        f"({report.cost_tax_pct:.2f}%)",
        f"  Latency Tax           : {report.guardrail_latency_ms:.1f}ms / "
        f"{report.primary_latency_ms + report.guardrail_latency_ms:.1f}ms "
        f"({report.latency_tax_pct:.2f}%)",
        f"  Guardrail P95 Latency : {report.p95_guardrail_latency_ms:.1f}ms",
        f"  Parallel Savings      : {report.parallelizable_ms_saved:.1f}ms recoverable",
    ]
    for st in report.stages:
        lines.append(
            f"  - {st.name}: calls={st.calls}, blocks={st.blocks}, "
            f"cost=${st.total_cost_usd:.6f}, avg={st.avg_latency_ms:.1f}ms, "
            f"p95={st.p95_latency_ms:.1f}ms"
        )
    for breach in report.breaches:
        lines.append(f"  ! BREACH: {breach}")
    return "\n".join(lines)


def render_guardrail_tax_markdown(report: GuardrailTaxReport) -> str:
    """Format GuardrailTaxReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Guardrail Latency & Cost Tax Profiler: `{status}`",
        "",
        f"- **Primary / Guardrail Calls**: {report.primary_calls} / {report.guardrail_calls} "
        f"(blocked: {report.blocked_calls}, rate: {report.block_rate:.1%})",
        f"- **Cost Tax**: ${report.guardrail_cost_usd:.6f} ({report.cost_tax_pct:.2f}%)",
        f"- **Latency Tax**: {report.guardrail_latency_ms:.1f}ms "
        f"({report.latency_tax_pct:.2f}%, P95={report.p95_guardrail_latency_ms:.1f}ms)",
        f"- **Parallelizable Pre-Flight Savings**: {report.parallelizable_ms_saved:.1f}ms",
    ]
    if report.stages:
        lines.extend(
            [
                "",
                "| Stage | Calls | Blocks | Cost (USD) | Avg (ms) | P95 (ms) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for st in report.stages:
            lines.append(
                f"| `{st.name}` | {st.calls} | {st.blocks} | ${st.total_cost_usd:.6f} | "
                f"{st.avg_latency_ms:.1f} | {st.p95_latency_ms:.1f} |"
            )
    for breach in report.breaches:
        lines.append(f"- **Breach**: {breach}")
    return "\n".join(lines)


def run_guardrail_tax_cli(
    target: Path,
    *,
    guardrail_models: Sequence[str] | None = None,
    max_latency_tax_pct: float | None = None,
    max_cost_tax_pct: float | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run guardrail overhead, latency tax, and block-rate ROI profiler via CLI."""
    try:
        report = analyze_guardrail_tax(
            target,
            guardrail_models=guardrail_models,
            max_latency_tax_pct=max_latency_tax_pct,
            max_cost_tax_pct=max_cost_tax_pct,
            warn_only=warn_only,
            encryption_key=encryption_key,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_guardrail_tax_markdown(report)
    else:
        rendered = render_guardrail_tax_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

"""Prompt prefix-cache opportunity analyzer and FinOps cross-model cost simulator."""

from __future__ import annotations

import bisect
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.pricing import (
    ModelPrice,
    _resolve_model_price,
    estimate_cache_savings_usd,
    estimate_cost_usd,
)

__all__ = [
    "CacheOpportunity",
    "FinOpsReport",
    "ModelCostProjection",
    "analyze_finops",
    "render_finops_markdown",
    "render_finops_text",
]

DEFAULT_CANDIDATE_MODELS: tuple[str, ...] = (
    "gpt-4o-mini",
    "claude-3-5-haiku",
    "gemini-2.5-flash",
    "deepseek-chat",
)


@dataclass(frozen=True)
class CacheOpportunity:
    """Detected static prompt prefix where prompt caching was missed or underutilized."""

    cassette: str
    provider: str
    model: str
    repeated_calls: int
    estimated_prefix_tokens: int
    estimated_unhit_tokens: int
    estimated_savings_usd: float
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "cassette": self.cassette,
            "provider": self.provider,
            "model": self.model,
            "repeated_calls": self.repeated_calls,
            "estimated_prefix_tokens": self.estimated_prefix_tokens,
            "estimated_unhit_tokens": self.estimated_unhit_tokens,
            "estimated_savings_usd": round(self.estimated_savings_usd, 8),
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class ModelCostProjection:
    """Simulated suite cost if recorded token volume were served by a candidate model."""

    model: str
    projected_cost_usd: float
    delta_usd: float
    delta_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "projected_cost_usd": round(self.projected_cost_usd, 8),
            "delta_usd": round(self.delta_usd, 8),
            "delta_pct": None if self.delta_pct is None else round(self.delta_pct, 2),
        }


@dataclass(frozen=True)
class FinOpsReport:
    """Aggregate prompt-caching telemetry, missed savings opportunities, and model projections."""

    cassettes_analyzed: int
    total_calls: int
    total_input_tokens: int
    total_cached_tokens: int
    actual_cache_hit_rate_pct: float
    current_cost_usd: float
    actual_cache_savings_usd: float
    potential_additional_savings_usd: float
    opportunities: list[CacheOpportunity]
    model_projections: list[ModelCostProjection]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cassettes_analyzed": self.cassettes_analyzed,
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "actual_cache_hit_rate_pct": round(self.actual_cache_hit_rate_pct, 2),
            "current_cost_usd": round(self.current_cost_usd, 8),
            "actual_cache_savings_usd": round(self.actual_cache_savings_usd, 8),
            "potential_additional_savings_usd": round(self.potential_additional_savings_usd, 8),
            "opportunities": [opp.to_dict() for opp in self.opportunities],
            "model_projections": [proj.to_dict() for proj in self.model_projections],
        }


def _load_target_cassettes(
    target: str | Path | Sequence[Cassette],
) -> list[tuple[str, Cassette]]:
    if isinstance(target, (str, Path)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"FinOps target not found: {path}")
        if path.is_file():
            return [(path.name, Cassette.load(path))]
        return [
            (f.relative_to(path).as_posix(), Cassette.load(f)) for f in iter_cassette_files(path)
        ]
    if isinstance(target, Sequence):
        items: list[tuple[str, Cassette]] = []
        for idx, c in enumerate(target):
            if not isinstance(c, Cassette):
                raise TypeError(
                    f"Expected Sequence[Cassette], got {type(c).__name__} at index {idx}"
                )
            items.append((c.path.as_posix(), c))
        return items
    raise TypeError(
        f"Expected file/directory path or Sequence[Cassette], got {type(target).__name__}"
    )


def _canonical_prompt_prefix_blob(inter: Interaction) -> str:
    """Serialize ordered prefix segments (system, tools, messages/input/contents) stably."""
    body = inter.request.body
    if isinstance(body, str):
        return body
    if not isinstance(body, dict):
        return ""

    parts: list[str] = []
    for sys_key in ("system", "instructions", "systemInstruction", "system_instruction"):
        if sys_key in body and body[sys_key] is not None:
            parts.append(json.dumps(body[sys_key], sort_keys=True, ensure_ascii=False))
    if body.get("tools"):
        parts.append(json.dumps(body["tools"], sort_keys=True, ensure_ascii=False))

    for seq_key in ("messages", "contents"):
        seq = body.get(seq_key)
        if isinstance(seq, list):
            for item in seq:
                parts.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
    if "input" in body:
        inp = body["input"]
        if isinstance(inp, list):
            for item in inp:
                parts.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
        elif isinstance(inp, str):
            parts.append(inp)
    for single_key in ("prompt", "message"):
        if isinstance(body.get(single_key), str):
            parts.append(str(body[single_key]))
    return "\n".join(parts)


def _shared_prefix_len(a: str, b: str) -> int:
    return len(os.path.commonprefix((a, b)))


def _cache_recommendation(provider: str) -> str:
    norm = provider.lower()
    if norm == "anthropic":
        return "Add cache_control={'type': 'ephemeral'} on static system/tool blocks."
    if norm == "gemini":
        return "Create a Gemini CachedContent entry for the repeated system/context prefix."
    if norm == "bedrock":
        return "Insert cachePoint markers after static system/tool blocks in Converse requests."
    return (
        "Keep static system instructions and tool schemas identical at the start of prompts "
        "to qualify for automatic provider prefix caching."
    )


def analyze_finops(
    target: str | Path | Sequence[Cassette],
    *,
    candidate_models: Sequence[str] = DEFAULT_CANDIDATE_MODELS,
    min_prefix_tokens: int = 1024,
    custom_pricing: Mapping[str, ModelPrice] | None = None,
) -> FinOpsReport:
    """Analyze recorded cassettes for missed prefix-cache savings and cross-model cost deltas."""
    if isinstance(min_prefix_tokens, bool) or min_prefix_tokens < 1:
        raise ValueError(f"min_prefix_tokens must be an integer >= 1, got {min_prefix_tokens!r}")

    loaded = _load_target_cassettes(target)
    pricing_dict: dict[str, ModelPrice] | None = (
        dict(custom_pricing) if custom_pricing is not None else None
    )

    total_calls = 0
    total_input = 0
    total_cached = 0
    current_cost = 0.0
    actual_savings = 0.0
    all_interactions: list[Interaction] = []

    seen_prefixes_by_group: dict[tuple[str, str], list[str]] = defaultdict(list)
    missed_by_bucket: dict[tuple[str, str, str], dict[str, Any]] = {}

    for label, cas in loaded:
        for inter in cas.interactions:
            total_calls += 1
            all_interactions.append(inter)
            u = inter.llm.usage
            total_input += u.input_tokens
            total_cached += u.cached_input_tokens
            call_cost = inter.llm.estimated_cost_usd
            if call_cost == 0.0 and inter.llm.model and (u.input_tokens > 0 or u.output_tokens > 0):
                call_cost = estimate_cost_usd(
                    inter.llm.model,
                    u.input_tokens,
                    u.output_tokens,
                    custom_pricing=pricing_dict,
                    cached_input_tokens=u.cached_input_tokens,
                    cache_creation_tokens=u.cache_creation_tokens,
                )
            if math.isfinite(call_cost):
                current_cost += call_cost

            if u.cached_input_tokens > 0 or u.cache_creation_tokens > 0:
                actual_savings += estimate_cache_savings_usd(
                    inter.llm.model,
                    u.input_tokens,
                    u.output_tokens,
                    custom_pricing=pricing_dict,
                    cached_input_tokens=u.cached_input_tokens,
                    cache_creation_tokens=u.cache_creation_tokens,
                )

            provider = inter.llm.provider or "unknown"
            model_name = inter.llm.model or ""
            blob = _canonical_prompt_prefix_blob(inter)
            if not blob:
                continue
            group_key = (provider, model_name)
            prior_blobs = seen_prefixes_by_group[group_key]
            ins = bisect.bisect_left(prior_blobs, blob)
            best_shared_chars = 0
            if ins > 0:
                best_shared_chars = _shared_prefix_len(prior_blobs[ins - 1], blob)
            if ins < len(prior_blobs):
                right_shared = _shared_prefix_len(prior_blobs[ins], blob)
                if right_shared > best_shared_chars:
                    best_shared_chars = right_shared
            if ins == len(prior_blobs) or prior_blobs[ins] != blob:
                prior_blobs.insert(ins, blob)
            if best_shared_chars <= 0:
                continue

            est_prefix_toks = max(1, best_shared_chars // 4)
            if u.input_tokens > 0:
                est_prefix_toks = min(u.input_tokens, est_prefix_toks)

            if u.cached_input_tokens == 0 and est_prefix_toks >= min_prefix_tokens:
                price = _resolve_model_price(model_name, pricing_dict)
                unit_saving = 0.0
                if price is not None and price.cached_input_per_million is not None:
                    diff = max(0.0, price.input_per_million - price.cached_input_per_million)
                    unit_saving = diff * (est_prefix_toks / 1_000_000.0)
                bucket_key = (label, provider, model_name or "<unknown>")
                slot = missed_by_bucket.setdefault(
                    bucket_key,
                    {
                        "repeated_calls": 0,
                        "max_prefix_tokens": 0,
                        "unhit_tokens": 0,
                        "savings_usd": 0.0,
                    },
                )
                slot["repeated_calls"] += 1
                slot["max_prefix_tokens"] = max(slot["max_prefix_tokens"], est_prefix_toks)
                slot["unhit_tokens"] += est_prefix_toks
                slot["savings_usd"] += unit_saving

    opportunities = [
        CacheOpportunity(
            cassette=cas_label,
            provider=prov,
            model=mod,
            repeated_calls=info["repeated_calls"],
            estimated_prefix_tokens=info["max_prefix_tokens"],
            estimated_unhit_tokens=info["unhit_tokens"],
            estimated_savings_usd=round(info["savings_usd"], 8),
            recommendation=_cache_recommendation(prov),
        )
        for (cas_label, prov, mod), info in sorted(
            missed_by_bucket.items(),
            key=lambda kv: (-kv[1]["savings_usd"], -kv[1]["unhit_tokens"], kv[0]),
        )
    ]
    potential_additional = round(sum(o.estimated_savings_usd for o in opportunities), 8)

    projections: list[ModelCostProjection] = []
    for cand in candidate_models:
        cand_clean = cand.strip()
        if not cand_clean:
            continue
        proj_total = 0.0
        for inter in all_interactions:
            u = inter.llm.usage
            proj_total += estimate_cost_usd(
                cand_clean,
                u.input_tokens,
                u.output_tokens,
                custom_pricing=pricing_dict,
                cached_input_tokens=u.cached_input_tokens,
                cache_creation_tokens=u.cache_creation_tokens,
            )
        delta_usd = proj_total - current_cost
        delta_pct = round((delta_usd / current_cost) * 100.0, 2) if current_cost > 0.0 else None
        projections.append(
            ModelCostProjection(
                model=cand_clean,
                projected_cost_usd=round(proj_total, 8),
                delta_usd=round(delta_usd, 8),
                delta_pct=delta_pct,
            )
        )

    hit_rate = round((total_cached / total_input) * 100.0, 2) if total_input > 0 else 0.0
    return FinOpsReport(
        cassettes_analyzed=len(loaded),
        total_calls=total_calls,
        total_input_tokens=total_input,
        total_cached_tokens=total_cached,
        actual_cache_hit_rate_pct=hit_rate,
        current_cost_usd=round(current_cost, 8),
        actual_cache_savings_usd=round(actual_savings, 8),
        potential_additional_savings_usd=potential_additional,
        opportunities=opportunities,
        model_projections=projections,
    )


def render_finops_text(report: FinOpsReport) -> str:
    """Render a compact terminal report of cache opportunities and model projections."""
    lines = [
        (
            f"FinOps Summary ({report.cassettes_analyzed} cassette(s), "
            f"{report.total_calls} call(s)):"
        ),
        (
            f"  Tokens: input={report.total_input_tokens} cached={report.total_cached_tokens} "
            f"(hit_rate={report.actual_cache_hit_rate_pct:.1f}%)"
        ),
        (
            f"  Cost: ${report.current_cost_usd:.6f} | "
            f"Cache Saved: ${report.actual_cache_savings_usd:.6f} | "
            f"Potential Additional Savings: ${report.potential_additional_savings_usd:.6f}"
        ),
    ]
    if report.opportunities:
        lines.append("  Cache Opportunities:")
        for opp in report.opportunities:
            lines.append(
                f"    - {opp.cassette} [{opp.provider}/{opp.model}] "
                f"calls={opp.repeated_calls} unhit_prefix={opp.estimated_unhit_tokens} "
                f"save=${opp.estimated_savings_usd:.6f}: {opp.recommendation}"
            )
    if report.model_projections:
        lines.append("  Model Cost Projections:")
        for proj in report.model_projections:
            pct_str = "n/a" if proj.delta_pct is None else f"{proj.delta_pct:+.1f}%"
            lines.append(
                f"    - {proj.model:<22} ${proj.projected_cost_usd:.6f} "
                f"(delta={proj.delta_usd:+.6f}, {pct_str})"
            )
    return "\n".join(lines) + "\n"


def render_finops_markdown(report: FinOpsReport) -> str:
    """Render a Markdown FinOps summary table suitable for PR comments."""
    lines = [
        "### rhinotape FinOps & Prompt Cache Analysis",
        "",
        (
            f"**Analyzed:** {report.cassettes_analyzed} cassette(s), "
            f"{report.total_calls} call(s) | "
            f"**Cache Hit Rate:** {report.actual_cache_hit_rate_pct:.1f}% | "
            f"**Current Cost:** ${report.current_cost_usd:.6f} | "
            f"**Potential Cache Savings:** ${report.potential_additional_savings_usd:.6f}"
        ),
        "",
    ]
    if report.opportunities:
        lines.extend(
            [
                (
                    "| Cassette | Provider / Model | Repeat Calls | "
                    "Unhit Prefix Tokens | Est. Savings | Recommendation |"
                ),
                "| :--- | :--- | ---: | ---: | ---: | :--- |",
            ]
        )
        for opp in report.opportunities:
            safe_rec = opp.recommendation.replace("|", "\\|")
            lines.append(
                f"| `{opp.cassette}` | {opp.provider}/{opp.model} | {opp.repeated_calls} | "
                f"{opp.estimated_unhit_tokens} | ${opp.estimated_savings_usd:.6f} | {safe_rec} |"
            )
        lines.append("")

    if report.model_projections:
        lines.extend(
            [
                "| Candidate Model | Projected Cost | Delta vs Current | Change |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for proj in report.model_projections:
            pct_str = "n/a" if proj.delta_pct is None else f"{proj.delta_pct:+.1f}%"
            lines.append(
                f"| `{proj.model}` | ${proj.projected_cost_usd:.6f} | "
                f"${proj.delta_usd:+.6f} | {pct_str} |"
            )
    return "\n".join(lines) + "\n"


def write_finops_output(output: Path, content: str) -> None:
    """Atomically write rendered FinOps report to `output`."""
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=f".{output.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, output)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

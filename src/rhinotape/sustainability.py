"""GreenOps inference energy, water, and regional CO2e carbon footprint estimator."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "GRID_CARBON_INTENSITY_G_PER_KWH",
    "CarbonFootprintReport",
    "ModelEnergyProfile",
    "estimate_carbon_footprint",
    "render_carbon_markdown",
    "render_carbon_text",
]

GRID_CARBON_INTENSITY_G_PER_KWH: dict[str, float] = {
    "global-avg": 475.0,
    "us-east-1": 379.0,
    "us-west-2": 135.0,
    "eu-north-1": 28.0,
    "eu-central-1": 338.0,
    "ap-southeast-1": 408.0,
}

_LIGHTWEIGHT_MARKERS = ("nano", "lite", "micro", "mini", "flash", "haiku", "3b", "8b")
_HEAVY_MARKERS = ("o3", "o1", "reasoner", "opus")


@dataclass(frozen=True)
class ModelEnergyProfile:
    """Energy efficiency tier defining Wh consumed per 1,000 input/output tokens."""

    tier: str
    wh_per_1k_input_tokens: float
    wh_per_1k_output_tokens: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "wh_per_1k_input_tokens": self.wh_per_1k_input_tokens,
            "wh_per_1k_output_tokens": self.wh_per_1k_output_tokens,
        }


_PROFILE_LIGHTWEIGHT = ModelEnergyProfile("lightweight", 0.04, 0.16)
_PROFILE_FRONTIER = ModelEnergyProfile("frontier_standard", 0.15, 0.60)
_PROFILE_HEAVY = ModelEnergyProfile("heavy_reasoning", 0.35, 1.40)


@dataclass(frozen=True)
class CarbonFootprintReport:
    """Estimated energy (Wh), water (mL), and grid-adjusted CO2e footprint summary."""

    target: str
    region: str
    grid_intensity_g_per_kwh: float
    total_calls: int
    total_energy_wh: float
    total_co2e_grams: float
    total_water_ml: float
    cache_saved_co2e_grams: float
    by_model: dict[str, float]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "region": self.region,
            "grid_intensity_g_per_kwh": self.grid_intensity_g_per_kwh,
            "total_calls": self.total_calls,
            "total_energy_wh": round(self.total_energy_wh, 6),
            "total_co2e_grams": round(self.total_co2e_grams, 6),
            "total_water_ml": round(self.total_water_ml, 6),
            "cache_saved_co2e_grams": round(self.cache_saved_co2e_grams, 6),
            "by_model": {k: round(v, 6) for k, v in self.by_model.items()},
            "passed": self.passed,
        }


def _classify_energy_profile(model: str | None) -> ModelEnergyProfile:
    if not model:
        return _PROFILE_FRONTIER
    low = model.lower()
    if any(tok in low for tok in _LIGHTWEIGHT_MARKERS):
        return _PROFILE_LIGHTWEIGHT
    if any(tok in low for tok in _HEAVY_MARKERS):
        return _PROFILE_HEAVY
    return _PROFILE_FRONTIER


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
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
    return ("<interactions>", list(target))


def estimate_carbon_footprint(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    region: str = "global-avg",
    pue: float = 1.15,
    wue_ml_per_wh: float = 1.8,
    max_co2e_grams: float | None = None,
    encryption_key: str | None = None,
) -> CarbonFootprintReport:
    """Estimate energy (Wh), water (mL), CO2e (grams), and cache CO2 savings."""
    norm_region = region.strip().lower()
    if norm_region not in GRID_CARBON_INTENSITY_G_PER_KWH:
        valid = ", ".join(sorted(GRID_CARBON_INTENSITY_G_PER_KWH))
        raise ValueError(f"Unknown region {region!r}. Expected one of: {valid}")
    pue_obj: object = pue
    if isinstance(pue_obj, bool) or not math.isfinite(pue) or pue < 1.0:
        raise ValueError("pue must be a finite number >= 1.0.")
    wue_obj: object = wue_ml_per_wh
    if isinstance(wue_obj, bool) or not math.isfinite(wue_ml_per_wh) or wue_ml_per_wh < 0.0:
        raise ValueError("wue_ml_per_wh must be finite and >= 0.0.")
    if max_co2e_grams is not None:
        mc_obj: object = max_co2e_grams
        if isinstance(mc_obj, bool) or not math.isfinite(max_co2e_grams) or max_co2e_grams < 0.0:
            raise ValueError("max_co2e_grams must be finite and >= 0.0.")

    intensity = GRID_CARBON_INTENSITY_G_PER_KWH[norm_region]
    label, interactions = _load_interactions(target, encryption_key=encryption_key)

    total_wh = 0.0
    cache_saved_wh = 0.0
    by_model_co2: dict[str, float] = defaultdict(float)

    for inter in interactions:
        prof = _classify_energy_profile(inter.llm.model)
        usage = inter.llm.usage
        cached_in = min(usage.cached_input_tokens, usage.input_tokens)
        uncached_in = max(0, usage.input_tokens - cached_in)
        eff_out = usage.output_tokens if usage.output_tokens > 0 else usage.reasoning_tokens

        in_wh = ((uncached_in + cached_in * 0.10) / 1000.0) * prof.wh_per_1k_input_tokens
        out_wh = (eff_out / 1000.0) * prof.wh_per_1k_output_tokens
        call_wh = (in_wh + out_wh) * pue
        call_co2 = (call_wh / 1000.0) * intensity

        total_wh += call_wh
        cache_saved_wh += (cached_in / 1000.0) * 0.90 * prof.wh_per_1k_input_tokens * pue
        model_key = inter.llm.model or inter.llm.provider or "unknown"
        by_model_co2[model_key] += call_co2

    total_co2 = (total_wh / 1000.0) * intensity
    total_water = total_wh * wue_ml_per_wh
    saved_co2 = (cache_saved_wh / 1000.0) * intensity
    passed = max_co2e_grams is None or total_co2 <= max_co2e_grams

    return CarbonFootprintReport(
        target=label,
        region=norm_region,
        grid_intensity_g_per_kwh=intensity,
        total_calls=len(interactions),
        total_energy_wh=round(total_wh, 6),
        total_co2e_grams=round(total_co2, 6),
        total_water_ml=round(total_water, 6),
        cache_saved_co2e_grams=round(saved_co2, 6),
        by_model={k: round(v, 6) for k, v in sorted(by_model_co2.items())},
        passed=passed,
    )


def render_carbon_text(report: CarbonFootprintReport) -> str:
    """Render concise plain-text GreenOps energy, water, and CO2e report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"GreenOps Carbon & Energy Footprint [{status}]: {report.target}",
        f"Region: {report.region} ({report.grid_intensity_g_per_kwh:.0f} gCO2/kWh) | "
        f"Calls: {report.total_calls}",
        f"Energy: {report.total_energy_wh:.4f} Wh | CO2e: {report.total_co2e_grams:.4f} g | "
        f"Water: {report.total_water_ml:.2f} mL | Cache Saved CO2e: "
        f"{report.cache_saved_co2e_grams:.4f} g",
    ]
    for model_name, g_val in report.by_model.items():
        lines.append(f"  - {model_name}: {g_val:.6f} gCO2e")
    return "\n".join(lines) + "\n"


def render_carbon_markdown(report: CarbonFootprintReport) -> str:
    """Render GFM Markdown GreenOps carbon & energy footprint report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## GreenOps Carbon Footprint (`{report.target}`) — {status}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Grid Region | {report.region} ({report.grid_intensity_g_per_kwh:.0f} g/kWh) |",
        f"| Total Calls | {report.total_calls} |",
        f"| Total Energy | {report.total_energy_wh:.4f} Wh |",
        f"| Total CO2e | {report.total_co2e_grams:.4f} g |",
        f"| Datacenter Water | {report.total_water_ml:.2f} mL |",
        f"| Cache Saved CO2e | {report.cache_saved_co2e_grams:.4f} g |",
    ]
    if report.by_model:
        lines.extend(["", "| Model | CO2e (g) |", "| --- | ---: |"])
        for model_name, g_val in report.by_model.items():
            lines.append(f"| {model_name} | {g_val:.6f} |")
    return "\n".join(lines) + "\n"


def run_carbon_cli(
    target: Path,
    *,
    region: str = "global-avg",
    max_co2e_grams: float | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape carbon` CLI subcommand."""
    report = estimate_carbon_footprint(
        target,
        region=region,
        max_co2e_grams=max_co2e_grams,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_carbon_markdown(report)
    else:
        rendered = render_carbon_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    return 0 if report.passed else 1

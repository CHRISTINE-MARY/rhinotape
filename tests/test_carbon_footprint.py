"""Tests for GreenOps energy, water, and regional CO2e footprint estimation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    CarbonFootprintReport,
    estimate_carbon_footprint,
    render_carbon_markdown,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_carbon_footprint_varies_by_tier_region_and_caching(tmp_path: Path) -> None:
    heavy_path = tmp_path / "heavy.tape.json"
    CassetteBuilder(heavy_path).add_openai_chat(
        "Reason deeply",
        reply="Proof complete.",
        model="o3",
        input_tokens=4_000,
        output_tokens=2_000,
        cached_input_tokens=2_000,
    ).build().save()

    light_path = tmp_path / "light.tape.json"
    CassetteBuilder(light_path).add_gemini_generate(
        "Say hi",
        reply="Hi",
        model="gemini-2.5-flash",
        input_tokens=4_000,
        output_tokens=2_000,
    ).build().save()

    rep_us = estimate_carbon_footprint(heavy_path, region="us-east-1")
    rep_nordics = estimate_carbon_footprint(heavy_path, region="eu-north-1")
    rep_flash = estimate_carbon_footprint(light_path, region="us-east-1")

    assert isinstance(rep_us, CarbonFootprintReport)
    assert rep_us.total_co2e_grams > rep_nordics.total_co2e_grams * 10
    assert rep_us.total_energy_wh > rep_flash.total_energy_wh * 5
    assert rep_us.cache_saved_co2e_grams > 0.0
    assert rep_us.total_water_ml > 0.0
    assert "GreenOps Carbon Footprint" in render_carbon_markdown(rep_us)


def test_carbon_validation_and_threshold_gate(tmp_path: Path) -> None:
    cas_path = tmp_path / "gate.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Hi", reply="Ok", model="gpt-4o", input_tokens=1_000, output_tokens=500
    ).build().save()

    with pytest.raises(ValueError, match="Unknown region"):
        estimate_carbon_footprint(cas_path, region="mars-1")

    rep_fail = estimate_carbon_footprint(cas_path, max_co2e_grams=0.0001)
    assert rep_fail.passed is False


def test_carbon_cli_json_and_budget_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_carbon.tape.json"
    CassetteBuilder(cas_path).add_openai_chat(
        "Write memo", reply="Memo...", model="gpt-4o", input_tokens=2_000, output_tokens=1_000
    ).build().save()

    rc_ok = main(["carbon", str(cas_path), "--region", "eu-north-1", "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["region"] == "eu-north-1"
    assert payload["grid_intensity_g_per_kwh"] == 28.0
    assert payload["passed"] is True

    rc_fail = main(["carbon", str(cas_path), "--region", "us-east-1", "--max-gco2", "0.0001"])
    assert rc_fail == 1
    _ = capsys.readouterr()
    assert "estimate_carbon_footprint" in rhinotape.__all__

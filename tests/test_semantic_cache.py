"""Tests for exact and fuzzy semantic response cache simulation and collision risks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    SemanticCacheReport,
    render_semcache_markdown,
    simulate_semantic_cache,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_exact_semantic_and_collision_detection(tmp_path: Path) -> None:
    cas_path = tmp_path / "semcache.tape.json"
    b = CassetteBuilder(cas_path)
    # 0: miss
    b.add_openai_chat(
        "What is the enterprise SLA uptime guarantee for production clusters?",
        reply="99.95% monthly uptime.",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=20,
        latency_ms=200.0,
    )
    # 1: exact normalized match
    b.add_openai_chat(
        "What is the enterprise SLA uptime guarantee for production clusters?",
        reply="99.95% monthly uptime.",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=20,
        latency_ms=190.0,
    )
    # 2: close fuzzy match with same intent
    b.add_openai_chat(
        "What is the enterprise SLA uptime guarantee on production clusters?",
        reply="99.95% monthly uptime.",
        model="gpt-4o",
        input_tokens=100,
        output_tokens=20,
        latency_ms=180.0,
    )
    # 3 & 4: close strings differing ONLY by number -> collision_risk flagged
    b.add_openai_chat(
        "Convert 100 USD to EUR for invoice 100",
        reply="92 EUR",
        model="gpt-4o",
        input_tokens=50,
        output_tokens=10,
        latency_ms=100.0,
    )
    b.add_openai_chat(
        "Convert 999 USD to EUR for invoice 100",
        reply="919 EUR",
        model="gpt-4o",
        input_tokens=50,
        output_tokens=10,
        latency_ms=100.0,
    )
    b.build().save()

    rep = simulate_semantic_cache(cas_path, similarity_threshold=0.75)
    assert isinstance(rep, SemanticCacheReport)
    assert rep.total_calls == 5
    assert rep.exact_hits == 1
    assert rep.semantic_hits == 2
    assert rep.misses == 2
    assert rep.hit_rate == pytest.approx(0.6)
    assert rep.saved_tokens == 300
    assert rep.collision_risks >= 1
    assert rep.entries[4].collision_risk is True
    assert "Semantic Cache Simulation" in render_semcache_markdown(rep)


def test_exact_only_and_lru_eviction(tmp_path: Path) -> None:
    cas_path = tmp_path / "lru.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat("alpha prompt one", reply="a")
    b.add_openai_chat("beta prompt two", reply="b")
    b.add_openai_chat("alpha prompt one", reply="a")  # evicted when max_entries=1!
    b.build().save()

    rep = simulate_semantic_cache(cas_path, max_entries=1, exact_only=True)
    assert rep.exact_hits == 0
    assert rep.misses == 3


def test_cache_sim_cli_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_cache.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat("Same question", reply="Answer", input_tokens=40, output_tokens=10)
    b.add_openai_chat("Same question", reply="Answer", input_tokens=40, output_tokens=10)
    b.build().save()

    rc = main(["cache-sim", str(cas_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["exact_hits"] == 1
    assert payload["saved_tokens"] == 50

    rc_md = main(["cache-sim", str(cas_path), "--markdown"])
    assert rc_md == 0
    assert "## Semantic Cache Simulation" in capsys.readouterr().out
    assert "simulate_semantic_cache" in rhinotape.__all__

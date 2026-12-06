from __future__ import annotations

from pathlib import Path

from rhinotape.mock import CassetteBuilder
from rhinotape.semcache import simulate_semantic_cache


def test_semcache_o1_exact_index_eviction_and_jaccard_bounds(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "semcache.tape.json")
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    builder.add_openai_chat(
        "Summarize Q3 infrastructure spend",
        reply="$12k",
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        "Summarize Q3 infrastructure spend",
        reply="$12k",
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        "Summarize Q3 infrastructure spending report",
        reply="$12k",
        extra_request_body={"tools": tools},
    )
    builder.add_openai_chat(
        "Completely unrelated cooking recipe for sourdough bread",
        reply="Mix flour and water.",
        extra_request_body={"tools": tools},
    )
    # Test LRU eviction removes stale exact_index entry cleanly
    cas = builder.build()
    rep = simulate_semantic_cache(cas, similarity_threshold=0.65, max_entries=2)
    assert rep.total_calls == 4
    assert rep.exact_hits == 1
    assert rep.semantic_hits == 1
    assert rep.misses == 2
    assert rep.collision_risks == 0

    evict_b = CassetteBuilder(tmp_path / "evict.tape.json")
    evict_b.add_openai_chat("Prompt alpha", reply="A")
    evict_b.add_openai_chat("Prompt beta", reply="B")
    evict_b.add_openai_chat("Prompt alpha", reply="A")
    evict_rep = simulate_semantic_cache(evict_b.build(), max_entries=1, exact_only=True)
    assert evict_rep.exact_hits == 0
    assert evict_rep.misses == 3

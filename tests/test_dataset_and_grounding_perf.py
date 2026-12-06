from __future__ import annotations

from pathlib import Path

from rhinotape.dataset import extract_dpo_pairs, extract_sft_records
from rhinotape.grounding import verify_grounding
from rhinotape.mock import CassetteBuilder


def test_grounding_fastpaths_preserve_citations_urls_numbers_and_lexical_score(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder(tmp_path / "grounding.tape.json")
    builder.add_openai_chat(
        [
            {
                "role": "user",
                "content": (
                    "Document #2: Quarterly revenue reached 1250.50 USD at "
                    "https://docs.example.com/q4/report"
                ),
            }
        ],
        reply=(
            "According to [2], quarterly revenue reached 1250.50 USD "
            "(see https://docs.example.com/q4/report)."
        ),
    )
    builder.add_openai_chat(
        [{"role": "user", "content": "Document #1: Latency dropped to 42ms."}],
        reply="Latency dropped to 999.5ms per [5] at https://evil.example.org/fake.",
    )
    cas = builder.build()

    rep = verify_grounding(
        cas,
        strict_numbers=True,
        check_urls=True,
        required_facts=["quarterly revenue"],
    )
    assert rep.turns_checked == 2
    assert rep.citations_found == 4
    assert rep.valid_citations == 2
    kinds = [iss.kind for iss in rep.issues]
    assert kinds.count("phantom_citation") == 2
    assert kinds.count("ungrounded_number") == 1


def test_dataset_sft_and_dpo_dedup_without_sha256_overhead(tmp_path: Path) -> None:
    chosen_b = CassetteBuilder(tmp_path / "chosen" / "run1.tape.json")
    rej_b = CassetteBuilder(tmp_path / "rejected" / "run1.tape.json")
    for prompt in ("Explain Raft consensus", "Explain Raft consensus", "Explain Paxos"):
        chosen_b.add_openai_chat(prompt, reply=f"Clear answer for {prompt}")
        rej_b.add_openai_chat(prompt, reply=f"Vague answer for {prompt}")

    chosen_cas = chosen_b.build()
    rej_cas = rej_b.build()
    chosen_cas.save()
    rej_cas.save()

    sft_recs, sft_stats = extract_sft_records([chosen_cas], deduplicate=True)
    assert len(sft_recs) == 2
    assert sft_stats.duplicates_skipped == 1

    dpo_pairs, dpo_stats = extract_dpo_pairs([chosen_cas], [rej_cas], match_by="prompt")
    assert len(dpo_pairs) == 2
    assert dpo_stats.duplicates_skipped == 1

    stem_pairs, stem_stats = extract_dpo_pairs(
        tmp_path / "chosen", tmp_path / "rejected", match_by="stem"
    )
    assert len(stem_pairs) == 2
    assert stem_stats.duplicates_skipped == 1

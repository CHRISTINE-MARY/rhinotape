from __future__ import annotations

from pathlib import Path

from rhinotape.compare import compare_cassettes
from rhinotape.mock import CassetteBuilder
from rhinotape.semantic_diff import diff_cassettes


def test_semantic_diff_fast_equal_turns_and_single_pass_compare(tmp_path: Path) -> None:
    left_p = tmp_path / "left.tape.json"
    right_p = tmp_path / "right.tape.json"
    lb = CassetteBuilder(left_p)
    rb = CassetteBuilder(right_p)
    for idx in range(20):
        lb.add_openai_chat(f"Prompt {idx}", reply=f"Same {idx}" if idx != 10 else "Old 10")
        rb.add_openai_chat(f"Prompt {idx}", reply=f"Same {idx}" if idx != 10 else "New 10")
    left_cas = lb.build()
    right_cas = rb.build()
    left_cas.save()
    right_cas.save()

    sdiff = diff_cassettes(left_cas, right_cas)
    assert sdiff.unchanged_turns == 19
    assert sdiff.modified_turns == 1
    assert sdiff.turns[10].request_diff_lines == ()
    assert sdiff.turns[10].response_text_diff_lines != ()

    mrep = compare_cassettes(left_p, right_p)
    assert mrep.baseline_calls == 20
    assert mrep.candidate_calls == 20
    assert 0.9 < mrep.avg_text_similarity < 1.0

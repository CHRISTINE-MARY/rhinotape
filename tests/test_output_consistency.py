"""Tests for multi-trial output self-consistency, Jaccard, and Shannon entropy analyzer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    ConsistencyReport,
    TapeAssertionError,
    TapeMode,
    analyze_consistency,
    render_consistency_markdown,
    tape,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_consistent_vs_divergent_json_and_entropy(tmp_path: Path) -> None:
    cas_path = tmp_path / "consistency.tape.json"
    b = CassetteBuilder(cas_path)
    for _ in range(3):
        b.add_openai_chat(
            "Return status JSON request 550e8400-e29b-41d4-a716-446655440000",
            reply='{"status": "ok", "code": 200}',
        )
    b.add_openai_chat("Summarize outage", reply="DNS TTL caused retry storm")
    b.add_openai_chat("Summarize outage", reply='{"completely_different": true}')
    b.build().save()

    rep = analyze_consistency(cas_path, min_agreement=0.80)
    assert isinstance(rep, ConsistencyReport)
    assert rep.total_groups == 2
    assert rep.multi_trial_groups == 2
    assert rep.groups[0].exact_match_rate == 1.0
    assert rep.groups[0].shannon_entropy_bits == 0.0
    assert rep.groups[1].shannon_entropy_bits == 1.0
    assert rep.groups[1].json_schema_stable is False
    assert rep.unstable_groups == ("summarize outage",)
    assert rep.passed is False
    assert "Output Self-Consistency" in render_consistency_markdown(rep)


def test_session_assert_consistent_outputs(tmp_path: Path) -> None:
    ok_path = tmp_path / "ok_cons.tape.json"
    b = CassetteBuilder(ok_path)
    b.add_openai_chat("Check ping", reply="Pong operational.")
    b.add_openai_chat("Check ping", reply="Pong operational!")
    b.build().save()

    with tape(ok_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            for _ in range(2):
                client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Check ping"}],
                    },
                )
        session.assert_consistent_outputs(min_agreement=0.80)

    bad_path = tmp_path / "bad_cons.tape.json"
    b2 = CassetteBuilder(bad_path)
    b2.add_openai_chat("Classify", reply="Positive")
    b2.add_openai_chat("Classify", reply="Negative unexpected critical failure")
    b2.build().save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            for _ in range(2):
                client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Classify"}]},
                )
        with pytest.raises(TapeAssertionError, match="Consistency check failed"):
            session.assert_consistent_outputs(min_agreement=0.80)


def test_consistency_cli_json_and_strict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_cons.tape.json"
    b = CassetteBuilder(cas_path)
    b.add_openai_chat("Pick one", reply="Alpha")
    b.add_openai_chat("Pick one", reply="Beta")
    b.build().save()

    rc_json = main(["consistency", str(cas_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["max_entropy_bits"] == 1.0

    rc_strict = main(["consistency", str(cas_path), "--strict"])
    assert rc_strict == 1
    assert "analyze_consistency" in rhinotape.__all__


def test_weighted_unique_reply_jaccard_and_empty_word_edge_cases(tmp_path: Path) -> None:
    cas_path = tmp_path / "weighted_cons.tape.json"
    b = CassetteBuilder(cas_path)
    # 2x "alpha beta" + 1x "alpha gamma" -> pairs: (1.0, 1/3, 1/3) -> mean 5/9 = 0.5556
    b.add_openai_chat("Repeat check", reply="alpha beta")
    b.add_openai_chat("Repeat check", reply="alpha beta")
    b.add_openai_chat("Repeat check", reply="alpha gamma")
    # Punctuation-only vs non-empty replies
    b.add_openai_chat("Punct check", reply="")
    b.add_openai_chat("Punct check", reply="!!!")
    b.add_openai_chat("Punct check", reply="hello")
    b.build().save()

    rep = analyze_consistency(cas_path)
    assert rep.groups[0].pairwise_jaccard == 0.5556
    assert rep.groups[0].json_schema_stable is True
    assert rep.groups[1].pairwise_jaccard == 0.3333

"""Tests for Wave 18 Zeller ddmin failure-minimizer & SSE/NDJSON stream chunk compactor."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    MinimizeResult,
    TapeError,
    compact_stream_chunks,
    minimize_cassette,
)
from rhinotape.cli import main as cli_main


def test_ddmin_finds_minimal_two_call_failing_interaction_subset(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "noisy.tape.json")
    for idx in range(10):
        if idx == 2:
            builder.add_openai_chat("step 2", reply="need token_A", model="gpt-4o")
        elif idx == 7:
            builder.add_openai_chat("step 7", reply="CRASH trigger_B", model="gpt-4o")
        else:
            builder.add_openai_chat(f"step {idx}", reply=f"harmless {idx}", model="gpt-4o")
    cas = builder.build()

    # Failure only occurs when BOTH interaction containing "token_A" AND "trigger_B" remain!
    def fails_on_pair(cand: Cassette) -> bool:
        joined = "\n".join(i.llm.text for i in cand.interactions)
        return "token_A" in joined and "trigger_B" in joined

    res = minimize_cassette(cas, fails_on_pair)
    assert isinstance(res, MinimizeResult)
    assert res.original_interactions == 10
    assert res.minimized_interactions == 2
    assert res.reduction_pct == 80.0
    assert [i.llm.text for i in res.cassette.interactions] == ["need token_A", "CRASH trigger_B"]
    assert res.to_dict()["minimized_interactions"] == 2

    # Predicate returning False on initial cassette raises TapeError cleanly
    with pytest.raises(TapeError):
        minimize_cassette(cas, lambda c: False)
    with pytest.raises(ValueError):
        minimize_cassette(cas, lambda c: True, max_steps=0)


def test_compact_stream_chunks_preserves_llm_metadata_and_cuts_chunks(tmp_path: Path) -> None:
    long_text = "word " * 120
    cas = (
        CassetteBuilder(tmp_path / "streams.tape.json")
        .add_openai_chat(
            "stream oai",
            reply=long_text,
            thinking="oai thought",
            tool_calls=[{"name": "t1", "arguments": {"k": 1}}],
            stream=True,
        )
        .add_anthropic_message(
            "stream anth",
            reply=long_text,
            thinking="anth thought",
            tool_calls=[{"name": "t2", "arguments": {"x": 2}}],
            stream=True,
        )
        .add_gemini_generate(
            "stream gem",
            reply=long_text,
            thinking="gem thought",
            tool_calls=[{"name": "t3", "arguments": {"y": 3}}],
            stream=True,
        )
        .build()
    )
    orig_chunk_total = sum(len(i.response.stream_chunks or ()) for i in cas.interactions)
    compacted, saved = compact_stream_chunks(cas)
    new_chunk_total = sum(len(i.response.stream_chunks or ()) for i in compacted.interactions)

    assert saved > 0
    assert new_chunk_total < orig_chunk_total
    for orig_i, new_i in zip(cas.interactions, compacted.interactions, strict=True):
        assert new_i.llm.text == orig_i.llm.text
        assert new_i.llm.thinking == orig_i.llm.thinking
        assert [(t.name, t.arguments) for t in new_i.llm.tool_calls] == [
            (t.name, t.arguments) for t in orig_i.llm.tool_calls
        ]
        assert new_i.llm.usage == orig_i.llm.usage


def test_minimize_cli_subprocess_and_direct_compaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_min.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("ok1", reply="ok1").add_openai_chat(
        "boom_turn",
        reply=" ".join(["badchunk"] * 40) + " BUG_MARKER",
        stream=True,
    ).add_openai_chat("ok3", reply="ok3").save(cas_path)

    check_script = tmp_path / "repro.py"
    check_script.write_text(
        """
import os, sys
from pathlib import Path
from rhinotape import Cassette

p = Path(sys.argv[1])
cas = Cassette.load(p)
if any("BUG_MARKER" in i.llm.text for i in cas.interactions):
    sys.exit(2)
sys.exit(0)
""".strip()
        + "\n",
        encoding="utf-8",
    )

    out_cas = tmp_path / "minimized.tape.json"
    assert (
        cli_main(
            [
                "minimize",
                str(cas_path),
                "-o",
                str(out_cas),
                "--compact-streams",
                "--json",
                "--",
                sys.executable,
                str(check_script),
                "{cassette}",
            ]
        )
        == 0
    )
    res: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert res["original_interactions"] == 3
    assert res["minimized_interactions"] == 1
    assert res["chunks_compacted"] > 0
    loaded = Cassette.load(out_cas)
    assert len(loaded.interactions) == 1
    assert "BUG_MARKER" in loaded.interactions[0].llm.text

    # Direct compaction mode without `-- <cmd>`
    compact_only = tmp_path / "compact_only.tape.json"
    assert cli_main(["minimize", str(cas_path), "-o", str(compact_only), "--compact-streams"]) == 0
    assert len(Cassette.load(compact_only).interactions) == 3

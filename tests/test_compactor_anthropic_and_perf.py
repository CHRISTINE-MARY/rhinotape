"""Tests for Anthropic top-level system compaction (#139) and zero-copy unchanged turns."""

from __future__ import annotations

from pathlib import Path

from rhinotape import CassetteBuilder, compact_cassette_history


def test_compact_cassette_history_preserves_anthropic_top_level_system_blocks_and_absent_system(
    tmp_path: Path,
) -> None:
    # 1. Anthropic cassette where top-level `system` is a content-block list
    cas_blocks = (
        CassetteBuilder(tmp_path / "anth_blocks.tape.json")
        .add_anthropic_message(
            [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Reply 1"},
                {"role": "user", "content": "Turn 2"},
            ],
            reply="Reply 2",
            extra_request_body={"system": [{"type": "text", "text": "Cached instructions"}]},
        )
        .build()
    )
    comp_blocks, rep_blocks = compact_cassette_history(cas_blocks, keep_recent_messages=1)
    assert rep_blocks.messages_evicted == 2
    body_blocks = comp_blocks.interactions[0].request.body
    assert body_blocks["messages"] == [{"role": "user", "content": "Turn 2"}]
    assert isinstance(body_blocks["system"], list)
    assert len(body_blocks["system"]) == 2
    assert "compacted 2 earlier messages" in body_blocks["system"][1]["text"]

    # 2. Anthropic cassette where top-level `system` was omitted completely
    cas_no_sys = (
        CassetteBuilder(tmp_path / "anth_nosys.tape.json")
        .add_anthropic_message(
            [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Second"},
                {"role": "user", "content": "Third"},
            ],
            reply="Fourth",
        )
        .build()
    )
    comp_no_sys, _ = compact_cassette_history(cas_no_sys, keep_recent_messages=1)
    body_no_sys = comp_no_sys.interactions[0].request.body
    assert all(m.get("role") != "system" for m in body_no_sys["messages"])
    assert "compacted 2 earlier messages" in body_no_sys["system"]


def test_compact_cassette_history_zero_copy_fast_path_when_unchanged(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "short.tape.json")
        .add_openai_chat("Short turn", reply="Short answer")
        .build()
    )
    compacted, report = compact_cassette_history(cas, keep_recent_messages=6)
    assert report.messages_evicted == 0
    assert report.tool_outputs_truncated == 0
    assert compacted.interactions[0] is cas.interactions[0]

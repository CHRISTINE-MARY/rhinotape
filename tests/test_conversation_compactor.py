"""Tests for sliding-window conversation history and tool-output compactor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    HistoryCompactionReport,
    compact_cassette_history,
    render_compaction_markdown,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_compacts_history_window_and_truncates_tool_outputs(tmp_path: Path) -> None:
    src = tmp_path / "bloated.tape.json"
    out = tmp_path / "compacted.tape.json"
    huge_tool_output = "LOG_LINE " * 300
    messages = [
        {"role": "system", "content": "Preserve this system instruction."},
        {"role": "user", "content": "Turn 1 user"},
        {"role": "assistant", "content": "Turn 1 assistant"},
        {"role": "user", "content": "Turn 2 user"},
        {"role": "assistant", "content": "Turn 2 assistant"},
        {"role": "tool", "tool_call_id": "tc1", "content": huge_tool_output},
        {"role": "user", "content": "Latest user request"},
    ]
    b = CassetteBuilder(src)
    b.add_openai_chat(messages, reply="Final concise reply")
    src_cas = b.build()
    orig_fp = src_cas.interactions[0].request.fingerprint
    src_cas.save()

    compacted, rep = compact_cassette_history(
        src,
        output_path=out,
        keep_recent_messages=2,
        max_tool_chars=120,
        insert_summary_marker=True,
    )
    assert isinstance(rep, HistoryCompactionReport)
    assert rep.messages_evicted == 4
    assert rep.tool_outputs_truncated == 1
    assert rep.chars_after < rep.chars_before
    assert rep.estimated_tokens_saved > 0
    assert compacted.interactions[0].request.fingerprint != orig_fp

    new_msgs = compacted.interactions[0].request.body["messages"]
    assert new_msgs[0] == {"role": "system", "content": "Preserve this system instruction."}
    assert "[rhinotape compacted 4 earlier messages]" in new_msgs[1]["content"]
    assert new_msgs[2]["content"].endswith("... [truncated]")
    assert len(new_msgs[2]["content"]) <= 120
    assert new_msgs[3]["content"] == "Latest user request"
    assert Cassette.load(out).validate() == []
    assert "## History Compaction" in render_compaction_markdown(rep)


def test_anthropic_marker_and_validation_errors(tmp_path: Path) -> None:
    src = tmp_path / "ant.tape.json"
    b = CassetteBuilder(src)
    msgs = [
        {"role": "user", "content": "M1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "M2"},
        {"role": "assistant", "content": "A2"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x" * 200}],
        },
    ]
    b.add_anthropic_message(msgs, reply="Done", system="Sys base")
    cas = b.build()

    with pytest.raises(ValueError, match="keep_recent_messages"):
        compact_cassette_history(cas, keep_recent_messages=0)

    out_cas, rep = compact_cassette_history(cas, keep_recent_messages=2, max_tool_chars=50)
    assert rep.messages_evicted == 3
    assert rep.tool_outputs_truncated == 1
    assert "compacted 3 earlier messages" in out_cas.interactions[0].request.body["system"]


def test_compact_history_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "cli_src.tape.json"
    out = tmp_path / "cli_out.tape.json"
    msgs = [{"role": "user", "content": f"msg {i}"} for i in range(10)]
    CassetteBuilder(src).add_openai_chat(msgs, reply="ok").build().save()

    rc = main(
        [
            "compact-history",
            str(src),
            "-o",
            str(out),
            "--keep-recent",
            "3",
            "--no-marker",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["messages_evicted"] == 7
    assert len(Cassette.load(out).interactions[0].request.body["messages"]) == 3
    assert "compact_cassette_history" in rhinotape.__all__

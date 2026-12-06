from __future__ import annotations

from pathlib import Path

from rhinotape.mock import CassetteBuilder
from rhinotape.snapshot import assert_matches_snapshot, render_golden_snapshot


def test_snapshot_atomic_update_leaves_no_temp_files_and_memoizes_messages(
    tmp_path: Path,
) -> None:
    builder = CassetteBuilder(tmp_path / "snap.tape.json")
    shared_msg = {"role": "user", "content": [{"type": "text", "text": "Hello snapshot"}]}
    builder.add_openai_chat([shared_msg], reply="Reply 1")
    builder.add_openai_chat(
        [
            shared_msg,
            {"role": "assistant", "content": "Reply 1"},
            {"role": "user", "content": "Followup"},
        ],
        reply="Reply 2",
    )
    cas = builder.build()

    snap_file = tmp_path / "goldens" / "chat.snap.md"
    out = assert_matches_snapshot(cas, snap_file, update=True)
    assert out == snap_file
    assert snap_file.exists()
    assert list(snap_file.parent.glob(".*.tmp")) == []
    assert assert_matches_snapshot(cas, snap_file, update=False) == snap_file
    assert "Hello snapshot" in render_golden_snapshot(cas)

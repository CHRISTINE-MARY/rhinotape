"""Tests for Wave 31 human-readable golden snapshot testing."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape import (
    SNAPSHOT_UPDATE_ENV,
    CassetteBuilder,
    SnapshotMismatchError,
    TapeMode,
    assert_matches_snapshot,
    render_golden_snapshot,
    tape,
)
from rhinotape.cli import main as cli_main


def test_golden_snapshot_create_check_diff_and_env_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = (
        CassetteBuilder(tmp_path / "snap_src.tape.json")
        .add_openai_chat(
            "What is 2+2?",
            reply="4",
            thinking="simple math",
            tool_calls=[{"name": "calc", "arguments": {"expr": "2+2"}}],
        )
        .build()
    )
    snap_path = tmp_path / "golden" / "math.snap.md"

    # Missing snapshot fails cleanly
    with pytest.raises(SnapshotMismatchError) as missing_exc:
        assert_matches_snapshot(cas, snap_path, update=False)
    assert missing_exc.value.snapshot_path == snap_path

    # Env var updates snapshot
    monkeypatch.setenv(SNAPSHOT_UPDATE_ENV, "1")
    assert_matches_snapshot(cas, snap_path)
    assert snap_path.is_file()
    txt = render_golden_snapshot(cas)
    assert "## Turn 0 (openai/gpt-4o -> HTTP 200)" in txt
    assert "calc" in txt

    # Matching succeeds when env var unset
    monkeypatch.delenv(SNAPSHOT_UPDATE_ENV)
    assert_matches_snapshot(cas, snap_path)

    # Drifted cassette raises SnapshotMismatchError with unified diff
    drifted = (
        CassetteBuilder(tmp_path / "drifted.tape.json")
        .add_openai_chat("What is 2+2?", reply="5")
        .build()
    )
    with pytest.raises(SnapshotMismatchError) as diff_exc:
        assert_matches_snapshot(drifted, snap_path, update=False)
    assert "-4" in diff_exc.value.diff
    assert "+5" in diff_exc.value.diff


def test_session_assert_snapshot_and_cli(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("hello", reply="golden world").build().save()
    snap_path = tmp_path / "sess.snap.md"

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            )
        session.assert_snapshot(snap_path, update=True)
        session.assert_snapshot(snap_path, update=False)

    assert cli_main(["snapshot", "check", str(cas_path), "-s", str(snap_path)]) == 0
    # Overwrite with mismatching snapshot via CLI fails check cleanly
    snap_path.write_text("# Wrong\n", encoding="utf-8")
    assert cli_main(["snapshot", "check", str(cas_path), "-s", str(snap_path)]) == 1
    assert cli_main(["snapshot", "update", str(cas_path), "-s", str(snap_path)]) == 0
    assert cli_main(["snapshot", "check", str(cas_path), "-s", str(snap_path)]) == 0

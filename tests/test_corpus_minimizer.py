"""Tests for cassette corpus deduplication and greedy minimum set-cover selector."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    render_corpus_prune_markdown,
    render_corpus_prune_text,
    select_minimal_corpus,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _save_chat(
    path: Path,
    prompt: str,
    *,
    reply: str = "ok",
    model: str = "gpt-4o",
    tool_calls: list[dict[str, object]] | None = None,
    status_code: int = 200,
    stream: bool = False,
) -> Path:
    (
        CassetteBuilder(path)
        .add_openai_chat(
            prompt,
            reply=reply,
            model=model,
            tool_calls=tool_calls,
            status_code=status_code,
            stream=stream,
        )
        .save(path)
    )
    return path


def test_greedy_set_cover_eliminates_duplicates_keeping_smaller_file(tmp_path: Path) -> None:
    small_chat = _save_chat(tmp_path / "a_small.tape.json", "hi", reply="hello")
    _save_chat(
        tmp_path / "b_large_dup.tape.json",
        "long prompt " * 40,
        reply="verbose duplicate response " * 40,
    )
    _save_chat(tmp_path / "c_another_dup.tape.json", "dup prompt", reply="dup reply " * 10)
    unique_tool = _save_chat(
        tmp_path / "d_tool.tape.json",
        "lookup",
        model="gpt-4o-mini",
        tool_calls=[{"name": "get_order", "arguments": {"id": "1"}}],
    )
    _save_chat(
        tmp_path / "e_redundant_tool.tape.json",
        "lookup again",
        model="gpt-4o-mini",
        reply="extra filler " * 20,
        tool_calls=[{"name": "get_order", "arguments": {"id": "2"}}],
    )

    rep = select_minimal_corpus(tmp_path)
    assert rep.total_cassettes == 5
    assert rep.selected_count == 2
    assert rep.redundant_count == 3
    assert rep.coverage_ratio == 1.0
    assert str(small_chat) in rep.selected_paths
    assert str(unique_tool) in rep.selected_paths
    assert rep.saved_bytes > 0
    assert rep.saved_interactions == 3


def test_partial_target_coverage_selects_subset_early(tmp_path: Path) -> None:
    _save_chat(
        tmp_path / "a_rich.tape.json",
        "one",
        tool_calls=[{"name": "alpha", "arguments": {}}, {"name": "beta", "arguments": {}}],
        stream=True,
    )
    _save_chat(tmp_path / "b_err.tape.json", "err", model="o3", status_code=503)

    full = select_minimal_corpus(tmp_path, target_coverage=1.0)
    partial = select_minimal_corpus(tmp_path, target_coverage=0.50)
    assert full.selected_count == 2
    assert partial.selected_count == 1
    assert partial.coverage_ratio >= 0.50


def test_preserves_error_codes_streaming_and_tool_bigrams(tmp_path: Path) -> None:
    p1 = _save_chat(
        tmp_path / "p1_seq.tape.json",
        "seq",
        tool_calls=[{"name": "search", "arguments": {}}, {"name": "fetch", "arguments": {}}],
    )
    p2 = _save_chat(tmp_path / "p2_429.tape.json", "rate", status_code=429)
    rep = select_minimal_corpus(tmp_path)
    assert rep.selected_count == 2
    assert set(rep.selected_paths) == {str(p1), str(p2)}
    all_feats = {f for e in rep.entries for f in e.features}
    assert "tool_pair:search->fetch" in all_feats
    assert "code:429" in all_feats


def test_renderers_and_error_cases(tmp_path: Path) -> None:
    _save_chat(tmp_path / "one.tape.json", "hi")
    rep = select_minimal_corpus(tmp_path)
    assert "Minimal" in render_corpus_prune_text(rep)
    assert "## Cassette Corpus Minimization" in render_corpus_prune_markdown(rep)

    with pytest.raises(ValueError, match="target_coverage"):
        select_minimal_corpus(tmp_path, target_coverage=1.5)
    with pytest.raises(TapeNotFoundError):
        select_minimal_corpus(tmp_path / "missing_dir")
    empty_dir = tmp_path / "empty_sub"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError):
        select_minimal_corpus(empty_dir)


def test_cli_write_manifest_archive_dir_and_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    _save_chat(corpus_dir / "keep.tape.json", "short")
    dup = _save_chat(corpus_dir / "dup.tape.json", "duplicate longer " * 15, reply="dup " * 15)

    manifest = tmp_path / "minimal_manifest.json"
    archive = tmp_path / "archive"
    out_md = tmp_path / "prune.md"
    capsys.readouterr()

    assert (
        cli_main(
            [
                "prune-corpus",
                str(corpus_dir),
                "--write-manifest",
                str(manifest),
                "--archive-dir",
                str(archive),
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert manifest.exists()
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(manifest_data["selected_paths"]) == 1
    assert len(manifest_data["redundant_paths"]) == 1
    assert not dup.exists()
    assert (archive / "dup.tape.json").exists()
    assert "## Cassette Corpus Minimization" in out_md.read_text(encoding="utf-8")


def test_cli_json_and_invalid_target_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _save_chat(tmp_path / "single.tape.json", "hi")
    capsys.readouterr()
    assert cli_main(["prune-corpus", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["coverage_ratio"] == 1.0
    assert cli_main(["prune-corpus", str(tmp_path), "--target-coverage", "0"]) == 1


def test_deterministic_tie_breaking_when_same_size(tmp_path: Path) -> None:
    (
        CassetteBuilder(tmp_path / "a.tape.json", recorded_at="2026-01-01T00:00:00Z")
        .add_openai_chat("hi", reply="ok")
        .save(tmp_path / "a.tape.json")
    )
    (
        CassetteBuilder(tmp_path / "b.tape.json", recorded_at="2026-01-01T00:00:00Z")
        .add_openai_chat("hi", reply="ok")
        .save(tmp_path / "b.tape.json")
    )
    rep1 = select_minimal_corpus(tmp_path)
    rep2 = select_minimal_corpus(tmp_path)
    assert rep1.selected_paths == rep2.selected_paths
    assert rep1.selected_count == 1


def test_to_dict_serializes_entries_cleanly(tmp_path: Path) -> None:
    _save_chat(tmp_path / "x.tape.json", "hi")
    rep = select_minimal_corpus(tmp_path)
    d = rep.to_dict()
    assert d["total_cassettes"] == 1
    assert len(d["entries"]) == 1
    assert isinstance(d["entries"][0]["features"], list)


def test_empty_cassette_fallback_feature(tmp_path: Path) -> None:
    p = tmp_path / "empty.tape.json"
    CassetteBuilder(p).save(p)
    rep = select_minimal_corpus(tmp_path)
    assert rep.selected_count == 1
    assert "turns:0" in rep.entries[0].features

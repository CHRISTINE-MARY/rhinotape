"""Derived content is unsigned; input integrity and explicit signing remain intact."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import Cassette, CassetteBuilder, TapeError
from rhinotape.cli import main as cli_main

KEY = "synthetic-signing-key"


@pytest.fixture
def signed_cassettes(tmp_path: Path) -> list[Cassette]:
    base = (
        CassetteBuilder(
            tmp_path / "base.tape.json",
            metadata={
                "project": "synthetic",
                "context": {"tags": ["source"]},
                "signature_note": "keep",
            },
        )
        .add_openai_chat("b", reply="second")
        .add_openai_chat("a", reply="first")
        .add_openai_chat("b", reply="second")
        .build()
    )
    sources = [
        base,
        base.clone(tmp_path / "ours.tape.json"),
        base.clone(tmp_path / "theirs.tape.json"),
    ]
    for index, source in enumerate(sources):
        source.recorded_at = f"2026-01-01T00:00:0{index}Z"
        source.sign(KEY)
        assert source.verify_signature(KEY)
    assert len({source.metadata["signature"] for source in sources}) == 3
    return sources


@pytest.mark.parametrize(
    "operation",
    [
        "merge",
        "merge-deduplicate",
        "three-way",
        "fork-0",
        "fork-1",
        "fork-3",
        "filter",
        "slice",
        "deduplicate",
        "sort",
    ],
)
def test_derivations_drop_signatures_without_mutating_inputs(
    operation: str,
    signed_cassettes: list[Cassette],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, ours, theirs = signed_cassettes
    before = [(source.path, source.to_json()) for source in signed_cassettes]
    output = tmp_path / "derived.tape.json"
    # A configured key does not authorize signing newly derived content automatically.
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", KEY)
    if operation.startswith("merge"):
        derived = Cassette.merge(
            base, ours, output_path=output, deduplicate=operation.endswith("deduplicate")
        )
    elif operation == "three-way":
        derived, conflicts = Cassette.merge_three_way(
            base, ours, theirs, output_path=output, on_conflict="error"
        )
        assert conflicts == []
    elif operation.startswith("fork-"):
        derived = base.fork(int(operation[-1]), output_path=output)
    elif operation == "filter":
        derived = base.filter(lambda interaction: interaction.llm.text == "first")
    elif operation == "slice":
        derived = base.slice(0, 1)
    elif operation == "deduplicate":
        derived = base.deduplicate()
    else:
        derived = base.sort_interactions()

    expected = {"project": "synthetic", "context": {"tags": ["source"]}, "signature_note": "keep"}
    if operation.startswith("fork-"):
        expected["forked_from"] = {"source": str(base.path), "fork_at": int(operation[-1])}
    assert derived.metadata == expected
    assert not derived.verify_signature(KEY)
    assert derived.metadata is not base.metadata
    if operation in {"filter", "slice", "deduplicate", "sort"}:
        assert derived.metadata["context"] is base.metadata["context"]
    else:
        assert derived.metadata["context"] is not base.metadata["context"]

    derived.path = output
    derived.sign(KEY).save()
    assert Cassette.load(output).verify_signature(KEY)
    assert not Cassette.load(output).verify_signature("wrong-key")
    assert [(source.path, source.to_json()) for source in signed_cassettes] == before
    assert all(source.verify_signature(KEY) for source in signed_cassettes)
    clone = base.clone(tmp_path / "clone.tape.json")
    assert clone.metadata == base.metadata
    assert clone.verify_signature(KEY)


def test_signed_three_way_merge_still_reports_real_metadata_conflicts(
    signed_cassettes: list[Cassette], tmp_path: Path
) -> None:
    base, ours, theirs = signed_cassettes
    for source, project in zip(signed_cassettes, ["base", "ours", "theirs"], strict=True):
        source.metadata["project"] = project
        source.sign(KEY)
    before = [source.to_json() for source in signed_cassettes]
    for strategy, project in [
        ("keep-ours", "ours"),
        ("keep-theirs", "theirs"),
        ("keep-newest", "theirs"),
    ]:
        derived, conflicts = Cassette.merge_three_way(
            base, ours, theirs, output_path=tmp_path / "merged.tape.json", on_conflict=strategy
        )
        assert conflicts == ["metadata['project']: modified differently in ours and theirs"]
        assert derived.metadata["project"] == project
        assert "signature" not in derived.metadata
    with pytest.raises(TapeError, match="metadata\\['project'\\]") as error:
        Cassette.merge_three_way(
            base, ours, theirs, output_path=tmp_path / "refused.tape.json", on_conflict="error"
        )
    assert "signature" not in str(error.value)
    assert [source.to_json() for source in signed_cassettes] == before
    assert all(source.verify_signature(KEY) for source in signed_cassettes)


@pytest.mark.parametrize("compress", [False, True])
def test_split_signed_cassette_is_unsigned_until_explicitly_resigned(
    signed_cassettes: list[Cassette],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    compress: bool,
) -> None:
    source = signed_cassettes[0]
    source.save()
    before = source.path.read_bytes()
    monkeypatch.setenv("RHINOTAPE_SIGNING_KEY", KEY)
    output_dir = tmp_path / "parts"
    args = ["split", str(source.path), "-o", str(output_dir)]
    if compress:
        args.append("--gzip")
    assert cli_main(args) == 0
    capsys.readouterr()
    parts = sorted(output_dir.iterdir())
    assert len(parts) == len(source.interactions)
    for path, interaction in zip(parts, source.interactions, strict=True):
        part = Cassette.load(path)
        assert part.metadata == {
            "project": "synthetic",
            "context": {"tags": ["source"]},
            "signature_note": "keep",
        }
        assert part.interactions == [interaction]
        assert part.recorded_at == source.recorded_at
        assert not part.verify_signature(KEY)
    assert cli_main(["verify", str(output_dir), "--verify-signatures", "--json"]) == 1
    assert len(json.loads(capsys.readouterr().out)["signature_errors"]) == len(parts)
    for path in parts:
        Cassette.load(path).sign(KEY).save()
    assert cli_main(["verify", str(output_dir), "--verify-signatures", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["signature_errors"] == []
    assert source.path.read_bytes() == before
    assert Cassette.load(source.path).verify_signature(KEY)

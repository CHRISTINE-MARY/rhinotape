from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape.cassette import Cassette
from rhinotape.cli import main
from rhinotape.models import Interaction, LLMCallSummary, RecordedRequest, RecordedResponse, Usage


@pytest.fixture
def cassette_file(tmp_path: Path) -> Path:
    path = tmp_path / "one.tape.json"
    Cassette(
        path=path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://example.com/chat",
                    headers={},
                    body={},
                    fingerprint="summary-fixture",
                ),
                response=RecordedResponse(status_code=200, headers={}, body={}),
                llm=LLMCallSummary(
                    provider="openai",
                    model="gpt-4o-mini",
                    usage=Usage(input_tokens=10, output_tokens=5),
                    estimated_cost_usd=0.5,
                ),
            )
        ],
    ).save()
    return path


def test_single_file_json_matches_directory_totals(
    cassette_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["summary", str(cassette_file), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["totals"] == {
        "files": 1,
        "calls": 1,
        "total_tokens": 15,
        "estimated_cost_usd": 0.5,
    }
    assert report["files"][0]["relative_path"] == cassette_file.name
    assert main(["summary", str(cassette_file.parent), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["totals"] == report["totals"]


@pytest.mark.parametrize("option,limit", [("--max-cost", "0.01"), ("--max-tokens", "14")])
def test_single_file_budgets_fail(
    cassette_file: Path, capsys: pytest.CaptureFixture[str], option: str, limit: str
) -> None:
    assert main(["summary", str(cassette_file), option, limit, "--json"]) == 1
    captured = capsys.readouterr()
    assert "Budget exceeded" in captured.err
    assert json.loads(captured.out)["totals"]["files"] == 1


def test_single_file_budget_boundary_passes(
    cassette_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["summary", str(cassette_file), "--max-cost", "0.5", "--max-tokens", "15"]) == 0
    captured = capsys.readouterr()
    assert cassette_file.name in captured.out
    assert "Budget exceeded" not in captured.err


def test_single_file_does_not_scan_siblings(
    cassette_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (cassette_file.parent / "corrupt.tape.json").write_text("not a cassette", encoding="utf-8")
    assert main(["summary", str(cassette_file), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["errors"] == []


def test_single_file_grouping_uses_parent_relative_name(
    cassette_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["summary", str(cassette_file), "--group-by", "dir", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["groups"][0]["directory"] == "."
    assert report["totals"]["files"] == 1


def test_corrupt_single_file_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "bad.tape.json"
    path.write_text("not a cassette", encoding="utf-8")
    assert main(["summary", str(path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["errors"][0]["path"] == path.name
    assert report["totals"]["files"] == 0


def test_gzip_single_file(cassette_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = cassette_file.with_suffix(".json.gz")
    Cassette.load(cassette_file).clone(target).save()
    assert main(["summary", str(target), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["totals"]["total_tokens"] == 15

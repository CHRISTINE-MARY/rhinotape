"""Tests for cassette suite coverage matrix, deduplication, and orphan detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rhinotape
from rhinotape import (
    Cassette,
    SuiteCoverageReport,
    analyze_suite_coverage,
    render_coverage_markdown,
)
from rhinotape.cli import main
from rhinotape.mock import CassetteBuilder


def test_coverage_matrix_duplicates_empty_and_orphans(tmp_path: Path) -> None:
    cas_dir = tmp_path / "cassettes"
    cas_dir.mkdir()
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()

    b1 = CassetteBuilder(cas_dir / "chat_flow.tape.json")
    b1.add_openai_chat(
        "Lookup user",
        reply="",
        model="gpt-4o",
        tool_calls=[{"name": "get_user", "arguments": {"id": 1}}],
    )
    b1.add_openai_chat("Final", reply="Done", model="gpt-4o", stream=True)
    b1.build().save()

    b2 = CassetteBuilder(cas_dir / "dup_flow.tape.json")
    b2.add_openai_chat(
        "Lookup user",
        reply="",
        model="gpt-4o",
        tool_calls=[{"name": "get_user", "arguments": {"id": 1}}],
    )
    b2.add_openai_chat("Final", reply="Done", model="gpt-4o", stream=True)
    b2.build().save()

    b3 = CassetteBuilder(cas_dir / "error_case.tape.json")
    b3.add_anthropic_message("Oops", reply="Rate limited", model="claude-sonnet-4", status_code=429)
    b3.build().save()

    Cassette(path=cas_dir / "empty.tape.json", interactions=[]).save()

    (tests_dir / "test_agent.py").write_text(
        'def test_flow():\n    tape("cassettes/chat_flow.tape.json")\n'
        '    tape("cassettes/error_case.tape.json")\n',
        encoding="utf-8",
    )

    rep = analyze_suite_coverage(
        cas_dir,
        tests_dir=tests_dir,
        required_tools=["get_user"],
        require_stream=True,
    )
    assert isinstance(rep, SuiteCoverageReport)
    assert rep.passed is True
    assert rep.total_cassettes == 4
    assert rep.providers_covered == ("anthropic", "openai")
    assert rep.tools_covered == ("get_user",)
    assert len(rep.duplicate_groups) == 1
    assert len(rep.empty_cassettes) == 1
    assert any("empty.tape.json" in p for p in rep.orphan_cassettes)
    assert "Cassette Suite Coverage" in render_coverage_markdown(rep)


def test_coverage_gates_fail_when_configured(tmp_path: Path) -> None:
    cas_dir = tmp_path / "cassettes"
    cas_dir.mkdir()
    CassetteBuilder(cas_dir / "only.tape.json").add_openai_chat("Hi", reply="Ok").build().save()

    rep_tool = analyze_suite_coverage(cas_dir, required_tools=["search_db"])
    assert rep_tool.passed is False
    assert rep_tool.missing_required_tools == ("search_db",)

    rep_stream = analyze_suite_coverage(cas_dir, require_stream=True)
    assert rep_stream.passed is False


def test_coverage_cli_json_and_strict_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_dir = tmp_path / "suite"
    cas_dir.mkdir()
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    CassetteBuilder(cas_dir / "used.tape.json").add_openai_chat("A", reply="B").build().save()
    CassetteBuilder(cas_dir / "unused.tape.json").add_openai_chat("A", reply="B").build().save()
    (tests_dir / "test_used.py").write_text('PATH = "used.tape.json"\n', encoding="utf-8")

    rc_ok = main(["coverage", str(cas_dir), "--tests-dir", str(tests_dir), "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["duplicate_groups"]) == 1
    assert len(payload["orphan_cassettes"]) == 1

    rc_dup = main(["coverage", str(cas_dir), "--fail-on-duplicates"])
    assert rc_dup == 1
    _ = capsys.readouterr()

    rc_orphan = main(["coverage", str(cas_dir), "--tests-dir", str(tests_dir), "--fail-on-orphans"])
    assert rc_orphan == 1
    _ = capsys.readouterr()
    assert "analyze_suite_coverage" in rhinotape.__all__


def test_coverage_strips_uppercase_multi_part_cassette_extensions(tmp_path: Path) -> None:
    cas_dir = tmp_path / "upper_cassettes"
    cas_dir.mkdir()
    tests_dir = tmp_path / "upper_tests"
    tests_dir.mkdir()

    upper_cas = cas_dir / "FLOW_UP.TAPE.JSON.GZ"
    CassetteBuilder(upper_cas).add_openai_chat("hi", reply="ok").build().save()
    (tests_dir / "test_upper.py").write_text('@pytest.mark.tape("FLOW_UP")\n', encoding="utf-8")

    rep = analyze_suite_coverage(cas_dir, tests_dir=tests_dir)
    assert rep.total_cassettes == 1
    assert rep.orphan_cassettes == ()

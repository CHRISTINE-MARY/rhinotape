"""Invalid --match-on and --redact-pii values give a clean CLI error, not a traceback (#73)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main


def test_heal_rejects_unknown_match_on_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tape = tmp_path / "a.tape.json"
    Cassette(path=tape, interactions=[]).save()

    rc = cli_main(["heal", str(tape), "--match-on", "bogus"])

    assert rc == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: ")
    assert "bogus" in err


def test_mcp_proxy_rejects_unknown_pii_preset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tape = tmp_path / "mcp.tape.json"

    rc = cli_main(["mcp-proxy", "--tape", str(tape), "--redact-pii", "bogus"])

    assert rc == 1
    assert "Error: Unknown PII preset 'bogus'" in capsys.readouterr().err
    assert not tape.exists()


def test_import_rejects_unknown_pii_preset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "trace.har"
    source.write_text('{"log": {"entries": []}}', encoding="utf-8")
    output = tmp_path / "out.tape.json"

    rc = cli_main(["import", str(source), "-o", str(output), "--redact-pii", "bogus"])

    assert rc == 1
    assert "Error: Unknown PII preset 'bogus'" in capsys.readouterr().err
    assert not output.exists()


def test_dataset_rejects_unknown_pii_preset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["dataset", str(tmp_path), "--redact-pii", "bogus"])

    assert rc == 1
    captured = capsys.readouterr()
    assert "Error: Unknown PII preset 'bogus'" in captured.err
    assert captured.out == ""

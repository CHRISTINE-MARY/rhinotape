"""Tests for lazy CLI submodule imports, single-subcommand parser dispatch, and constant parity."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import rhinotape.cli as cli_mod
from rhinotape import CassetteBuilder
from rhinotape.dataset import SUPPORTED_DATASET_FORMATS as DATASET_FORMATS_SRC
from rhinotape.pseudonymize import PSEUDO_SALT_ENV as PSEUDO_SALT_ENV_SRC


def test_cli_inlined_parser_constants_match_canonical_modules() -> None:
    assert cli_mod.PSEUDO_SALT_ENV == PSEUDO_SALT_ENV_SRC
    assert cli_mod.SUPPORTED_DATASET_FORMATS == DATASET_FORMATS_SRC


def test_cli_import_defers_heavy_submodules_in_fresh_process() -> None:
    src_dir = str(Path(cli_mod.__file__).resolve().parents[1])
    code = (
        "import sys; import rhinotape.cli; "
        "heavy = ['rhinotape.cas_store', 'rhinotape.eval_runner', 'rhinotape.fuzz', "
        "'rhinotape.compare', 'rhinotape.sqlite_store']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": src_dir},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_lazy_getattr_and_targeted_subcommand_dispatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Backwards-compatible PEP 562 attribute access on rhinotape.cli
    assert callable(cli_mod.rehash_cassette)
    with pytest.raises(AttributeError):
        _ = cli_mod._nonexistent_cli_symbol_xyz

    cass_path = tmp_path / "one.tape.json"
    CassetteBuilder(cass_path).add_openai_chat("hi", reply="hello").save()

    # Known top-level subcommand uses targeted single-command parser
    assert cli_mod.main(["summary", str(cass_path), "--json"]) == 0
    assert "one.tape.json" in capsys.readouterr().out

    # Nested subparser command (e.g., lineage) still builds its nested subparsers properly
    assert cli_mod.main(["lineage", "verify", str(cass_path)]) == 0
    capsys.readouterr()

    # --version fast path and unknown subcommand fallback both behave identically to argparse
    with pytest.raises(SystemExit) as ver_exc:
        cli_mod.main(["--version"])
    assert ver_exc.value.code == 0
    assert "rhinotape" in capsys.readouterr().out

    with pytest.raises(SystemExit) as bad_exc:
        cli_mod.main(["not-a-real-subcommand"])
    assert bad_exc.value.code == 2
    capsys.readouterr()

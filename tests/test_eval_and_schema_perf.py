"""Tests for eval_runner cassette caching, lazy imports, Draft-07 tuple schemas, and regex cache."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from rhinotape import CassetteBuilder, validate_json_schema
from rhinotape.cassette import Cassette
from rhinotape.eval_runner import run_eval_suite


def test_validate_json_schema_draft07_tuple_items_and_unique_items_collision() -> None:
    tuple_schema = {
        "type": "array",
        "items": [{"type": "string"}, {"type": "integer"}],
        "additionalItems": False,
    }
    issues = validate_json_schema([999, "wrong", "extra"], tuple_schema)
    assert [iss.path for iss in issues] == ["$[0]", "$[1]", "$[2]"]
    assert issues[2].keyword == "additionalItems"

    # Draft-07 tuple items with schema dict in additionalItems
    open_tuple = {
        "type": "array",
        "items": [{"type": "string"}],
        "additionalItems": {"type": "boolean"},
    }
    assert validate_json_schema(["head", True, False], open_tuple) == []
    bad_tail = validate_json_schema(["head", 123], open_tuple)
    assert len(bad_tail) == 1
    assert bad_tail[0].path == "$[1]"

    # uniqueItems canonical key must not collide on ',str:' inside strings
    assert (
        validate_json_schema([["a,str:b"], ["a", "b"]], {"type": "array", "uniqueItems": True})
        == []
    )
    dup = validate_json_schema([["a,str:b"], ["a,str:b"]], {"type": "array", "uniqueItems": True})
    assert len(dup) == 1
    assert dup[0].keyword == "uniqueItems"


def test_eval_runner_loads_shared_cassette_once_and_defers_optional_validators(
    tmp_path: Path,
) -> None:
    cass_path = tmp_path / "shared.tape.json"
    CassetteBuilder(cass_path).add_openai_chat("hello", reply='{"ok": true}', model="gpt-4o").save()

    suite = {
        "name": "dedup_load_suite",
        "cases": [
            {"name": f"case_{i}", "cassette": "shared.tape.json", "no_errors": True}
            for i in range(6)
        ],
    }
    real_load = Cassette.load
    load_count = 0

    def _counting_load(*args: object, **kwargs: object) -> Cassette:
        nonlocal load_count
        load_count += 1
        return real_load(*args, **kwargs)  # type: ignore[arg-type]

    with patch.object(Cassette, "load", side_effect=_counting_load):
        report = run_eval_suite(suite, base_dir=tmp_path)
    assert report.passed_cases == 6
    assert load_count == 1

    # Fresh subprocess importing eval_runner should not eagerly import grounding or jsonschema
    import rhinotape.eval_runner as er_mod

    src_dir = str(Path(er_mod.__file__).resolve().parents[1])
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import rhinotape.eval_runner; "
                "assert 'rhinotape.grounding' not in sys.modules; "
                "assert 'rhinotape.jsonschema_validator' not in sys.modules"
            ),
        ],
        env={**os.environ, "PYTHONPATH": src_dir},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

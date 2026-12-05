"""Tests for PEP 562 lazy package/store exports and deferred pytest plugin imports."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import rhinotape
import rhinotape.pytest_plugin as pytest_plugin
from rhinotape.models import TapeMode


def _run_clean_python(code: str) -> dict[str, Any]:
    src_root = str(Path(rhinotape.__file__).resolve().parents[1])
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing}" if existing else src_root
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    result: dict[str, Any] = json.loads(proc.stdout)
    return result


def test_rhinotape_all_exports_resolve_and_cache_in_dict() -> None:
    exported = rhinotape.__all__
    assert len(exported) >= 1050
    assert exported == sorted(exported)
    assert len(exported) == len(set(exported))
    assert "resolve_model_price" in exported
    assert "__version__" in exported

    for name in exported:
        value = getattr(rhinotape, name)
        assert name in rhinotape.__dict__, f"{name!r} was not cached in rhinotape.__dict__"
        assert rhinotape.__dict__[name] is value
        assert getattr(rhinotape, name) is value


def test_rhinotape_dir_and_unknown_attribute_errors() -> None:
    names = dir(rhinotape)
    assert names == sorted(names)
    assert set(rhinotape.__all__).issubset(set(names))

    missing_attr = "nonexistent_xyz"
    with pytest.raises(AttributeError, match="has no attribute 'nonexistent_xyz'"):
        getattr(rhinotape, missing_attr)

    for bad_attr in ("__nonexistent_dunder__", "invalid.dotted.attr"):
        with pytest.raises(AttributeError):
            getattr(rhinotape, bad_attr)


def test_clean_subprocess_import_rhinotape_loads_minimal_modules() -> None:
    data = _run_clean_python(
        """
import json, sys
import rhinotape

rt_mods_initial = sorted(
    m for m in sys.modules if m == "rhinotape" or m.startswith("rhinotape.")
)
dir_names = set(dir(rhinotape))
rt_mods_after_dir = sorted(
    m for m in sys.modules if m == "rhinotape" or m.startswith("rhinotape.")
)

# Resolve a single lightweight symbol and a submodule attribute
fn = rhinotape.resolve_model_price
fn_cached = "resolve_model_price" in rhinotape.__dict__
submod = rhinotape.bedrock_adapter
submod_cached = rhinotape.__dict__.get("bedrock_adapter") is submod

print(json.dumps({
    "version": rhinotape.__version__,
    "rt_mods_initial": rt_mods_initial,
    "rt_mods_after_dir": rt_mods_after_dir,
    "has_tape_session_in_dir": "TapeSession" in dir_names,
    "has_resolve_price_in_dir": "resolve_model_price" in dir_names,
    "session_loaded": "rhinotape.session" in sys.modules,
    "sqlite3_loaded": "sqlite3" in sys.modules,
    "cas_store_loaded": "rhinotape.cas_store" in sys.modules,
    "fn_callable": callable(fn),
    "fn_cached": fn_cached,
    "submod_name": submod.__name__,
    "submod_cached": submod_cached,
}))
"""
    )
    assert isinstance(data["version"], str) and data["version"]
    assert len(data["rt_mods_initial"]) <= 4
    assert data["rt_mods_initial"] == ["rhinotape", "rhinotape._version"]
    assert data["rt_mods_after_dir"] == ["rhinotape", "rhinotape._version"]
    assert data["has_tape_session_in_dir"] is True
    assert data["has_resolve_price_in_dir"] is True
    assert data["session_loaded"] is False
    assert data["sqlite3_loaded"] is False
    assert data["cas_store_loaded"] is False
    assert data["fn_callable"] is True
    assert data["fn_cached"] is True
    assert data["submod_name"] == "rhinotape.bedrock_adapter"
    assert data["submod_cached"] is True


def test_clean_subprocess_stores_defers_sqlite_and_cas_until_accessed() -> None:
    data = _run_clean_python(
        """
import json, sys
import rhinotape.stores as stores

initial_sqlite3 = "sqlite3" in sys.modules
initial_sqlite_store = "rhinotape.sqlite_store" in sys.modules
initial_cas_store = "rhinotape.cas_store" in sys.modules

store_dir = set(dir(stores))
after_dir_sqlite3 = "sqlite3" in sys.modules
after_dir_cas_store = "rhinotape.cas_store" in sys.modules

try:
    getattr(stores, "nonexistent_xyz")
    missing_raised = False
except AttributeError:
    missing_raised = True

# Access S3CassetteStore -> loads cas_store, still does NOT load sqlite3
s3_cls = stores.S3CassetteStore
http_cls = stores.HTTPCassetteStore
tiered_cls = stores.TieredCassetteStore
after_s3_cas_loaded = "rhinotape.cas_store" in sys.modules
after_s3_sqlite3_loaded = "sqlite3" in sys.modules
s3_cached = stores.__dict__.get("S3CassetteStore") is s3_cls

# Access SQLiteCassetteStore -> now loads sqlite3 and sqlite_store
sql_cls = stores.SQLiteCassetteStore
hit_cls = stores.CassetteSearchHit
search_fn = stores.search_cassettes
after_sql_sqlite3_loaded = "sqlite3" in sys.modules
after_sql_store_loaded = "rhinotape.sqlite_store" in sys.modules
sql_cached = (
    stores.__dict__.get("SQLiteCassetteStore") is sql_cls
    and stores.__dict__.get("CassetteSearchHit") is hit_cls
    and stores.__dict__.get("search_cassettes") is search_fn
)

print(json.dumps({
    "initial_sqlite3": initial_sqlite3,
    "initial_sqlite_store": initial_sqlite_store,
    "initial_cas_store": initial_cas_store,
    "all_in_dir": set(stores.__all__).issubset(store_dir),
    "after_dir_sqlite3": after_dir_sqlite3,
    "after_dir_cas_store": after_dir_cas_store,
    "missing_raised": missing_raised,
    "after_s3_cas_loaded": after_s3_cas_loaded,
    "after_s3_sqlite3_loaded": after_s3_sqlite3_loaded,
    "s3_cached": s3_cached,
    "http_ok": http_cls.__name__ == "HTTPCassetteStore",
    "tiered_ok": tiered_cls.__name__ == "TieredCassetteStore",
    "after_sql_sqlite3_loaded": after_sql_sqlite3_loaded,
    "after_sql_store_loaded": after_sql_store_loaded,
    "sql_cached": sql_cached,
}))
"""
    )
    assert data["initial_sqlite3"] is False
    assert data["initial_sqlite_store"] is False
    assert data["initial_cas_store"] is False
    assert data["all_in_dir"] is True
    assert data["after_dir_sqlite3"] is False
    assert data["after_dir_cas_store"] is False
    assert data["missing_raised"] is True
    assert data["after_s3_cas_loaded"] is True
    assert data["after_s3_sqlite3_loaded"] is False
    assert data["s3_cached"] is True
    assert data["http_ok"] is True
    assert data["tiered_ok"] is True
    assert data["after_sql_sqlite3_loaded"] is True
    assert data["after_sql_store_loaded"] is True
    assert data["sql_cached"] is True


def test_clean_subprocess_pytest_plugin_defers_runtime_imports() -> None:
    assert list(pytest_plugin._TAPE_MODE_CHOICES) == [m.value for m in TapeMode]
    assert pytest_plugin._DEFAULT_TAPE_MODE == TapeMode.ONCE.value

    data = _run_clean_python(
        """
import json, sys
import rhinotape.pytest_plugin

rt_mods = sorted(m for m in sys.modules if m == "rhinotape" or m.startswith("rhinotape."))
heavy = [
    "rhinotape.session",
    "rhinotape.scrubbing",
    "rhinotape.pricing",
    "rhinotape.cassette",
    "rhinotape.crypto",
    "rhinotape.html_report",
    "httpx",
    "sqlite3",
]
loaded_heavy = [m for m in heavy if m in sys.modules]
print(json.dumps({
    "rt_mods": rt_mods,
    "loaded_heavy": loaded_heavy,
}))
"""
    )
    assert len(data["rt_mods"]) <= 4
    assert data["rt_mods"] == [
        "rhinotape",
        "rhinotape._version",
        "rhinotape.pytest_plugin",
    ]
    assert data["loaded_heavy"] == []

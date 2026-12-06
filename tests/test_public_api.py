"""Public API surface (__all__) and PEP 561 py.typed audit tests (Wave 111)."""

from __future__ import annotations

from pathlib import Path

import rhinotape


def test_public_all_exports_sorted_and_present() -> None:
    exported = rhinotape.__all__
    assert len(exported) == len(set(exported)), "Duplicate entries in rhinotape.__all__"
    assert exported == sorted(exported), "rhinotape.__all__ should remain sorted alphabetically"
    for symbol in exported:
        assert hasattr(rhinotape, symbol), f"Missing exported symbol: {symbol}"


def test_py_typed_marker_present() -> None:
    pkg_dir = Path(rhinotape.__file__).parent
    assert (pkg_dir / "py.typed").is_file()


def test_init_pyi_stub_stays_in_exact_sync_with_runtime_all() -> None:
    import ast

    pkg_dir = Path(rhinotape.__file__).parent
    stub_path = pkg_dir / "__init__.pyi"
    assert stub_path.is_file(), "Expected PEP 561 __init__.pyi stub alongside __init__.py"

    tree = ast.parse(stub_path.read_text(encoding="utf-8"))
    stub_all: list[str] | None = None
    reexported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module != "__future__":
            for alias in node.names:
                reexported.add(alias.asname or alias.name)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
        ):
            stub_all = ast.literal_eval(node.value)

    assert stub_all is not None
    assert stub_all == rhinotape.__all__
    assert reexported == set(rhinotape.__all__)

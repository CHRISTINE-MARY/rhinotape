"""Pluggable CassetteStore protocol and built-in Memory/File store implementations."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.crypto import is_encrypted_cassette_path, resolve_encryption_key
from rhinotape.models import TapeNotFoundError

if TYPE_CHECKING:
    from rhinotape.cas_store import (
        HTTPCassetteStore,
        S3CassetteStore,
        TieredCassetteStore,
    )
    from rhinotape.sqlite_store import (
        CassetteSearchHit,
        SQLiteCassetteStore,
        search_cassettes,
    )

__all__ = [
    "CassetteSearchHit",
    "CassetteStore",
    "FileCassetteStore",
    "HTTPCassetteStore",
    "MemoryCassetteStore",
    "S3CassetteStore",
    "SQLiteCassetteStore",
    "TieredCassetteStore",
    "search_cassettes",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CassetteSearchHit": ("rhinotape.sqlite_store", "CassetteSearchHit"),
    "HTTPCassetteStore": ("rhinotape.cas_store", "HTTPCassetteStore"),
    "S3CassetteStore": ("rhinotape.cas_store", "S3CassetteStore"),
    "SQLiteCassetteStore": ("rhinotape.sqlite_store", "SQLiteCassetteStore"),
    "TieredCassetteStore": ("rhinotape.cas_store", "TieredCassetteStore"),
    "search_cassettes": ("rhinotape.sqlite_store", "search_cassettes"),
}


@runtime_checkable
class CassetteStore(Protocol):
    """Protocol for pluggable cassette persistence backends (memory, filesystem, S3, Redis)."""

    def exists(self, key: str) -> bool: ...

    def load(self, key: str) -> Cassette: ...

    def save(self, key: str, cassette: Cassette) -> None: ...

    def delete(self, key: str) -> bool: ...

    def list_keys(self) -> list[str]: ...


class MemoryCassetteStore:
    """Thread-safe in-memory CassetteStore ideal for ephemeral tests and benchmarks."""

    def __init__(
        self,
        *,
        compress: bool = False,
        encryption_key: str | bytes | None = None,
    ) -> None:
        self._compress = compress
        self._encryption_key = encryption_key
        self._lock = threading.Lock()
        self._data: dict[str, bytes] = {}

    def exists(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    def load(self, key: str) -> Cassette:
        with self._lock:
            raw = self._data.get(key)
        if raw is None:
            raise TapeNotFoundError(f"Cassette key not found in MemoryCassetteStore: {key!r}")
        return Cassette.from_bytes(raw, path=Path(key), encryption_key=self._encryption_key)

    def save(self, key: str, cassette: Cassette) -> None:
        key_name = Path(key).name
        eff_key = (
            resolve_encryption_key(self._encryption_key)
            if (self._encryption_key is not None or is_encrypted_cassette_path(key_name))
            else None
        )
        raw = cassette.to_bytes(
            compress=self._compress or Path(key).suffix.lower() == ".gz",
            encryption_key=eff_key,
        )
        with self._lock:
            self._data[key] = raw

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def list_keys(self) -> list[str]:
        with self._lock:
            return sorted(self._data.keys())

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


class FileCassetteStore:
    """Filesystem-backed CassetteStore rooted at a directory (with path-traversal guard)."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        encryption_key: str | bytes | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self._encryption_key = encryption_key

    def _resolve_key(self, key: str) -> Path:
        raw = Path(key)
        if raw.is_absolute() or key.startswith(("/", "\\")):
            raise ValueError(f"Cassette store key must be relative, got {key!r}")
        target = (self.root_dir / raw).resolve()
        if target == self.root_dir or not target.is_relative_to(self.root_dir):
            raise ValueError(f"Cassette store key escapes root directory: {key!r}")
        return target

    def exists(self, key: str) -> bool:
        return self._resolve_key(key).is_file()

    def load(self, key: str) -> Cassette:
        return Cassette.load(self._resolve_key(key), encryption_key=self._encryption_key)

    def save(self, key: str, cassette: Cassette) -> None:
        target = self._resolve_key(key)
        cassette.clone(target).save(encryption_key=self._encryption_key)

    def delete(self, key: str) -> bool:
        target = self._resolve_key(key)
        if not target.is_file():
            return False
        target.unlink()
        return True

    def list_keys(self) -> list[str]:
        if not self.root_dir.is_dir():
            return []
        return [
            p.relative_to(self.root_dir).as_posix()
            for p in iter_cassette_files(self.root_dir)
            if p.resolve().is_relative_to(self.root_dir)
        ]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

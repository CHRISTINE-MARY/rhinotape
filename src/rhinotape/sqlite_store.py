"""Indexed SQLite cassette store and cross-corpus search engine."""

from __future__ import annotations

import fnmatch
import json
import math
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.crypto import is_encrypted_cassette_path, resolve_encryption_key
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "CassetteSearchHit",
    "SQLiteCassetteStore",
    "search_cassettes",
]

_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})
_UPSERT_CASSETTE_SQL = """
INSERT INTO cassettes (
    key, payload, recorded_at, calls,
    providers_json, models_json, tools_json,
    total_tokens, estimated_cost_usd, latency_ms,
    has_errors, search_text
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(key) DO UPDATE SET
    payload = excluded.payload,
    recorded_at = excluded.recorded_at,
    calls = excluded.calls,
    providers_json = excluded.providers_json,
    models_json = excluded.models_json,
    tools_json = excluded.tools_json,
    total_tokens = excluded.total_tokens,
    estimated_cost_usd = excluded.estimated_cost_usd,
    latency_ms = excluded.latency_ms,
    has_errors = excluded.has_errors,
    search_text = excluded.search_text
"""


@dataclass(frozen=True)
class CassetteSearchHit:
    """Single cassette match returned by SQLiteCassetteStore.query or search_cassettes."""

    key: str
    recorded_at: str
    calls: int
    providers: tuple[str, ...]
    models: tuple[str, ...]
    total_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    has_errors: bool
    tools: tuple[str, ...]
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "recorded_at": self.recorded_at,
            "calls": self.calls,
            "providers": list(self.providers),
            "models": list(self.models),
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 8),
            "latency_ms": round(self.latency_ms, 2),
            "has_errors": self.has_errors,
            "tools": list(self.tools),
            "snippet": self.snippet,
        }


def _validate_store_key(key: str) -> str:
    if not key or "\x00" in key:
        raise ValueError(f"Cassette store key must be a non-empty relative path, got {key!r}")
    normalized = key.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Cassette store key must be relative, got {key!r}")
    posix = PurePosixPath(normalized)
    if ".." in posix.parts or posix.as_posix() in {"", ".", ".."}:
        raise ValueError(f"Cassette store key escapes root directory: {key!r}")
    return posix.as_posix()


def _body_to_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    try:
        return json.dumps(body, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(body)


def _collect_interaction_search_parts(inter: Interaction) -> list[str]:
    parts: list[str] = [inter.request.url]
    req_txt = _body_to_text(inter.request.body)
    if req_txt:
        parts.append(req_txt)
    if inter.llm.thinking:
        parts.append(inter.llm.thinking)
    if inter.llm.text:
        parts.append(inter.llm.text)
    for tc in inter.llm.tool_calls:
        parts.append(tc.name)
        if tc.arguments:
            parts.append(_body_to_text(tc.arguments))
    if not inter.llm.text and inter.response.body is not None:
        resp_txt = _body_to_text(inter.response.body)
        if resp_txt:
            parts.append(resp_txt)
    return parts


def _extract_index_metadata(
    cassette: Cassette,
    *,
    include_text: bool,
) -> dict[str, Any]:
    providers_set: set[str] = set()
    models_set: set[str] = set()
    tools_set: set[str] = set()
    total_tokens = 0
    total_cost = 0.0
    total_latency = 0.0
    has_errors = False
    search_parts: list[str] = []

    for inter in cassette.interactions:
        if inter.llm.provider:
            providers_set.add(inter.llm.provider)
        if inter.llm.model:
            models_set.add(inter.llm.model)
        for tc in inter.llm.tool_calls:
            if tc.name:
                tools_set.add(tc.name)
        total_tokens += inter.llm.usage.total_tokens
        if math.isfinite(inter.llm.estimated_cost_usd):
            total_cost += inter.llm.estimated_cost_usd
        if math.isfinite(inter.latency_ms):
            total_latency += inter.latency_ms
        if inter.response.status_code >= 400:
            has_errors = True
        if include_text:
            search_parts.extend(_collect_interaction_search_parts(inter))

    search_text = " ".join(" ".join(search_parts).split()) if include_text else ""
    return {
        "recorded_at": cassette.recorded_at,
        "calls": len(cassette.interactions),
        "providers": tuple(sorted(providers_set)),
        "models": tuple(sorted(models_set)),
        "tools": tuple(sorted(tools_set)),
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_cost, 8),
        "latency_ms": round(total_latency, 2),
        "has_errors": has_errors,
        "search_text": search_text,
    }


def _match_filter(values: Iterable[str], pattern: str) -> bool:
    needle = pattern.strip().casefold()
    if not needle:
        return True
    has_glob = any(ch in needle for ch in "*?[")
    for val in values:
        cand = val.casefold()
        if has_glob:
            if fnmatch.fnmatchcase(cand, needle):
                return True
        elif needle in cand:
            return True
    return False


def _make_snippet(search_text: str, query_text: str | None) -> str:
    if not search_text:
        return ""
    if query_text:
        needle = query_text.strip()
        if needle:
            pos = search_text.casefold().find(needle.casefold())
            if pos >= 0:
                start = max(0, pos - 40)
                end = min(len(search_text), pos + len(needle) + 80)
                excerpt = search_text[start:end].strip()
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(search_text) else ""
                return f"{prefix}{excerpt}{suffix}"
    if len(search_text) <= 120:
        return search_text
    return search_text[:117] + "..."


class SQLiteCassetteStore:
    """Thread-safe SQLite-backed CassetteStore with indexed corpus search."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        compress: bool = True,
        encryption_key: str | bytes | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._compress = compress
        self._encryption_key = encryption_key
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS cassettes (
                key TEXT PRIMARY KEY,
                payload BLOB NOT NULL,
                recorded_at TEXT NOT NULL,
                calls INTEGER NOT NULL,
                providers_json TEXT NOT NULL,
                models_json TEXT NOT NULL,
                tools_json TEXT NOT NULL,
                total_tokens INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                has_errors INTEGER NOT NULL,
                search_text TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_cassettes_tokens
                ON cassettes (total_tokens);
            CREATE INDEX IF NOT EXISTS idx_cassettes_cost
                ON cassettes (estimated_cost_usd);
            CREATE INDEX IF NOT EXISTS idx_cassettes_errors
                ON cassettes (has_errors);
            CREATE INDEX IF NOT EXISTS idx_cassettes_recorded_at
                ON cassettes (recorded_at);
            """
        )
        self._conn.commit()

    def __enter__(self) -> SQLiteCassetteStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def exists(self, key: str) -> bool:
        clean_key = _validate_store_key(key)
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM cassettes WHERE key = ? LIMIT 1",
                (clean_key,),
            ).fetchone()
            return row is not None

    def load(self, key: str) -> Cassette:
        clean_key = _validate_store_key(key)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM cassettes WHERE key = ?",
                (clean_key,),
            ).fetchone()
        if row is None:
            raise TapeNotFoundError(f"Cassette key not found in SQLiteCassetteStore: {key!r}")
        raw = bytes(row["payload"])
        return Cassette.from_bytes(
            raw,
            path=Path(clean_key),
            encryption_key=self._encryption_key,
        )

    def _build_upsert_params(self, key: str, cassette: Cassette) -> tuple[Any, ...]:
        clean_key = _validate_store_key(key)
        key_name = Path(clean_key).name
        is_enc = self._encryption_key is not None or is_encrypted_cassette_path(key_name)
        eff_key = resolve_encryption_key(self._encryption_key) if is_enc else None
        raw = cassette.to_bytes(
            compress=self._compress or Path(clean_key).suffix.lower() == ".gz",
            encryption_key=eff_key,
        )
        meta = _extract_index_metadata(cassette, include_text=not is_enc)
        return (
            clean_key,
            sqlite3.Binary(raw),
            meta["recorded_at"],
            meta["calls"],
            json.dumps(list(meta["providers"])),
            json.dumps(list(meta["models"])),
            json.dumps(list(meta["tools"])),
            meta["total_tokens"],
            meta["estimated_cost_usd"],
            meta["latency_ms"],
            1 if meta["has_errors"] else 0,
            meta["search_text"],
        )

    def save(self, key: str, cassette: Cassette) -> None:
        params = self._build_upsert_params(key, cassette)
        with self._lock:
            self._conn.execute(_UPSERT_CASSETTE_SQL, params)
            self._conn.commit()

    def delete(self, key: str) -> bool:
        clean_key = _validate_store_key(key)
        with self._lock:
            cur = self._conn.execute("DELETE FROM cassettes WHERE key = ?", (clean_key,))
            self._conn.commit()
            return cur.rowcount > 0

    def list_keys(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT key FROM cassettes ORDER BY key ASC").fetchall()
            return [str(r["key"]) for r in rows]

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM cassettes")
            self._conn.commit()

    def query(
        self,
        *,
        text: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        tool: str | None = None,
        min_cost_usd: float | None = None,
        max_cost_usd: float | None = None,
        only_errors: bool = False,
        limit: int = 100,
    ) -> list[CassetteSearchHit]:
        limit_obj: object = limit
        if isinstance(limit_obj, bool) or not isinstance(limit_obj, int) or limit_obj < 1:
            raise ValueError(f"limit must be a positive integer, got {limit!r}")

        text_needle = text.strip().casefold() if text else ""
        clauses: list[str] = []
        params: list[Any] = []
        if min_cost_usd is not None:
            clauses.append("estimated_cost_usd >= ?")
            params.append(float(min_cost_usd))
        if max_cost_usd is not None:
            clauses.append("estimated_cost_usd <= ?")
            params.append(float(max_cost_usd))
        if only_errors:
            clauses.append("has_errors = 1")

        has_post_filters = bool(provider or model or tool or text_needle)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if not has_post_filters:
            limit_sql = " LIMIT ?"
            params.append(limit)
        sql = (
            "SELECT key, recorded_at, calls, providers_json, models_json, tools_json, "
            "total_tokens, estimated_cost_usd, latency_ms, has_errors, search_text "
            f"FROM cassettes {where_sql} ORDER BY recorded_at DESC, key ASC{limit_sql}"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        hits: list[CassetteSearchHit] = []
        for row in rows:
            row_key = str(row["key"])
            search_text = str(row["search_text"])

            if not search_text and (
                self._encryption_key is not None or is_encrypted_cassette_path(Path(row_key).name)
            ):
                try:
                    loaded_enc = self.load(row_key)
                    search_text = str(
                        _extract_index_metadata(loaded_enc, include_text=True)["search_text"]
                    )
                except Exception:
                    search_text = ""

            if text_needle and text_needle not in search_text.casefold():
                continue

            providers = tuple(str(x) for x in json.loads(str(row["providers_json"])))
            if provider and not _match_filter(providers, provider):
                continue
            models = tuple(str(x) for x in json.loads(str(row["models_json"])))
            if model and not _match_filter(models, model):
                continue
            tools = tuple(str(x) for x in json.loads(str(row["tools_json"])))
            if tool and not _match_filter(tools, tool):
                continue

            hits.append(
                CassetteSearchHit(
                    key=row_key,
                    recorded_at=str(row["recorded_at"]),
                    calls=int(row["calls"]),
                    providers=providers,
                    models=models,
                    total_tokens=int(row["total_tokens"]),
                    estimated_cost_usd=float(row["estimated_cost_usd"]),
                    latency_ms=float(row["latency_ms"]),
                    has_errors=bool(row["has_errors"]),
                    tools=tools,
                    snippet=_make_snippet(search_text, text),
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def import_directory(
        self,
        root_dir: str | Path,
        *,
        encryption_key: str | bytes | None = None,
    ) -> int:
        """Load all cassette files under `root_dir` into this SQLite store in a single commit."""
        root = Path(root_dir).resolve()
        if not root.is_dir():
            raise TapeNotFoundError(f"Directory not found: {root}")
        eff_load_key = self._encryption_key if encryption_key is None else encryption_key
        batch: list[tuple[Any, ...]] = []
        for path in iter_cassette_files(root):
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                continue
            rel_key = resolved.relative_to(root).as_posix()
            cassette = Cassette.load(resolved, encryption_key=eff_load_key)
            batch.append(self._build_upsert_params(rel_key, cassette))
        if batch:
            with self._lock:
                self._conn.executemany(_UPSERT_CASSETTE_SQL, batch)
                self._conn.commit()
        return len(batch)

    def export_directory(self, dest_dir: str | Path) -> int:
        """Write every cassette stored in SQLite out to `dest_dir` preserving relative keys."""
        root = Path(dest_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        count = 0
        for key in self.list_keys():
            clean_key = _validate_store_key(key)
            target = (root / clean_key).resolve()
            if target == root or not target.is_relative_to(root):
                raise ValueError(f"Cassette store key escapes destination directory: {key!r}")
            cassette = self.load(clean_key)
            cassette.clone(target).save(encryption_key=self._encryption_key)
            count += 1
        return count


def search_cassettes(
    target: str | Path,
    *,
    text: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    tool: str | None = None,
    min_cost_usd: float | None = None,
    max_cost_usd: float | None = None,
    only_errors: bool = False,
    limit: int = 50,
    encryption_key: str | bytes | None = None,
) -> list[CassetteSearchHit]:
    """Search either a SQLite cassette database or a cassette file/directory."""
    limit_obj: object = limit
    if isinstance(limit_obj, bool) or not isinstance(limit_obj, int) or limit_obj < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")

    target_path = Path(target)
    if not target_path.exists():
        raise TapeNotFoundError(f"Search target not found: {target_path}")

    if target_path.is_file() and target_path.suffix.lower() in _SQLITE_SUFFIXES:
        with SQLiteCassetteStore(target_path, encryption_key=encryption_key) as store:
            return store.query(
                text=text,
                provider=provider,
                model=model,
                tool=tool,
                min_cost_usd=min_cost_usd,
                max_cost_usd=max_cost_usd,
                only_errors=only_errors,
                limit=limit,
            )

    if target_path.is_file():
        files = [target_path]
        base_dir: Path | None = None
    else:
        files = iter_cassette_files(target_path)
        base_dir = target_path.resolve()

    text_needle = text.strip().casefold() if text else ""
    hits: list[CassetteSearchHit] = []
    for fpath in files:
        resolved = fpath.resolve()
        if base_dir is not None and not resolved.is_relative_to(base_dir):
            continue
        cassette = Cassette.load(resolved, encryption_key=encryption_key)
        meta = _extract_index_metadata(cassette, include_text=True)
        cost = float(meta["estimated_cost_usd"])
        if min_cost_usd is not None and cost < float(min_cost_usd):
            continue
        if max_cost_usd is not None and cost > float(max_cost_usd):
            continue
        if only_errors and not bool(meta["has_errors"]):
            continue
        if provider and not _match_filter(meta["providers"], provider):
            continue
        if model and not _match_filter(meta["models"], model):
            continue
        if tool and not _match_filter(meta["tools"], tool):
            continue
        search_text = str(meta["search_text"])
        if text_needle and text_needle not in search_text.casefold():
            continue

        rel_key = fpath.name if base_dir is None else resolved.relative_to(base_dir).as_posix()
        hits.append(
            CassetteSearchHit(
                key=rel_key,
                recorded_at=str(meta["recorded_at"]),
                calls=int(meta["calls"]),
                providers=meta["providers"],
                models=meta["models"],
                total_tokens=int(meta["total_tokens"]),
                estimated_cost_usd=cost,
                latency_ms=float(meta["latency_ms"]),
                has_errors=bool(meta["has_errors"]),
                tools=meta["tools"],
                snippet=_make_snippet(search_text, text),
            )
        )

    hits.sort(key=lambda h: h.key)
    hits.sort(key=lambda h: h.recorded_at, reverse=True)
    return hits[:limit]

"""Tests for Wave 19 SQLiteCassetteStore and corpus search."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import pytest

from rhinotape import (
    CassetteBuilder,
    CassetteSearchHit,
    CassetteStore,
    SQLiteCassetteStore,
    TapeNotFoundError,
    search_cassettes,
)
from rhinotape.cli import main as cli_main


def test_sqlite_store_crud_protocol_and_directory_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "tapes.sqlite3"
    c1 = (
        CassetteBuilder(tmp_path / "alpha.tape.json")
        .add_openai_chat(
            "Find weather in Tokyo",
            reply="Sunny in Tokyo",
            model="gpt-4o",
            tool_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
        )
        .build()
    )
    c2 = (
        CassetteBuilder(tmp_path / "beta.tape.json")
        .add_anthropic_message(
            "Summarize invoice #99", reply="Total due $42", model="claude-3-5-sonnet-20241022"
        )
        .add_anthropic_message(
            "Retry",
            reply="upstream overloaded",
            model="claude-3-5-sonnet-20241022",
            status_code=503,
        )
        .build()
    )

    with SQLiteCassetteStore(db_path) as store:
        assert isinstance(store, CassetteStore)
        store.save("team/alpha.tape.json", c1)
        store.save("beta.tape.json", c2)

        assert store.exists("team/alpha.tape.json")
        assert not store.exists("missing.tape.json")
        assert store.list_keys() == ["beta.tape.json", "team/alpha.tape.json"]

        loaded = store.load("team/alpha.tape.json")
        assert loaded.interactions[0].llm.text == "Sunny in Tokyo"

        # Query filters
        weather_hits = store.query(text="tokyo", tool="get_weather", model="gpt-4*")
        assert len(weather_hits) == 1
        assert isinstance(weather_hits[0], CassetteSearchHit)
        assert weather_hits[0].key == "team/alpha.tape.json"
        assert "Tokyo" in weather_hits[0].snippet

        err_hits = store.query(only_errors=True)
        assert [h.key for h in err_hits] == ["beta.tape.json"]
        assert err_hits[0].has_errors is True

        # Export back to directory preserving relative structure
        exported_dir = tmp_path / "exported"
        exported_count = store.export_directory(exported_dir)
        assert exported_count == 2
        assert (exported_dir / "team" / "alpha.tape.json").is_file()
        assert (exported_dir / "beta.tape.json").is_file()

        assert store.delete("beta.tape.json") is True
        assert store.delete("beta.tape.json") is False
        store.clear()
        assert store.list_keys() == []

    # Path traversal guards
    with SQLiteCassetteStore(":memory:") as mem:
        with pytest.raises(ValueError):
            mem.save("../escape.tape.json", c1)
        with pytest.raises(TapeNotFoundError):
            mem.load("missing.tape.json")


def test_sqlite_store_encrypted_never_leaks_plaintext_into_index(tmp_path: Path) -> None:
    db_path = tmp_path / "encrypted.db"
    secret_prompt = "CONFIDENTIAL_PROJECT_ORION_SECRET_PROMPT"
    secret_reply = "CONFIDENTIAL_REPLY_88421"
    cas = (
        CassetteBuilder(tmp_path / "secret.tape.json.enc")
        .add_openai_chat(secret_prompt, reply=secret_reply, model="gpt-4o")
        .build()
    )

    with SQLiteCassetteStore(db_path, encryption_key="correct-horse-battery-staple") as store:
        store.save("secret.tape.json.enc", cas)
        loaded = store.load("secret.tape.json.enc")
        assert loaded.interactions[0].llm.text == secret_reply

    # Raw SQLite file and search_text column must NOT contain plaintext prompt/reply
    raw_bytes = db_path.read_bytes()
    assert secret_prompt.encode("utf-8") not in raw_bytes
    assert secret_reply.encode("utf-8") not in raw_bytes

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT search_text FROM cassettes").fetchall()
        assert rows == [("",)]
    finally:
        conn.close()

    # In-memory decryption allows querying encrypted cassettes when key is supplied,
    # while returning 0 text matches when no key is available.
    hits_with_key = search_cassettes(
        db_path, text="PROJECT_ORION", encryption_key="correct-horse-battery-staple"
    )
    assert len(hits_with_key) == 1
    assert hits_with_key[0].key == "secret.tape.json.enc"
    assert "PROJECT_ORION" in hits_with_key[0].snippet

    hits_without_key = search_cassettes(db_path, text="PROJECT_ORION")
    assert hits_without_key == []


def test_sqlite_store_concurrent_writes_and_search_directory_or_db(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tape_dir = tmp_path / "corpus"
    CassetteBuilder(tape_dir / "a.tape.json").add_openai_chat(
        "SQL migration plan", reply="Use alembic upgrade", model="gpt-4o"
    ).save()
    CassetteBuilder(tape_dir / "sub" / "b.tape.json.gz").add_openai_chat(
        "Refactor router", reply="Use APIRouter", model="gpt-4o-mini"
    ).save()

    # Thread-safe concurrent saves
    db_mem = SQLiteCassetteStore(tmp_path / "concurrent.db")
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            cas = (
                CassetteBuilder(tmp_path / f"w{idx}.tape.json")
                .add_openai_chat(f"worker {idx}", reply=f"done {idx}", model="gpt-4o")
                .build()
            )
            db_mem.save(f"worker_{idx}.tape.json", cas)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    db_mem.close()
    assert errors == []

    # search_cassettes directly on directory
    dir_hits = search_cassettes(tape_dir, text="alembic")
    assert len(dir_hits) == 1
    assert dir_hits[0].key == "a.tape.json"

    # CLI search with --import-dir into SQLite DB and --json
    index_db = tmp_path / "index.db"
    rc = cli_main(
        [
            "search",
            str(index_db),
            "--import-dir",
            str(tape_dir),
            "--text",
            "APIRouter",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["imported"] == 2
    assert out["count"] == 1
    assert out["hits"][0]["key"] == "sub/b.tape.json.gz"


def test_sqlite_store_batch_import_limit_pushdown_and_symlink_escape(tmp_path: Path) -> None:
    corpus = tmp_path / "batch_corpus"
    corpus.mkdir()
    outside = tmp_path / "outside.tape.json"
    CassetteBuilder(outside).add_openai_chat("outside secret", reply="nope").save()

    for i in range(15):
        CassetteBuilder(corpus / f"item_{i:02d}.tape.json").add_openai_chat(
            f"Query number {i} with Strasse ß", reply=f"Reply {i}", model="gpt-4o-mini"
        ).save()

    link_path = corpus / "escaped_link.tape.json"
    try:
        link_path.symlink_to(outside)
    except OSError:
        pass

    # Directory search must ignore symlinks resolving outside base_dir instead of raising ValueError
    assert search_cassettes(corpus, text="outside secret") == []
    unicode_hits = search_cassettes(corpus, text="STRASSE SS", limit=5)
    assert len(unicode_hits) == 5

    db_path = tmp_path / "batch.db"
    with SQLiteCassetteStore(db_path) as store:
        imported = store.import_directory(corpus)
        assert imported == 15
        assert len(store.query(limit=4)) == 4
        assert len(store.query(text="query number 12")) == 1
        assert len(store.query(text="STRASSE SS", limit=3)) == 3

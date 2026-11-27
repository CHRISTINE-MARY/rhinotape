"""Tests for HTTPCassetteStore, S3CassetteStore, SigV4 signing, TieredCassetteStore & CAS sync."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from rhinotape import (
    LOCKFILE_NAME,
    CassetteBuilder,
    CorruptCassetteError,
    HTTPCassetteStore,
    MemoryCassetteStore,
    S3CassetteStore,
    TapeNotFoundError,
    TieredCassetteStore,
    build_lockfile,
    load_lockfile,
    make_remote_blob_callbacks,
    pull_cassettes,
    push_cassettes,
    sign_s3_request,
    tape,
    write_lockfile,
)
from rhinotape.cli import main as cli_main


def _make_memory_http_transport(
    objects: dict[str, bytes],
    *,
    base_path: str = "",
    fail_put_once: int = 0,
    calls_log: list[tuple[str, str]] | None = None,
    require_bearer: str | None = None,
) -> httpx.MockTransport:
    state = {"fails_left": fail_put_once}
    clean_base = "/" + base_path.strip("/") if base_path.strip("/") else ""

    def handler(request: httpx.Request) -> httpx.Response:
        if calls_log is not None:
            calls_log.append((request.method, str(request.url)))
        if require_bearer is not None:
            if request.headers.get("authorization") != f"Bearer {require_bearer}":
                return httpx.Response(401, text="unauthorized")

        raw_path = request.url.path
        if clean_base and raw_path.startswith(clean_base):
            raw_path = raw_path[len(clean_base) :]
        path = raw_path.lstrip("/")
        if request.method == "GET" and not path:
            return httpx.Response(200, json=sorted(objects.keys()))
        if request.method == "PUT":
            if state["fails_left"] > 0:
                state["fails_left"] -= 1
                return httpx.Response(503, text="service unavailable")
            objects[path] = request.content
            return httpx.Response(200, text="ok")
        if request.method == "GET":
            if path not in objects:
                return httpx.Response(404, text="not found")
            return httpx.Response(200, content=objects[path])
        if request.method == "HEAD":
            if path not in objects:
                return httpx.Response(404)
            return httpx.Response(200, headers={"Content-Length": str(len(objects[path]))})
        if request.method == "DELETE":
            if path not in objects:
                return httpx.Response(404)
            del objects[path]
            return httpx.Response(204)
        return httpx.Response(405)

    return httpx.MockTransport(handler)


def test_http_cassette_store_crud_retries_cap_and_session(tmp_path: Path) -> None:
    backing: dict[str, bytes] = {}
    calls: list[tuple[str, str]] = []
    transport = _make_memory_http_transport(
        backing,
        base_path="/api",
        fail_put_once=1,
        calls_log=calls,
        require_bearer="store-token-123",
    )
    store = HTTPCassetteStore(
        "https://cassettes.internal/api",
        bearer_token="store-token-123",
        backoff_base_s=0.0,
        max_bytes=4096,
        encryption_key="http-store-key",
        transport=transport,
    )

    try:
        cass = (
            CassetteBuilder("chat.tape.json.enc")
            .add_openai_chat("hi", reply="hello from http store")
            .build()
        )
        assert not store.exists("team/chat.tape.json.enc")
        with pytest.raises(TapeNotFoundError):
            store.load("team/chat.tape.json.enc")

        store.save("team/chat.tape.json.enc", cass)
        assert store.exists("team/chat.tape.json.enc")
        assert store.list_keys() == ["team/chat.tape.json.enc"]
        loaded = store.load("team/chat.tape.json.enc")
        assert loaded.interactions[0].llm.text == "hello from http store"

        # Active TapeSession + HTTPCassetteStore does NOT double-intercept store traffic.
        live_mock = httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "model": "gpt-4o",
                    "choices": [{"message": {"role": "assistant", "content": "recorded live"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                },
            )
        )
        with tape("session_remote.tape.json.enc", mode="record", store=store):
            with httpx.Client(transport=live_mock) as client:
                r = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 200

        with tape("session_remote.tape.json.enc", mode="replay", store=store) as rep:
            with httpx.Client() as client:
                r2 = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r2.json()["choices"][0]["message"]["content"] == "recorded live"
            rep.assert_text_contains("recorded live")

        # Traversal keys rejected; oversized payload rejected cleanly.
        with pytest.raises(ValueError, match="Unsafe|relative"):
            store.exists("../etc/passwd")
        with pytest.raises(CorruptCassetteError, match="exceeds max_bytes"):
            store.put_bytes("big.tape.json", b"x" * 5000)

        assert store.delete("team/chat.tape.json.enc") is True
        assert store.delete("team/chat.tape.json.enc") is False
    finally:
        store.close()


def test_sigv4_and_s3_store_pagination_and_xxe_guard() -> None:
    fixed_dt = datetime(2026, 11, 27, 12, 0, 0, tzinfo=timezone.utc)
    hdrs = sign_s3_request(
        "PUT",
        "https://tapes.s3.us-east-1.amazonaws.com/ci/test.tape.json?upload=1",
        headers={"Content-Type": "application/octet-stream"},
        content=b"{}",
        access_key="TESTKEYID123",
        secret_key="testsecretkeyvalue",
        region="us-east-1",
        session_token="sess-tok",
        now=fixed_dt,
    )
    assert hdrs["x-amz-date"] == "20261127T120000Z"
    assert hdrs["x-amz-content-sha256"] == hashlib.sha256(b"{}").hexdigest()
    assert hdrs["x-amz-security-token"] == "sess-tok"
    assert "Credential=TESTKEYID123/20261127/us-east-1/s3/aws4_request" in hdrs["Authorization"]
    assert (
        "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token"
        in (hdrs["Authorization"])
    )

    s3_objects: dict[str, bytes] = {}
    xxe_mode = {"enabled": False}

    def s3_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("AWS4-HMAC-SHA256 ")
        assert "x-amz-content-sha256" in request.headers
        parts = urlsplit(str(request.url))
        qs = parse_qs(parts.query)
        path = parts.path.lstrip("/")

        if request.method == "GET" and qs.get("list-type") == ["2"]:
            if xxe_mode["enabled"]:
                evil_xml = (
                    '<?xml version="1.0"?>'
                    '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                    "<ListBucketResult></ListBucketResult>"
                )
                return httpx.Response(200, text=evil_xml)
            token = qs.get("continuation-token", [None])[0]
            prefix = qs.get("prefix", [""])[0]
            matched = sorted(k for k in s3_objects if k.startswith(prefix))
            if token is None:
                page = matched[:1]
                truncated = len(matched) > 1
                next_tok = "page-2"
            else:
                page = matched[1:]
                truncated = False
                next_tok = ""
            contents_xml = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in page)
            xml_body = (
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>"
                + (
                    f"<NextContinuationToken>{next_tok}</NextContinuationToken>"
                    if truncated
                    else ""
                )
                + contents_xml
                + "</ListBucketResult>"
            )
            return httpx.Response(200, text=xml_body)

        key = path.split("/", 1)[1] if path.startswith("my-bucket/") else path
        if request.method == "PUT":
            s3_objects[key] = request.content
            return httpx.Response(200)
        if request.method == "HEAD":
            return httpx.Response(200 if key in s3_objects else 404)
        if request.method == "GET":
            if key not in s3_objects:
                return httpx.Response(404)
            return httpx.Response(200, content=s3_objects[key])
        if request.method == "DELETE":
            if key not in s3_objects:
                return httpx.Response(404)
            del s3_objects[key]
            return httpx.Response(204)
        return httpx.Response(400)

    s3 = S3CassetteStore(
        "my-bucket",
        prefix="ci-tapes",
        endpoint_url="https://minio.local:9000",
        access_key="TESTKEYID123",
        secret_key="testsecretkeyvalue",
        backoff_base_s=0.0,
        transport=httpx.MockTransport(s3_handler),
    )
    try:
        s3.save(
            "a.tape.json",
            CassetteBuilder("a.tape.json").add_openai_chat("p1", reply="alpha").build(),
        )
        s3.save(
            "sub/b.tape.json",
            CassetteBuilder("b.tape.json").add_openai_chat("p2", reply="beta").build(),
        )
        assert s3.list_keys() == ["a.tape.json", "sub/b.tape.json"]
        assert s3.load("sub/b.tape.json").interactions[0].llm.text == "beta"
        assert s3.delete("a.tape.json") is True
        assert s3.delete("missing.tape.json") is False

        xxe_mode["enabled"] = True
        with pytest.raises(CorruptCassetteError, match="DOCTYPE|ENTITY"):
            s3.list_keys()
    finally:
        s3.close()


def test_tiered_store_and_cas_lock_push_pull_tamper_protection(tmp_path: Path) -> None:
    local = MemoryCassetteStore()
    remote = MemoryCassetteStore()
    c1 = CassetteBuilder("tiered.tape.json").add_openai_chat("q", reply="from remote").build()
    remote.save("tiered.tape.json", c1)

    tiered = TieredCassetteStore(local, remote, write_through=False)
    assert tiered.exists("tiered.tape.json")
    assert not local.exists("tiered.tape.json")
    loaded = tiered.load("tiered.tape.json")
    assert loaded.interactions[0].llm.text == "from remote"
    assert local.exists("tiered.tape.json")

    c2 = CassetteBuilder("local_only.tape.json").add_openai_chat("q2", reply="local write").build()
    tiered.save("local_only.tape.json", c2)
    assert local.exists("local_only.tape.json")
    assert not remote.exists("local_only.tape.json")

    tiered_wt = TieredCassetteStore(local, remote, write_through=True)
    tiered_wt.save("wt.tape.json", c2)
    assert remote.exists("wt.tape.json")
    assert tiered_wt.list_keys() == ["local_only.tape.json", "tiered.tape.json", "wt.tape.json"]
    assert tiered_wt.delete("wt.tape.json") is True
    assert not remote.exists("wt.tape.json")

    # CAS lockfile + deduplicated push + SHA-256 verified pull
    src_dir = tmp_path / "src_tapes"
    src_dir.mkdir()
    shared = CassetteBuilder(src_dir / "one.tape.json").add_openai_chat("q", reply="identical")
    c_one = shared.build()
    c_two = shared.build().clone(src_dir / "nested" / "two.tape.json")
    c_one.save()
    c_two.save()
    enc_cass = (
        CassetteBuilder(src_dir / "secret.tape.json.enc")
        .add_openai_chat("q", reply="encrypted")
        .build()
    )
    enc_cass.save(encryption_key="cas-key")

    cas_root = tmp_path / "cas_remote"
    remote_uri = cas_root.as_uri()
    lock_file = write_lockfile(src_dir)
    assert lock_file.name == LOCKFILE_NAME
    manifest = load_lockfile(lock_file)
    assert set(manifest["entries"]) == {
        "nested/two.tape.json",
        "one.tape.json",
        "secret.tape.json.enc",
    }

    push_stats = push_cassettes(src_dir, remote_uri)
    assert push_stats["files"] == 3
    assert push_stats["uploaded"] == 2  # one.tape.json and nested/two.tape.json share SHA-256!
    assert push_stats["skipped"] == 1

    # Pull into clean destination directory
    dst_dir = tmp_path / "dst_tapes"
    pull_stats = pull_cassettes(dst_dir, remote_uri, lock_path=lock_file)
    assert pull_stats["downloaded"] == 3
    assert pull_stats["up_to_date"] == 0
    assert (dst_dir / "nested" / "two.tape.json").read_bytes() == (
        src_dir / "nested" / "two.tape.json"
    ).read_bytes()

    # Second pull skips already verified local files
    pull_again = pull_cassettes(dst_dir, remote_uri, lock_path=lock_file)
    assert pull_again["downloaded"] == 0
    assert pull_again["up_to_date"] == 3

    # Corrupt a remote blob: pull MUST fail with CorruptCassetteError before writing target file!
    target_digest = manifest["entries"]["one.tape.json"]["sha256"]
    blob_file = cas_root / "blobs" / "sha256" / target_digest[:2] / target_digest
    blob_file.write_bytes(b"tampered payload!")
    corrupt_dst = tmp_path / "corrupt_dst"
    corrupt_dst.mkdir()
    with pytest.raises(CorruptCassetteError, match="checksum mismatch|Checksum"):
        pull_cassettes(corrupt_dst, remote_uri, lock_path=lock_file)
    assert not (corrupt_dst / "one.tape.json").exists()

    # HTTP remote callback via MockTransport + CLI lock/push/pull
    http_blobs: dict[str, bytes] = {}
    http_transport = _make_memory_http_transport(http_blobs)
    callbacks = make_remote_blob_callbacks("https://cas.example.com", transport=http_transport)
    cli_push_res = push_cassettes(src_dir, callbacks)
    assert cli_push_res["uploaded"] == 2
    get_cb, _ = callbacks
    assert get_cb(target_digest) == (src_dir / "one.tape.json").read_bytes()

    assert cli_main(["lock", str(src_dir), "--check"]) == 0
    # Drift detection
    CassetteBuilder(src_dir / "extra.tape.json").add_openai_chat("drift").build().save()
    assert cli_main(["lock", str(src_dir), "--check"]) == 1

    # CLI push/pull with file:// remote
    cli_cas = (tmp_path / "cli_cas").as_uri()
    assert cli_main(["push", str(src_dir), "--remote", cli_cas]) == 0
    cli_dst = tmp_path / "cli_dst"
    assert (
        cli_main(
            ["pull", str(cli_dst), "--remote", cli_cas, "--lock", str(src_dir / LOCKFILE_NAME)]
        )
        == 0
    )
    assert (cli_dst / "extra.tape.json").is_file()
    assert json.loads((src_dir / LOCKFILE_NAME).read_text())["version"] == 1
    assert build_lockfile(tmp_path / "missing_dir")["entries"] == {}

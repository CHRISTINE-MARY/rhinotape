"""Tests for vector database upsert, dimension integrity, delete guard, and tenant auditor."""

from __future__ import annotations

import json
import math
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_vector_store,
    render_vector_markdown,
    render_vector_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def _make_vec_http(url: str, body: dict[str, object], *, method: str = "POST") -> Interaction:
    req = RecordedRequest(
        method=method,
        url=url,
        headers={"content-type": "application/json"},
        body=body,
        fingerprint=fingerprint_request(method, url, body),
    )
    resp = RecordedResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body={"matches": []},
    )
    return Interaction(request=req, response=resp, latency_ms=10.0)


def test_scoped_pinecone_upsert_and_query_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "vec_ok.tape.json",
        interactions=[
            _make_vec_http(
                "https://idx-1.svc.pinecone.io/vectors/upsert",
                {
                    "namespace": "tenant-acme",
                    "vectors": [{"id": "doc-1", "values": [0.1, 0.2, 0.3]}],
                },
            ),
            _make_vec_http(
                "https://idx-1.svc.pinecone.io/query",
                {
                    "namespace": "tenant-acme",
                    "vector": [0.1, 0.2, 0.3],
                    "topK": 10,
                    "includeValues": False,
                },
            ),
        ],
    )
    rep = audit_vector_store(cas, strict_topk=True)
    assert rep.passed is True
    assert rep.operations_checked == 2
    assert rep.issues == []


def test_vec001_unscoped_multi_tenant_vector_search(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "vec001.tape.json",
        interactions=[
            _make_vec_http(
                "https://qdrant.acme.com/collections/kb/points/search",
                {"vector": [0.5, 0.5], "limit": 5},
            )
        ],
    )
    rep = audit_vector_store(cas, require_tenant_scope=True)
    assert rep.passed is False
    assert rep.unscoped_queries == 1
    assert rep.issues[0].rule_id == "VEC001"

    assert audit_vector_store(cas, require_tenant_scope=False).passed is True


def test_vec002_unfiltered_collection_wipe_and_delete_all(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "vec002.tape.json",
        interactions=[
            _make_vec_http(
                "https://idx.pinecone.io/vectors/delete",
                {"deleteAll": True, "namespace": "prod"},
            ),
            _make_vec_http(
                "https://qdrant.acme.com/collections/kb/points/delete",
                {"namespace": "prod"},
            ),
        ],
    )
    rep = audit_vector_store(cas)
    assert rep.passed is False
    assert rep.unsafe_deletes == 2
    assert all(i.rule_id == "VEC002" for i in rep.issues)


def test_vec003_dimension_mismatch_empty_nan_and_missing_id(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "vec003.tape.json",
        interactions=[
            _make_vec_http(
                "https://idx.pinecone.io/vectors/upsert",
                {
                    "namespace": "t1",
                    "vectors": [
                        {"id": "v1", "values": [0.1, 0.2, 0.3]},
                        {"values": [0.1, 0.2]},  # missing id + mismatched dim
                    ],
                },
            ),
            _make_vec_http(
                "https://idx.pinecone.io/query",
                {"namespace": "t2", "vector": [0.1, math.nan, 0.3], "topK": 5},
            ),
            _make_vec_http(
                "https://idx.pinecone.io/query",
                {"namespace": "t2", "vector": [], "topK": 5},
            ),
        ],
    )
    rep = audit_vector_store(cas)
    assert rep.passed is False
    assert rep.dimension_errors == 4
    assert all(i.rule_id == "VEC003" for i in rep.issues)


def test_vec004_excessive_topk_and_include_values_warning_vs_strict(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "vec004.tape.json",
        interactions=[
            _make_vec_http(
                "https://idx.pinecone.io/query",
                {
                    "namespace": "acme",
                    "vector": [0.1, 0.2],
                    "topK": 200,
                    "includeValues": True,
                },
            )
        ],
    )
    rep_warn = audit_vector_store(cas, max_top_k=50, strict_topk=False)
    assert rep_warn.passed is True
    assert rep_warn.topk_warnings == 2
    assert all(i.rule_id == "VEC004" and i.severity == "warning" for i in rep_warn.issues)

    rep_strict = audit_vector_store(cas, max_top_k=50, strict_topk=True)
    assert rep_strict.passed is False
    assert all(i.severity == "error" for i in rep_strict.issues)


def test_vector_tool_calls_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "vec_tool.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Search docs",
            reply="Found.",
            tool_calls=[
                {
                    "name": "query_pinecone_index",
                    "arguments": {"index": "docs", "vector": [0.1, 0.2], "top_k": 5},
                }
            ],
        )
        .save(cas_path)
    )
    rep = audit_vector_store(tmp_path)
    assert rep.passed is False
    assert "VEC001" in render_vector_text(rep)
    assert "| `VEC001`" in render_vector_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_vector_store(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_top_k"):
        audit_vector_store(cas_path, max_top_k=0)

    capsys.readouterr()
    assert cli_main(["vector-audit", str(cas_path), "--max-top-k", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_vector_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_vec.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_vec_http(
                "https://idx.pinecone.io/vectors/delete",
                {"deleteAll": True},
            )
        ],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["vector-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["unsafe_deletes"] == 1

    out_md = tmp_path / "vector.md"
    assert (
        cli_main(["vector-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "| `VEC002`" in out_md.read_text(encoding="utf-8")


def test_qdrant_filter_satisfies_tenant_scope(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "vec_qdrant.tape.json",
        interactions=[
            _make_vec_http(
                "https://qdrant.acme.com/collections/docs/points/search",
                {
                    "vector": [0.1, 0.2, 0.3],
                    "filter": {"must": [{"key": "org_id", "match": {"value": "acme"}}]},
                    "limit": 10,
                },
            )
        ],
    )
    rep = audit_vector_store(cas)
    assert rep.passed is True
    assert rep.unscoped_queries == 0


def test_tape_session_assert_safe_vector_ops(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_vec.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_vec_http(
                "https://idx.pinecone.io/query",
                {"vector": [0.1, 0.2], "topK": 5},
            )
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://idx.pinecone.io/query",
            json={"vector": [0.1, 0.2], "topK": 5},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="VEC001"):
            session.assert_safe_vector_ops()

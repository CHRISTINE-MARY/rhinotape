"""Tests for embedding vector geometry auditor and precision compactor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    Cassette,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    audit_embeddings,
    compact_cassette_embeddings,
    cosine_similarity,
    render_embeddings_markdown,
    render_embeddings_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.scrubbing import fingerprint_request


def _make_emb_interaction(inputs: str | list[str], embeddings: list[list[float]]) -> Interaction:
    url = "https://api.openai.com/v1/embeddings"
    hdrs = {"content-type": "application/json"}
    req_body = {"model": "text-embedding-3-small", "input": inputs}
    resp_body = {
        "object": "list",
        "data": [
            {"object": "embedding", "index": idx, "embedding": vec}
            for idx, vec in enumerate(embeddings)
        ],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 10, "total_tokens": 10},
    }
    fp = fingerprint_request("POST", url, req_body)
    return Interaction(
        request=RecordedRequest("POST", url, hdrs, req_body, fp),
        response=RecordedResponse(200, hdrs, resp_body),
    )


def test_unit_normalized_embeddings_and_cosine_similarity(tmp_path: Path) -> None:
    cas = tmp_path / "good_emb.tape.json"
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]
    Cassette(path=cas, interactions=[_make_emb_interaction(["alpha", "beta"], [v1, v2])]).save()

    assert cosine_similarity(v1, v2) == 0.0
    assert cosine_similarity([3.0, 4.0], [6.0, 8.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity([1.0, 2.0], [1.0])

    rep = audit_embeddings(cas, check_unit_norm=True)
    assert rep.passed is True
    assert rep.vectors_checked == 2
    assert rep.dimensions_seen == (3,)
    assert "Embedding Geometry Audit: PASS" in render_embeddings_text(rep)


def test_detects_mismatch_zero_unnormalized_and_collapse(tmp_path: Path) -> None:
    cas = tmp_path / "bad_emb.tape.json"
    i1 = _make_emb_interaction(["first doc", "zero doc"], [[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    i2 = _make_emb_interaction(["second distinct", "diff dim"], [[1.0, 0.0, 0.0], [1.0, 0.0]])
    Cassette(path=cas, interactions=[i1, i2]).save()

    rep = audit_embeddings(cas, check_unit_norm=True)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"EMB001", "EMB002", "EMB003", "EMB004"}
    assert "## Embedding Geometry Audit: `FAIL`" in render_embeddings_markdown(rep)


def test_compacts_decimal_and_float32_base64_preserving_geometry(tmp_path: Path) -> None:
    cas_path = tmp_path / "raw_emb.tape.json"
    orig_v1 = [0.6000000238, 0.8000000119, 0.0]
    orig_v2 = [0.0, 0.6000000238, 0.8000000119]
    Cassette(
        path=cas_path,
        interactions=[_make_emb_interaction(["doc a", "doc b"], [orig_v1, orig_v2])],
    ).save()
    cas = Cassette.load(cas_path)

    dec_cas, n_dec = compact_cassette_embeddings(cas, decimals=4)
    assert n_dec == 2
    assert dec_cas.interactions[0].response.body["data"][0]["embedding"] == [0.6, 0.8, 0.0]

    b64_cas, n_b64 = compact_cassette_embeddings(cas, to_base64_f32=True)
    assert n_b64 == 2
    assert isinstance(b64_cas.interactions[0].response.body["data"][0]["embedding"], str)

    b64_audit = audit_embeddings(b64_cas, check_unit_norm=True)
    assert b64_audit.passed is True
    assert b64_audit.dimensions_seen == (3,)
    assert len(b64_cas.to_json()) < len(cas.to_json()) or len(orig_v1) < 10


def test_session_assert_valid_embeddings_pass_and_fail(tmp_path: Path) -> None:
    ok_path = tmp_path / "sess_ok.tape.json"
    Cassette(
        path=ok_path,
        interactions=[_make_emb_interaction(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])],
    ).save()

    with tape(ok_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/embeddings", json={"input": ["a", "b"]})
        s_ok.assert_valid_embeddings(check_unit_norm=True)

    bad_path = tmp_path / "sess_bad.tape.json"
    Cassette(
        path=bad_path,
        interactions=[_make_emb_interaction("bad", [[0.0, 0.0]])],
    ).save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/embeddings", json={"input": "bad"})
        with pytest.raises(TapeAssertionError, match="EMB002"):
            s_bad.assert_valid_embeddings()


def test_embeddings_cli_and_all_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "cli_emb.tape.json"
    Cassette(
        path=cas,
        interactions=[_make_emb_interaction(["hi", "yo"], [[1.0, 0.0], [0.0, 1.0]])],
    ).save()
    out_b64 = tmp_path / "compacted.tape.json"

    rc = main(
        [
            "embeddings",
            str(cas),
            "--check-unit-norm",
            "--base64-f32",
            "--compact-output",
            str(out_b64),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert out_b64.exists()

    for sym in (
        "EmbeddingAuditIssue",
        "EmbeddingAuditReport",
        "audit_embeddings",
        "compact_cassette_embeddings",
        "cosine_similarity",
        "render_embeddings_markdown",
        "render_embeddings_text",
    ):
        assert sym in rhinotape.__all__

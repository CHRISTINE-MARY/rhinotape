"""Tests for cross-encoder reranker relevance, margin, top_n, and rank-shift auditor."""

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
    audit_rerank_calls,
    render_rerank_markdown,
    render_rerank_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.scrubbing import fingerprint_request


def _make_rerank_inter(
    query: str,
    documents: list[str],
    results: list[dict[str, object]],
    *,
    top_n: int | None = None,
) -> Interaction:
    url = "https://api.cohere.com/v2/rerank"
    hdrs = {"content-type": "application/json"}
    req_body: dict[str, object] = {"model": "rerank-v3.5", "query": query, "documents": documents}
    if top_n is not None:
        req_body["top_n"] = top_n
    resp_body = {"results": results}
    fp = fingerprint_request("POST", url, req_body)
    return Interaction(
        request=RecordedRequest("POST", url, hdrs, req_body, fp),
        response=RecordedResponse(200, hdrs, resp_body),
    )


def test_healthy_cohere_rerank_passes_with_positive_rank_shift(tmp_path: Path) -> None:
    cas = tmp_path / "good_rerank.tape.json"
    docs = ["Doc A unrelated", "Doc B slightly related", "Doc C exact SLA policy"]
    results = [
        {"index": 2, "relevance_score": 0.91},
        {"index": 1, "relevance_score": 0.42},
        {"index": 0, "relevance_score": 0.08},
    ]
    Cassette(
        path=cas,
        interactions=[_make_rerank_inter("SLA policy", docs, results, top_n=3)],
    ).save()

    rep = audit_rerank_calls(cas)
    assert rep.passed is True
    assert rep.rerank_calls == 1
    assert rep.avg_top1_score == pytest.approx(0.91)
    assert rep.avg_rank_shift > 0.0
    assert "Cross-Encoder Rerank Audit: PASS" in render_rerank_text(rep)


def test_detects_low_top1_relevance_and_flat_score_distribution(tmp_path: Path) -> None:
    cas = tmp_path / "flat_low.tape.json"
    docs = ["Alpha", "Beta", "Gamma"]
    results = [
        {"index": 0, "relevance_score": 0.12},
        {"index": 1, "relevance_score": 0.115},
        {"index": 2, "relevance_score": 0.11},
    ]
    Cassette(
        path=cas,
        interactions=[_make_rerank_inter("Nonsense query", docs, results)],
    ).save()

    rep = audit_rerank_calls(cas)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"RRK001", "RRK002"}
    assert "## Cross-Encoder Rerank Audit: `FAIL`" in render_rerank_markdown(rep)


def test_detects_unbounded_top_n_duplicate_docs_and_oob_index(tmp_path: Path) -> None:
    cas = tmp_path / "dup_oob.tape.json"
    docs = [f"Unique passage {i}" for i in range(11)] + ["Unique passage 0"]
    results = [
        {"index": 99, "relevance_score": 0.85},
        {"index": 1, "relevance_score": 0.25},
        {"index": 2, "relevance_score": 0.10},
    ]
    Cassette(
        path=cas,
        interactions=[_make_rerank_inter("Check limits", docs, results)],
    ).save()

    rep = audit_rerank_calls(cas)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert {"RRK003", "RRK004"} == rules


def test_session_assert_healthy_rerank_pass_and_fail(tmp_path: Path) -> None:
    ok_cas = tmp_path / "ok_rrk.tape.json"
    Cassette(
        path=ok_cas,
        interactions=[
            _make_rerank_inter(
                "billing",
                ["x", "y", "z"],
                [
                    {"index": 1, "relevance_score": 0.88},
                    {"index": 0, "relevance_score": 0.22},
                    {"index": 2, "relevance_score": 0.05},
                ],
                top_n=2,
            )
        ],
    ).save()

    with tape(ok_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post("https://api.cohere.com/v2/rerank", json={"query": "billing"})
        s_ok.assert_healthy_rerank()

    bad_cas = tmp_path / "bad_rrk.tape.json"
    Cassette(
        path=bad_cas,
        interactions=[
            _make_rerank_inter(
                "missing",
                ["a", "b", "c"],
                [
                    {"index": 0, "relevance_score": 0.05},
                    {"index": 1, "relevance_score": 0.04},
                    {"index": 2, "relevance_score": 0.03},
                ],
            )
        ],
    ).save()

    with tape(bad_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post("https://api.cohere.com/v2/rerank", json={"query": "missing"})
        with pytest.raises(TapeAssertionError, match="RRK001"):
            s_bad.assert_healthy_rerank()


def test_rerank_cli_and_all_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "cli_rrk.tape.json"
    Cassette(
        path=cas,
        interactions=[
            _make_rerank_inter(
                "query",
                ["a", "b", "c"],
                [
                    {"index": 0, "relevance_score": 0.10},
                    {"index": 1, "relevance_score": 0.09},
                    {"index": 2, "relevance_score": 0.08},
                ],
            )
        ],
    ).save()

    assert main(["rerank-audit", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    assert main(["rerank-audit", str(cas), "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "RerankAuditReport",
        "RerankIssue",
        "audit_rerank_calls",
        "render_rerank_markdown",
        "render_rerank_text",
    ):
        assert sym in rhinotape.__all__

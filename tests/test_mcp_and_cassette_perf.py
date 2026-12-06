from __future__ import annotations

from pathlib import Path

from rhinotape.mcp import match_mcp_jsonrpc, rewrite_mcp_interaction_id
from rhinotape.mock import CassetteBuilder
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse


def test_mcp_matcher_and_id_rewrite_avoid_nested_deepcopy() -> None:
    big_params = {"name": "query_db", "arguments": {"rows": list(range(100))}}
    rec = RecordedRequest(
        method="POST",
        url="https://mcp.example.com/rpc",
        headers={"content-type": "application/json"},
        body={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": big_params},
        fingerprint="fp1",
    )
    inc = RecordedRequest(
        method="POST",
        url="https://mcp.example.com/rpc",
        headers={"content-type": "application/json"},
        body={"jsonrpc": "2.0", "id": 999, "method": "tools/call", "params": dict(big_params)},
        fingerprint="fp2",
    )
    matcher = match_mcp_jsonrpc(ignore_rpc_id=True)
    assert matcher(rec, inc) is True

    inter = Interaction(
        request=rec,
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={
                "jsonrpc": "2.0",
                "id": 1,
                "result": {"content": [{"type": "text", "text": "ok"}]},
            },
        ),
    )
    rewritten = rewrite_mcp_interaction_id(inter, 999)
    assert rewritten.request.body["id"] == 999
    assert rewritten.response.body["id"] == 999
    assert inter.request.body["id"] == 1
    assert inter.response.body["id"] == 1
    assert rewritten.request.body["params"] is big_params


def test_cassette_single_pass_stats_matches_exact_totals(tmp_path: Path) -> None:
    builder = CassetteBuilder(tmp_path / "stats.tape.json")
    for idx in range(10):
        builder.add_openai_chat(
            f"Prompt {idx}",
            reply=f"Reply {idx}",
            input_tokens=100 + idx,
            output_tokens=20 + idx,
            tool_calls=[{"name": f"tool_{idx % 2}", "arguments": {"i": idx}}],
        )
    cas = builder.build()
    s = cas.stats()
    assert s["calls"] == 10
    assert s["input_tokens"] == sum(100 + i for i in range(10))
    assert s["output_tokens"] == sum(20 + i for i in range(10))
    assert s["total_tokens"] == s["input_tokens"] + s["output_tokens"]
    assert len(s["tools"]) == 10

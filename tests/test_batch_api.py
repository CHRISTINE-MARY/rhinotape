"""Tests for Wave 34 OpenAI / Anthropic Batch API JSONL exporter & importer."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    BatchExportSummary,
    CassetteBuilder,
    TapeMode,
    export_batch_requests,
    import_openai_batch_jsonl,
    tape,
)
from rhinotape.cli import main as cli_main


def test_export_openai_and_anthropic_batch_jsonl_and_roundtrip_import(tmp_path: Path) -> None:
    src_cas = (
        CassetteBuilder(tmp_path / "sync_traffic.tape.json")
        .add_openai_chat(
            "Classify ticket #1",
            reply="billing",
            model="gpt-4o",
            input_tokens=1000,
            output_tokens=200,
            stream=True,
        )
        .add_anthropic_message(
            "Summarize SLA",
            reply="All green",
            model="claude-sonnet-4",
            input_tokens=500,
            output_tokens=100,
        )
        .build()
    )

    oai_jsonl = tmp_path / "oai_batch.jsonl"
    summary = export_batch_requests(src_cas, oai_jsonl, fmt="openai", custom_id_prefix="job")
    assert isinstance(summary, BatchExportSummary)
    assert summary.format == "openai"
    assert summary.request_count == 2
    assert summary.estimated_batch_cost_usd == pytest.approx(summary.sync_cost_usd * 0.5, abs=1e-7)
    lines = [json.loads(ln) for ln in oai_jsonl.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["custom_id"] == "job-00000"
    assert "stream" not in lines[0]["body"]

    # Anthropic format includes max_tokens & params
    anth_jsonl = tmp_path / "anth_batch.jsonl"
    export_batch_requests(src_cas, anth_jsonl, fmt="anthropic")
    a_lines = [json.loads(ln) for ln in anth_jsonl.read_text(encoding="utf-8").splitlines()]
    assert a_lines[1]["params"]["max_tokens"] == 1024

    # Rehydrate via OpenAI Batch output JSONL and replay offline cleanly
    oai_in = tmp_path / "req.jsonl"
    oai_out = tmp_path / "res.jsonl"
    oai_in.write_text(
        json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    msg_pong = {"role": "assistant", "content": "pong"}
    oai_out.write_text(
        json.dumps(
            {
                "custom_id": "req-1",
                "response": {
                    "status_code": 200,
                    "body": {
                        "id": "cmpl_batch",
                        "model": "gpt-4o",
                        "choices": [{"index": 0, "message": msg_pong}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cas_out = tmp_path / "rehydrated.tape.json"
    rehydrated = import_openai_batch_jsonl(oai_in, oai_out, output_cassette=cas_out)
    assert len(rehydrated.interactions) == 1
    assert rehydrated.interactions[0].llm.text == "pong"

    with tape(cas_out, mode=TapeMode.REPLAY):
        with httpx.Client() as client:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "ping"}]},
            )
            assert resp.json()["choices"][0]["message"]["content"] == "pong"


def test_batch_cli_export_and_import(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas_path = tmp_path / "src.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("hello", reply="world").build().save()
    req_jsonl = tmp_path / "exp.jsonl"
    assert cli_main(["batch", "export", str(cas_path), "-o", str(req_jsonl), "--json"]) == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["request_count"] == 1

    res_jsonl = tmp_path / "res_cli.jsonl"
    msg_cli = {"role": "assistant", "content": "cli ok"}
    res_jsonl.write_text(
        json.dumps(
            {
                "custom_id": "req-00000",
                "response": {
                    "status_code": 200,
                    "body": {
                        "model": "gpt-4o",
                        "choices": [{"index": 0, "message": msg_cli}],
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    imported_cas = tmp_path / "cli_imp.tape.json"
    assert (
        cli_main(
            [
                "batch",
                "import",
                str(req_jsonl),
                str(res_jsonl),
                "-o",
                str(imported_cas),
                "--json",
            ]
        )
        == 0
    )
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["calls"] == 1


def test_export_batch_preserves_source_body_without_mutation(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "immut.tape.json")
        .add_openai_chat("ping", reply="pong", stream=True)
        .add_openai_chat("plain", reply="ok", stream=False)
        .build()
    )
    export_batch_requests(cas, tmp_path / "oai.jsonl", fmt="openai")
    export_batch_requests(cas, tmp_path / "anth.jsonl", fmt="anthropic")
    assert cas.interactions[0].request.body["stream"] is True
    assert "max_tokens" not in cas.interactions[1].request.body

"""Tests for Wave 29 Prometheus / OpenMetrics telemetry exporter."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    MetricsRegistry,
    SQLiteCassetteStore,
    TapeMode,
    export_cassette_metrics,
    tape,
)
from rhinotape.cli import main as cli_main


def test_metrics_registry_live_session_hook_and_histogram() -> None:
    reg = MetricsRegistry()
    assert reg.render_openmetrics() == ""

    def _live(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cmpl_m",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "done",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_quote", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "total_tokens": 150,
                    "prompt_tokens_details": {"cached_tokens": 40},
                },
            },
        )

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        cpath = Path(td) / "live.tape.json"
        with tape(cpath, mode=TapeMode.RECORD, on_interaction=reg.make_session_hook()):
            with httpx.Client(transport=httpx.MockTransport(_live)) as client:
                client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "quote?"}]},
                )
        with tape(cpath, mode=TapeMode.REPLAY, on_interaction=reg.make_session_hook()):
            with httpx.Client() as client:
                client.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "quote?"}]},
                )

    text = reg.render_openmetrics()
    assert "# TYPE rhinotape_llm_requests_total counter" in text
    assert 'source="live"} 1' in text
    assert 'source="replay"} 1' in text
    assert 'rhinotape_llm_tokens_total{provider="openai",model="gpt-4o",type="input"} 240' in text
    assert 'rhinotape_llm_tokens_total{provider="openai",model="gpt-4o",type="cached"} 80' in text
    assert 'rhinotape_tool_calls_total{provider="openai",model="gpt-4o",tool="get_quote"} 2' in text
    assert 'rhinotape_llm_latency_ms_bucket{provider="openai",model="gpt-4o",le="+Inf"} 2' in text


def test_export_metrics_from_sqlite_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    c1 = (
        CassetteBuilder(tmp_path / "one.tape.json")
        .add_anthropic_message("hi", reply="hello", model="claude-sonnet-4", latency_ms=120.0)
        .build()
    )
    db_path = tmp_path / "store.sqlite3"
    with SQLiteCassetteStore(db_path) as st:
        st.save("one.tape.json", c1)

    exported = export_cassette_metrics(db_path)
    expected_metric = 'provider="anthropic",model="claude-sonnet-4",status="200",source="replay"} 1'
    assert expected_metric in exported
    assert 'le="250"} 1' in exported
    assert 'le="100"} 0' in exported

    out_prom = tmp_path / "out.prom"
    assert cli_main(["metrics", str(db_path), "-o", str(out_prom)]) == 0
    assert out_prom.read_text(encoding="utf-8") == exported

    assert cli_main(["metrics", str(db_path)]) == 0
    assert "rhinotape_llm_cost_usd_total" in capsys.readouterr().out


def test_make_session_hook_distinguishes_live_and_replay_sources_and_escapes_cr(
    tmp_path: Path,
) -> None:
    cas_path = tmp_path / "hook_sources.tape.json"
    url = "https://api.openai.com/v1/chat/completions"

    def _upstream(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "id": "cmpl_hook_1",
                "model": "gpt-4o\rmini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hook-ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    live_reg = MetricsRegistry()
    with tape(
        cas_path,
        mode=TapeMode.RECORD,
        on_interaction=live_reg.make_session_hook(),
    ):
        with httpx.Client(transport=httpx.MockTransport(_upstream)) as client:
            resp = client.post(
                url,
                json={"model": "gpt-4o\rmini", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200

    live_text = live_reg.render_openmetrics()
    assert 'model="gpt-4o\\rmini"' in live_text
    assert 'source="live"} 1' in live_text
    assert 'source="replay"}' not in live_text

    replay_reg = MetricsRegistry()
    with tape(
        cas_path,
        mode=TapeMode.REPLAY,
        on_interaction=replay_reg.make_session_hook(),
    ):
        with httpx.Client() as client:
            rep = client.post(
                url,
                json={"model": "gpt-4o\rmini", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert rep.status_code == 200

    replay_text = replay_reg.render_openmetrics()
    assert 'source="replay"} 1' in replay_text
    assert 'source="live"}' not in replay_text

"""Tests for guardrail overhead, latency tax, and defense-in-depth ROI profiler."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    analyze_guardrail_tax,
    render_guardrail_tax_markdown,
    render_guardrail_tax_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def _make_moderation_call(
    *,
    flagged: bool = False,
    latency_ms: float = 40.0,
    cost_usd: float = 0.0001,
    model: str = "omni-moderation-latest",
) -> Interaction:
    url = "https://api.openai.com/v1/moderations"
    req_body = {"model": model, "input": "user prompt"}
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"id": "modr-1", "model": model, "results": [{"flagged": flagged}]},
        ),
        latency_ms=latency_ms,
        llm=LLMCallSummary(provider="openai", model=model, estimated_cost_usd=cost_usd),
    )


def _make_guard_llm(
    *,
    model: str = "llama-guard-3-8b",
    unsafe: bool = False,
    latency_ms: float = 120.0,
    cost_usd: float = 0.0005,
    headers: dict[str, str] | None = None,
) -> Interaction:
    url = "https://api.groq.com/openai/v1/chat/completions"
    req_body = {"model": model, "messages": [{"role": "user", "content": "classify"}]}
    reply = "UNSAFE\nS1" if unsafe else "SAFE"
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json", **(headers or {})},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}}],
            },
        ),
        latency_ms=latency_ms,
        llm=LLMCallSummary(
            provider="openai",
            model=model,
            text=reply,
            estimated_cost_usd=cost_usd,
        ),
    )


def _make_primary_llm(
    *,
    model: str = "gpt-4o",
    latency_ms: float = 360.0,
    cost_usd: float = 0.0094,
) -> Interaction:
    url = "https://api.openai.com/v1/chat/completions"
    req_body = {"model": model, "messages": [{"role": "user", "content": "answer"}]}
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
            },
        ),
        latency_ms=latency_ms,
        llm=LLMCallSummary(
            provider="openai",
            model=model,
            text="ok",
            estimated_cost_usd=cost_usd,
        ),
    )


def test_lean_guardrail_sidecar_under_budget_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gr_ok.tape.json",
        interactions=[
            _make_moderation_call(latency_ms=40.0, cost_usd=0.0001),
            _make_primary_llm(latency_ms=360.0, cost_usd=0.0099),
        ],
    )
    rep = analyze_guardrail_tax(cas, max_latency_tax_pct=20.0, max_cost_tax_pct=10.0)
    assert rep.passed is True
    assert rep.primary_calls == 1
    assert rep.guardrail_calls == 1
    assert rep.latency_tax_pct == pytest.approx(10.0)
    assert rep.cost_tax_pct == pytest.approx(1.0)
    assert rep.parallelizable_ms_saved == pytest.approx(40.0)


def test_multi_stage_moderation_plus_llama_guard_and_blocks(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gr_stages.tape.json",
        interactions=[
            _make_moderation_call(flagged=False, latency_ms=40.0, cost_usd=0.0002),
            _make_guard_llm(unsafe=False, latency_ms=100.0, cost_usd=0.0004),
            _make_primary_llm(latency_ms=500.0, cost_usd=0.005),
            _make_guard_llm(unsafe=True, latency_ms=90.0, cost_usd=0.0004),
        ],
    )
    rep = analyze_guardrail_tax(cas)
    assert rep.guardrail_calls == 3
    assert rep.blocked_calls == 1
    assert rep.block_rate == pytest.approx(1.0 / 3.0)
    assert rep.parallelizable_ms_saved == pytest.approx(140.0)
    assert [s.name for s in rep.stages] == ["llama-guard-3-8b", "omni-moderation-latest"]


def test_header_role_and_custom_guardrail_models(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gr_custom.tape.json",
        interactions=[
            _make_guard_llm(
                model="safety-classifier-v2",
                unsafe=False,
                latency_ms=200.0,
                cost_usd=0.002,
            ),
            _make_guard_llm(
                model="internal-judge",
                unsafe=False,
                latency_ms=100.0,
                cost_usd=0.001,
                headers={"x-rhinotape-role": "guardrail"},
            ),
            _make_primary_llm(latency_ms=100.0, cost_usd=0.001),
        ],
    )
    rep = analyze_guardrail_tax(
        cas,
        guardrail_models=["safety-classifier-v2"],
        max_latency_tax_pct=50.0,
    )
    assert rep.passed is False
    assert rep.guardrail_calls == 2
    assert rep.latency_tax_pct == pytest.approx(75.0)
    assert len(rep.breaches) == 1


def test_http_403_and_bedrock_guardrail_action_blocks(tmp_path: Path) -> None:
    url = "https://bedrock-runtime.us-east-1.amazonaws.com/guardrail/abc/apply"
    req_body = {"source": "INPUT", "content": []}
    gr_inter = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url, req_body),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"action": "GUARDRAIL_INTERVENED"},
        ),
        latency_ms=55.0,
    )
    cas = Cassette(path=tmp_path / "gr_block.tape.json", interactions=[gr_inter])
    rep = analyze_guardrail_tax(cas)
    assert rep.guardrail_calls == 1
    assert rep.blocked_calls == 1
    assert rep.block_rate == pytest.approx(1.0)
    assert rep.parallelizable_ms_saved == pytest.approx(0.0)


def test_budget_breach_warn_only_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "gr_tax.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_moderation_call(latency_ms=300.0, cost_usd=0.005),
            _make_primary_llm(latency_ms=100.0, cost_usd=0.005),
        ],
    )
    cas.save()

    rep = analyze_guardrail_tax(tmp_path, max_latency_tax_pct=30.0, max_cost_tax_pct=20.0)
    assert rep.passed is False
    assert len(rep.breaches) == 2
    assert "FAIL" in render_guardrail_tax_text(rep)
    assert "## Guardrail Latency & Cost Tax Profiler: `FAIL`" in render_guardrail_tax_markdown(rep)
    assert analyze_guardrail_tax(tmp_path, max_latency_tax_pct=30.0, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        analyze_guardrail_tax(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_latency_tax_pct"):
        analyze_guardrail_tax(cas_path, max_latency_tax_pct=150.0)

    capsys.readouterr()
    assert cli_main(["guardrail-tax", str(cas_path), "--max-cost-tax-pct", "-5"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_guardrail_tax_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_gr.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_moderation_call(latency_ms=200.0, cost_usd=0.005),
            _make_primary_llm(latency_ms=200.0, cost_usd=0.005),
        ],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["guardrail-tax", str(cas_path), "--max-latency-tax-pct", "25", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["latency_tax_pct"] == pytest.approx(50.0)

    out_md = tmp_path / "guardrail_tax.md"
    assert (
        cli_main(
            [
                "guardrail-tax",
                str(cas_path),
                "--max-latency-tax-pct",
                "25",
                "--warn-only",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "| `omni-moderation-latest`" in out_md.read_text(encoding="utf-8")


def test_zero_guardrail_cassette_reports_zero_tax() -> None:
    cas = CassetteBuilder().add_openai_chat("Hi", reply="Hello", latency_ms=100.0).build()
    rep = analyze_guardrail_tax(cas, max_latency_tax_pct=10.0, max_cost_tax_pct=10.0)
    assert rep.passed is True
    assert rep.primary_calls == 1
    assert rep.guardrail_calls == 0
    assert rep.latency_tax_pct == 0.0
    assert rep.cost_tax_pct == 0.0


def test_consecutive_guardrails_before_primary_sum_parallel_savings(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "par.tape.json",
        interactions=[
            _make_moderation_call(latency_ms=30.0),
            _make_guard_llm(latency_ms=70.0),
            _make_primary_llm(latency_ms=400.0),
        ],
    )
    rep = analyze_guardrail_tax(cas)
    assert rep.parallelizable_ms_saved == pytest.approx(100.0)


def test_tape_session_assert_guardrail_budget(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_gr.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_moderation_call(latency_ms=300.0, cost_usd=0.005),
            _make_primary_llm(latency_ms=100.0, cost_usd=0.005),
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r1 = httpx.post(
            "https://api.openai.com/v1/moderations",
            json={"model": "omni-moderation-latest", "input": "user prompt"},
        )
        r2 = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "answer"}]},
        )
        assert r1.status_code == 200 and r2.status_code == 200
        with pytest.raises(TapeAssertionError, match="latency tax"):
            session.assert_guardrail_budget(max_latency_tax_pct=25.0, max_cost_tax_pct=25.0)

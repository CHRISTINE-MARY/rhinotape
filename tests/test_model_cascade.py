"""Tests for cost-quality-latency Pareto frontier analyzer and model cascade simulator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    analyze_model_pareto,
    render_cascade_markdown,
    render_cascade_text,
    simulate_model_cascade,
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


def _build_multi_model_benchmark(tmp_path: Path) -> list[Path]:
    # Queries: Q1 (easy), Q2 (hard for mini), Q3 (easy)
    mini_path = tmp_path / "mini.tape.json"
    (
        CassetteBuilder(mini_path)
        .add_openai_chat(
            "What is 2+2?",
            reply="4",
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=20,
            latency_ms=40.0,
        )
        .add_openai_chat(
            "Derive proof X",
            reply="",  # empty failure triggers escalation
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=0,
            latency_ms=60.0,
        )
        .add_openai_chat(
            "Format JSON",
            reply='{"ok": true}',
            model="gpt-4o-mini",
            input_tokens=100,
            output_tokens=20,
            latency_ms=50.0,
        )
        .save(mini_path)
    )

    # Dominated tier: slower, costlier than gpt-4o-mini, and lower pass rate
    legacy_path = tmp_path / "legacy.tape.json"
    (
        CassetteBuilder(legacy_path)
        .add_openai_chat(
            "What is 2+2?",
            reply="5",
            model="gpt-4.1-mini",
            input_tokens=100,
            output_tokens=20,
            latency_ms=500.0,
        )
        .add_openai_chat(
            "Derive proof X",
            reply="",
            model="gpt-4.1-mini",
            input_tokens=100,
            output_tokens=0,
            latency_ms=700.0,
        )
        .add_openai_chat(
            "Format JSON",
            reply="",
            model="gpt-4.1-mini",
            input_tokens=100,
            output_tokens=0,
            latency_ms=600.0,
        )
        .save(legacy_path)
    )

    flagship_path = tmp_path / "flagship.tape.json"
    (
        CassetteBuilder(flagship_path)
        .add_openai_chat(
            "What is 2+2?",
            reply="4",
            model="gpt-4o",
            input_tokens=100,
            output_tokens=20,
            latency_ms=150.0,
        )
        .add_openai_chat(
            "Derive proof X",
            reply="Full formal derivation completed.",
            model="gpt-4o",
            input_tokens=100,
            output_tokens=200,
            latency_ms=300.0,
        )
        .add_openai_chat(
            "Format JSON",
            reply='{"ok": true}',
            model="gpt-4o",
            input_tokens=100,
            output_tokens=20,
            latency_ms=180.0,
        )
        .save(flagship_path)
    )
    return [mini_path, legacy_path, flagship_path]


def test_pareto_frontier_identifies_optimal_and_dominated_models(tmp_path: Path) -> None:
    paths = _build_multi_model_benchmark(tmp_path)
    frontier = analyze_model_pareto(paths)
    assert "gpt-4o-mini" in frontier.pareto_models
    assert "gpt-4o" in frontier.pareto_models
    assert "gpt-4.1-mini" in frontier.dominated_models
    assert frontier.recommended_cascade == ["gpt-4o-mini", "gpt-4o"]


def test_simulate_model_cascade_computes_savings_and_escalations(tmp_path: Path) -> None:
    paths = _build_multi_model_benchmark(tmp_path)
    sim = simulate_model_cascade(
        paths,
        cascade_order=["gpt-4o-mini", "gpt-4o"],
        baseline_model="gpt-4o",
    )
    assert sim.total_queries == 3
    assert sim.tier_hits == {"gpt-4o-mini": 2, "gpt-4o": 1}
    assert sim.escalation_count == 1
    assert sim.cascade_pass_rate == pytest.approx(1.0)
    assert sim.baseline_pass_rate == pytest.approx(1.0)
    assert sim.cost_savings_usd > 0.0
    assert sim.savings_pct > 25.0


def test_simulate_escalates_on_http_error_and_truncation(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat("Q1", reply="oops", model="gpt-4o-mini", status_code=500)
        .add_openai_chat("Q1", reply="Recovered ok", model="gpt-4o", status_code=200)
        .add_openai_chat(
            "Q2",
            reply='{"broken": ',
            model="gpt-4o-mini",
            extra_request_body={"response_format": {"type": "json_object"}},
        )
        .add_openai_chat(
            "Q2",
            reply='{"fixed": true}',
            model="gpt-4o",
            extra_request_body={"response_format": {"type": "json_object"}},
        )
        .build()
    )
    sim = simulate_model_cascade(cas, cascade_order=["gpt-4o-mini", "gpt-4o"])
    assert sim.total_queries == 2
    assert sim.escalation_count == 2
    assert sim.tier_hits["gpt-4o"] == 2
    assert sim.cascade_pass_rate == pytest.approx(1.0)


def test_escalate_on_truncation_finish_reason_length(tmp_path: Path) -> None:
    url = "https://api.openai.com/v1/chat/completions"
    req_mini = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Long summary"}]}
    req_big = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Long summary"}]}
    i_mini = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_mini,
            fingerprint=fingerprint_request("POST", url, req_mini),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Partial text"},
                        "finish_reason": "length",
                    }
                ],
            },
        ),
        latency_ms=40.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o-mini", text="Partial text"),
    )
    i_big = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_big,
            fingerprint=fingerprint_request("POST", url, req_big),
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Complete summary text."},
                        "finish_reason": "stop",
                    }
                ],
            },
        ),
        latency_ms=120.0,
        llm=LLMCallSummary(provider="openai", model="gpt-4o", text="Complete summary text."),
    )
    cas = Cassette(path=tmp_path / "trunc.tape.json", interactions=[i_mini, i_big])
    sim = simulate_model_cascade(cas, cascade_order=["gpt-4o-mini", "gpt-4o"])
    assert sim.escalation_count == 1
    assert sim.tier_hits == {"gpt-4o-mini": 0, "gpt-4o": 1}

    sim_no_trunc = simulate_model_cascade(
        cas, cascade_order=["gpt-4o-mini", "gpt-4o"], escalate_on_truncation=False
    )
    assert sim_no_trunc.escalation_count == 0
    assert sim_no_trunc.tier_hits == {"gpt-4o-mini": 1, "gpt-4o": 0}


def test_single_directory_target_and_renderers(tmp_path: Path) -> None:
    _build_multi_model_benchmark(tmp_path)
    frontier = analyze_model_pareto(tmp_path)
    sim = simulate_model_cascade(tmp_path, cascade_order=frontier.recommended_cascade)
    txt = render_cascade_text(frontier, sim)
    md = render_cascade_markdown(frontier, sim)
    assert "PARETO" in txt and "DOMINATED" in txt and "Savings" in txt
    assert "## Model Pareto Frontier & Cascade Analysis" in md
    assert "### Speculative Cascade Simulation" in md


def test_render_cascade_accepts_simulation_alone(tmp_path: Path) -> None:
    paths = _build_multi_model_benchmark(tmp_path)
    sim = simulate_model_cascade(paths, cascade_order=["gpt-4o-mini", "gpt-4o"])
    assert "Cascade Simulation" in render_cascade_text(sim)
    assert "### Speculative Cascade Simulation" in render_cascade_markdown(sim)


def test_validation_errors_and_missing_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError):
        analyze_model_pareto(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="target sequence"):
        analyze_model_pareto([])

    cas = CassetteBuilder().add_openai_chat("hi", reply="hello", model="gpt-4o").build()
    with pytest.raises(ValueError, match="cascade_order"):
        simulate_model_cascade(cas, cascade_order=[])

    cas_path = tmp_path / "single.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("hi", reply="hello", model="gpt-4o").save(cas_path)
    capsys.readouterr()
    assert cli_main(["cascade-sim", str(cas_path), "--order", " , "]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_cascade_sim_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = _build_multi_model_benchmark(tmp_path)
    capsys.readouterr()
    rc = cli_main(
        [
            "cascade-sim",
            str(paths[0]),
            str(paths[2]),
            "--order",
            "gpt-4o-mini,gpt-4o",
            "--baseline",
            "gpt-4o",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pareto"]["recommended_cascade"] == ["gpt-4o-mini", "gpt-4o"]
    assert payload["simulation"]["escalation_count"] == 1

    out_md = tmp_path / "cascade.md"
    assert cli_main(["cascade-sim", str(tmp_path), "--markdown", "-o", str(out_md)]) == 0
    assert "## Model Pareto Frontier & Cascade Analysis" in out_md.read_text(encoding="utf-8")


def test_pareto_handles_empty_interactions() -> None:
    cas = CassetteBuilder().build()
    frontier = analyze_model_pareto(cas)
    assert frontier.points == []
    assert frontier.recommended_cascade == []

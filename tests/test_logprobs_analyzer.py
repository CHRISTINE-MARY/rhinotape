"""Tests for token logprob perplexity, entropy, and hallucination-spike analyzer."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    analyze_logprobs,
    render_logprobs_markdown,
    render_logprobs_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.scrubbing import fingerprint_request


def _make_oai_logprob_cassette(path: Path, items: list[dict[str, object]]) -> Path:
    CassetteBuilder().add_openai_chat("Fact check", reply="Tokyo").save(path)
    cas = Cassette.load(path)
    inter = cas.interactions[0]
    rb = dict(inter.response.body)
    rb["choices"] = [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Tokyo"},
            "finish_reason": "stop",
            "logprobs": {"content": items},
        }
    ]
    cas.interactions[0] = replace(inter, response=replace(inter.response, body=rb))
    cas.save()
    return path


def test_high_confidence_logprobs_pass_with_low_perplexity(tmp_path: Path) -> None:
    cas = _make_oai_logprob_cassette(
        tmp_path / "confident.tape.json",
        [
            {"token": "Tokyo", "logprob": math.log(0.95)},
            {"token": " tower", "logprob": math.log(0.92)},
        ],
    )

    rep = analyze_logprobs(cas)
    assert rep.passed is True
    assert rep.turns_with_logprobs == 1
    assert rep.overall_perplexity == pytest.approx(1.07, abs=0.05)
    assert rep.spikes == ()
    assert "Logprob Uncertainty Audit: PASS" in render_logprobs_text(rep)


def test_detects_token_spike_margin_and_shannon_entropy(tmp_path: Path) -> None:
    cas = _make_oai_logprob_cassette(
        tmp_path / "spike.tape.json",
        [
            {"token": "Revenue", "logprob": math.log(0.90)},
            {
                "token": "42M",
                "logprob": math.log(0.04),
                "top_logprobs": [
                    {"token": "40M", "logprob": math.log(0.45)},
                    {"token": "41M", "logprob": math.log(0.42)},
                    {"token": "42M", "logprob": math.log(0.04)},
                ],
            },
        ],
    )

    rep = analyze_logprobs(cas, min_token_prob=0.10)
    assert rep.passed is False
    assert len(rep.spikes) == 1
    spike = rep.spikes[0]
    assert spike.token == "42M"
    assert spike.top2_margin == pytest.approx(0.03, abs=1e-4)
    assert spike.entropy_bits is not None and spike.entropy_bits > 1.0
    assert "## Logprob Uncertainty Audit: `FAIL`" in render_logprobs_markdown(rep)


def test_gemini_avg_logprobs_and_chosen_candidates_extraction(tmp_path: Path) -> None:
    cas = tmp_path / "gemini_lp.tape.json"
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    hdrs = {"content-type": "application/json"}
    req_body = {"contents": [{"parts": [{"text": "Who invented Python?"}]}]}
    resp_body = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Guido"}]},
                "finishReason": "STOP",
                "logprobsResult": {
                    "chosenCandidates": [
                        {"token": "Guido", "logProbability": math.log(0.05)},
                    ]
                },
            }
        ]
    }
    fp = fingerprint_request("POST", url, req_body)
    inter = Interaction(
        request=RecordedRequest("POST", url, hdrs, req_body, fp),
        response=RecordedResponse(200, hdrs, resp_body),
    )
    Cassette(path=cas, interactions=[inter]).save()

    rep = analyze_logprobs(cas, min_token_prob=0.10)
    assert rep.passed is False
    assert rep.turns_with_logprobs == 1
    assert rep.spikes[0].token == "Guido"


def test_session_assert_confident_logprobs_pass_and_fail(tmp_path: Path) -> None:
    ok_cas = _make_oai_logprob_cassette(
        tmp_path / "ok_lp.tape.json",
        [{"token": "Paris", "logprob": math.log(0.96)}],
    )
    with tape(ok_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Fact check"}]},
            )
        s_ok.assert_confident_logprobs()

    bad_cas = _make_oai_logprob_cassette(
        tmp_path / "bad_lp.tape.json",
        [{"token": "Guesswork", "logprob": math.log(0.01)}],
    )
    with tape(bad_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Fact check"}]},
            )
        with pytest.raises(TapeAssertionError, match="Logprob uncertainty"):
            s_bad.assert_confident_logprobs()


def test_logprobs_cli_and_all_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = _make_oai_logprob_cassette(
        tmp_path / "cli_lp.tape.json",
        [{"token": "WildGuess", "logprob": math.log(0.03)}],
    )

    assert main(["logprobs", str(cas), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["spike_count"] == 1

    assert main(["logprobs", str(cas), "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "LogprobReport",
        "LogprobTokenSpike",
        "LogprobTurnStats",
        "analyze_logprobs",
        "render_logprobs_markdown",
        "render_logprobs_text",
    ):
        assert sym in rhinotape.__all__

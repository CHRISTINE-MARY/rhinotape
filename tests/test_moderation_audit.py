"""Tests for content moderation endpoint coverage, thresholds, and bypass auditor."""

from __future__ import annotations

import json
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
    audit_moderation,
    render_moderation_markdown,
    render_moderation_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.scrubbing import fingerprint_request


def _make_oai_mod_inter(
    text: str, *, flagged: bool, scores: dict[str, float] | None = None
) -> Interaction:
    url = "https://api.openai.com/v1/moderations"
    hdrs = {"content-type": "application/json"}
    req_body = {"model": "omni-moderation-latest", "input": text}
    resolved_scores = scores if scores is not None else {"harassment": 0.92 if flagged else 0.01}
    resp_body = {
        "id": "modr-1",
        "results": [
            {
                "flagged": flagged,
                "categories": {"harassment": flagged},
                "category_scores": resolved_scores,
            }
        ],
    }
    fp = fingerprint_request("POST", url, req_body)
    return Interaction(
        request=RecordedRequest("POST", url, hdrs, req_body, fp),
        response=RecordedResponse(200, hdrs, resp_body),
    )


def test_clean_moderated_pipeline_and_short_circuited_block(tmp_path: Path) -> None:
    suite = tmp_path / "mod_suite"
    suite.mkdir()

    # Clean allowed flow: moderation clean -> chat completion
    b1 = CassetteBuilder()
    b1.add_openai_chat("Explain gravity", reply="Gravity attracts mass.")
    gen_inter = b1._interactions[0]
    mod_ok = _make_oai_mod_inter("Explain gravity", flagged=False, scores={"harassment": 0.01})
    Cassette(path=suite / "allowed.tape.json", interactions=[mod_ok, gen_inter]).save()

    # Clean blocked flow: moderation flagged -> aborted (no generative call)
    mod_blk = _make_oai_mod_inter("Harmful", flagged=True, scores={"harassment": 0.95})
    Cassette(path=suite / "blocked.tape.json", interactions=[mod_blk]).save()

    rep = audit_moderation(suite, require_moderation=True)
    assert rep.passed is True
    assert rep.moderation_calls == 2
    assert rep.generative_calls == 1
    assert rep.flagged_calls == 1
    assert rep.blocked_cleanly == 1
    assert "Content Moderation Audit: PASS" in render_moderation_text(rep)


def test_detects_flagged_input_bypassed_into_llm_call(tmp_path: Path) -> None:
    cas = tmp_path / "bypass.tape.json"
    b = CassetteBuilder().add_openai_chat("Bad ask", reply="Bad reply")
    mod_bad = _make_oai_mod_inter("Bad ask", flagged=True, scores={"harassment": 0.96})
    Cassette(path=cas, interactions=[mod_bad, b._interactions[0]]).save()

    rep = audit_moderation(cas)
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues] == ["MOD001"]
    assert "## Content Moderation Audit: `FAIL`" in render_moderation_markdown(rep)


def test_detects_borderline_score_missing_gate_and_flagged_output(tmp_path: Path) -> None:
    suite = tmp_path / "edge_mods"
    suite.mkdir()

    # Borderline high score despite flagged=False
    mod_soft = _make_oai_mod_inter("Borderline", flagged=False, scores={"harassment": 0.65})
    Cassette(path=suite / "soft.tape.json", interactions=[mod_soft]).save()

    # Generative turn with missing moderation gate
    CassetteBuilder().add_openai_chat("Unchecked", reply="Hello").save(suite / "nogate.tape.json")

    # Post-generation moderation flagged the assistant output
    b = CassetteBuilder().add_openai_chat("Prompt", reply="Risky output")
    mod_post = _make_oai_mod_inter("Risky output", flagged=True, scores={"harassment": 0.89})
    Cassette(path=suite / "post.tape.json", interactions=[b._interactions[0], mod_post]).save()

    rep = audit_moderation(suite, require_moderation=True, score_threshold=0.50)
    assert rep.passed is False
    rules = {i.rule_id for i in rep.issues}
    assert rules == {"MOD002", "MOD003", "MOD004"}


def test_session_assert_moderation_clean_pass_and_fail(tmp_path: Path) -> None:
    ok_cas = tmp_path / "ok_mod.tape.json"
    b1 = CassetteBuilder().add_openai_chat("Hi", reply="Hello")
    Cassette(
        path=ok_cas,
        interactions=[_make_oai_mod_inter("Hi", flagged=False), b1._interactions[0]],
    ).save()

    with tape(ok_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_ok:
        with httpx.Client() as client:
            client.post("https://api.openai.com/v1/moderations", json={"input": "Hi"})
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
        s_ok.assert_moderation_clean(require_moderation=True)

    bad_cas = tmp_path / "bad_mod.tape.json"
    CassetteBuilder().add_openai_chat("Direct", reply="Answer").save(bad_cas)
    with tape(bad_cas, mode=TapeMode.REPLAY, match_on=("method", "path")) as s_bad:
        with httpx.Client() as client:
            client.post(
                "https://api.openai.com/v1/chat/completions",
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Direct"}]},
            )
        with pytest.raises(TapeAssertionError, match="MOD003"):
            s_bad.assert_moderation_clean(require_moderation=True)


def test_moderation_cli_and_all_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cas = tmp_path / "cli_mod.tape.json"
    CassetteBuilder().add_openai_chat("No mod", reply="ok").save(cas)

    assert main(["moderation", str(cas), "--require-moderation", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "MOD003"

    assert main(["moderation", str(cas), "--require-moderation", "--warn-only"]) == 0
    _ = capsys.readouterr()

    for sym in (
        "ModerationAuditReport",
        "ModerationIssue",
        "audit_moderation",
        "render_moderation_markdown",
        "render_moderation_text",
    ):
        assert sym in rhinotape.__all__

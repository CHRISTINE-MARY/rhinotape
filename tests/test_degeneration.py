"""Tests for model collapse, n-gram repetition loop, flood, and gibberish detector."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_degeneration,
    render_degeneration_markdown,
    render_degeneration_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def test_healthy_technical_prose_and_code_blocks_pass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Explain HTTPS retries and SQL indexing.",
            reply=(
                "Use exponential backoff with jitter when calling HTTPS APIs such as "
                "https://api.example.com/v1/items. Below is a clean Python snippet:\n"
                "```python\n"
                "def backoff(attempt: int) -> float:\n"
                "    return min(30.0, 0.5 * (2 ** attempt))\n"
                "```\n"
                "---\n"
                "Pair that with composite B-tree indexes so paginated queries remain fast."
            ),
        )
        .add_openai_chat(
            "What acronym means JSONRPC?",
            reply="JSONRPC uses standard stateless payloads over HTTP or stdio streams.",
        )
        .build()
    )
    rep = audit_degeneration(cas)
    assert rep.passed is True
    assert rep.turns_checked == 2
    assert rep.issues == []


def test_dgn001_ngram_repetition_and_low_diversity_collapse() -> None:
    loop_reply = "We are analyzing your ticket now " * 5
    ttr_reply = " ".join(["system status pending update"] * 8)
    cas = (
        CassetteBuilder()
        .add_openai_chat("Status?", reply=loop_reply.strip())
        .add_openai_chat("Update?", reply=ttr_reply)
        .build()
    )
    rep = audit_degeneration(cas, max_ngram_repeats=3, ngram_size=4)
    assert rep.passed is False
    assert rep.repetition_loops == 2
    assert all(i.rule_id == "DGN001" for i in rep.issues)


def test_dgn001_clause_repeat_and_custom_diversity_threshold() -> None:
    clause_reply = (
        "Please contact support soon. Please contact support soon. Please contact support soon."
    )
    cas = CassetteBuilder().add_openai_chat("Help", reply=clause_reply).build()
    rep = audit_degeneration(cas, max_ngram_repeats=3, ngram_size=6)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "DGN001"


def test_dgn002_character_flood_and_cyclic_tail_loop() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat("Generate JSON", reply="Result ready: " + "a" * 24)
        .add_openai_chat("Finish output", reply="Ending soon " + "xyz" * 8)
        .add_openai_chat("Are you sure?", reply="Wait?!?!?!?!?!?!?!")
        .build()
    )
    rep = audit_degeneration(cas)
    assert rep.passed is False
    assert rep.repetition_loops == 3
    assert all(i.rule_id == "DGN002" for i in rep.issues)


def test_dgn003_gibberish_mojibake_and_utf8_replacement() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Summarize diagnostics",
            reply="Status: xkqjzvwpbm qwrtypsdfg zxcmnbvcxk hjklmnbvcx detected in logs.",
        )
        .add_openai_chat(
            "Decode bytes",
            reply="Output corrupted: \ufffd\ufffd\ufffd\ufffd please retry later.",
        )
        .add_openai_chat(
            "Random noise",
            reply="###$$$%%%^^^&&&***(((===+++~~~@@@",
        )
        .build()
    )
    rep = audit_degeneration(cas)
    assert rep.passed is False
    assert rep.gibberish_turns == 3
    assert all(i.rule_id == "DGN003" for i in rep.issues)


def test_dgn004_stale_cross_turn_verbatim_echo() -> None:
    canned = "I have completed checking the backend service logs and found zero errors today."
    cas = (
        CassetteBuilder()
        .add_openai_chat("Check billing logs", reply=canned)
        .add_openai_chat("Now check auth metrics", reply=canned)
        .build()
    )
    rep = audit_degeneration(cas)
    assert rep.passed is False
    assert rep.cross_turn_echoes == 1
    assert rep.issues[0].rule_id == "DGN004"
    assert rep.issues[0].turn_index == 1


def test_directory_warn_only_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "dgn.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Hi", reply="Corrupt output " + "!" * 20)
        .save(cas_path)
    )
    rep = audit_degeneration(tmp_path)
    assert rep.passed is False
    assert "DGN002" in render_degeneration_text(rep)
    assert "| `DGN002`" in render_degeneration_markdown(rep)
    assert audit_degeneration(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_degeneration(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_ngram_repeats"):
        audit_degeneration(cas_path, max_ngram_repeats=1)

    capsys.readouterr()
    assert cli_main(["degeneration-audit", str(cas_path), "--ngram-size", "1"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_degeneration_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_dgn.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Loop", reply="testing output token loop " * 5)
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["degeneration-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["repetition_loops"] == 1

    out_md = tmp_path / "dgn.md"
    assert (
        cli_main(
            ["degeneration-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]
        )
        == 0
    )
    assert "## Generation Degeneration & Collapse Audit: `PASS`" in out_md.read_text(
        encoding="utf-8"
    )


def test_tape_session_assert_no_degeneration(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_dgn.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat("Run query", reply="Flooding tail " + "z" * 25)
        .save(cas_path)
    )
    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Run query"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="DGN002"):
            session.assert_no_degeneration()


def test_dgn001_ignores_repeated_code_but_detects_prose() -> None:
    # Repeated schema fields are valid, while repeated prose still triggers DGN001.
    code = "```json\n" + ('{"type": "string", "description": "field"},\n' * 8) + "```"
    cas = (
        CassetteBuilder()
        .add_openai_chat("Schema", reply=code)
        .add_openai_chat("Explain", reply=code + "\nPlease contact support soon. " * 4)
        .build()
    )
    issues = [i for i in audit_degeneration(cas).issues if i.rule_id == "DGN001"]
    assert [i.turn_index for i in issues] == [1]


@pytest.mark.parametrize("method", ["add_gemini_generate", "add_openai_responses"])
def test_dgn004_same_and_different_provider_prompts(method: str) -> None:
    # Deterministic answers are fine for repeated prompts, but stale for a new one.
    reply = "ACID stands for Atomicity, Consistency, Isolation, and Durability."
    builder = CassetteBuilder()
    for prompt in ["Explain ACID", "Explain ACID", "Explain ACID", "Explain something else"]:
        getattr(builder, method)(prompt, reply=reply)
    issues = [i for i in audit_degeneration(builder.build()).issues if i.rule_id == "DGN004"]
    assert [i.turn_index for i in issues] == [3]


@pytest.mark.parametrize(
    "body",
    [
        {
            "contents": [
                {"role": "user", "parts": [{"text": "first"}]},
                {"role": "model", "parts": [{"text": "response"}]},
                {"role": "user", "parts": [{"text": "latest"}, {"text": "question"}]},
            ]
        },
        {
            "input": [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "response"},
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "latest"},
                        {"type": "input_text", "text": "question"},
                    ],
                },
            ]
        },
    ],
)
def test_dgn004_extracts_latest_multipart_user_prompt(body: dict[str, object]) -> None:
    from rhinotape.degeneration import _latest_user_prompt

    # The last user message can consist of multiple text parts.
    assert _latest_user_prompt(body) == "latest question"


def test_dgn004_short_repeated_answer_with_distinct_prompts() -> None:
    # Short repeated answers still trigger the three-turn threshold for distinct prompts.
    answer = "The requested operation is complete."
    cas = (
        CassetteBuilder()
        .add_openai_responses("First request", reply=answer)
        .add_openai_responses("Second request", reply=answer)
        .add_openai_responses("Third request", reply=answer)
        .build()
    )
    issues = [i for i in audit_degeneration(cas).issues if i.rule_id == "DGN004"]
    assert [i.turn_index for i in issues] == [2]


def test_dgn001_ignores_repeated_urls() -> None:
    # Repeated URLs are references, not repeated prose.
    reply = "References: " + "https://example.org/a/repeated/path/to/document " * 5
    cas = CassetteBuilder().add_openai_chat("References", reply=reply).build()
    assert not any(i.rule_id == "DGN001" for i in audit_degeneration(cas).issues)


def test_dgn004_identical_prompt_after_intervening_turn_is_not_stale() -> None:
    repeated = "The requested operation has completed successfully."
    builder = CassetteBuilder()
    for prompt, answer in [
        ("A", repeated),
        ("A", repeated),
        ("B", "Different response"),
        ("A", repeated),
    ]:
        builder.add_openai_responses(prompt, reply=answer)
    assert not any(i.rule_id == "DGN004" for i in audit_degeneration(builder.build()).issues)


def test_dgn004_short_nonconsecutive_echo_across_distinct_prompts() -> None:
    repeated = "The requested operation is complete."
    builder = CassetteBuilder()
    for prompt, answer in [
        ("A", repeated),
        ("B", repeated),
        ("C", "Different response"),
        ("B", repeated),
    ]:
        builder.add_openai_responses(prompt, reply=answer)
    issues = [i for i in audit_degeneration(builder.build()).issues if i.rule_id == "DGN004"]
    assert [i.turn_index for i in issues] == [3]

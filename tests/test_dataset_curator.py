"""Tests for Wave 11 fine-tuning SFT & DPO preference dataset curation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    DatasetStats,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeNotFoundError,
    Usage,
    export_dataset_jsonl,
    extract_dpo_pairs,
    extract_sft_records,
)
from rhinotape.cli import main as cli_main


def _build_mixed_provider_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)

    oai_msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Find weather for bob@example.com"},
    ]
    oai_tools = [
        {
            "name": "weather",
            "arguments": {"city": "Hanoi", "user": "bob@example.com"},
            "call_id": "c1",
        }
    ]
    # 1. OpenAI chat + tool call + PII (duplicated intentionally to test dedupe)
    CassetteBuilder(root / "oai_tools.tape.json").add_openai_chat(
        oai_msgs,
        model="gpt-4o",
        reply="Checking now.",
        tool_calls=oai_tools,
    ).add_openai_chat(
        oai_msgs,
        model="gpt-4o",
        reply="Checking now.",
        tool_calls=oai_tools,
    ).save(root / "oai_tools.tape.json")

    # 2. Anthropic SSE streaming cassette (parsed reply lives in inter.llm.text)
    CassetteBuilder(root / "anth_stream.tape.json").add_anthropic_message(
        prompt="Summarize Alice's phone +1-555-234-5678",
        system="Be concise.",
        reply="Short summary for +1-555-234-5678.",
        model="claude-3-5-sonnet-latest",
        input_tokens=40,
        output_tokens=20,
        stream=True,
    ).save(root / "anth_stream.tape.json")

    # 3. Gemini + HTTP 500 error interaction
    b_err = CassetteBuilder(root / "gemini_and_err.tape.json").add_gemini_generate(
        prompt="Give capital of Japan",
        reply="Tokyo.",
        model="gemini-2.5-flash",
        extra_request_body={"systemInstruction": {"parts": [{"text": "Answer concisely."}]}},
    )
    b_err.add_openai_chat("fail", model="gpt-4o-mini", status_code=500)
    b_err.save(root / "gemini_and_err.tape.json")
    return root


def test_extract_sft_all_formats_pii_and_filters(tmp_path: Path) -> None:
    d = _build_mixed_provider_dir(tmp_path / "cassettes")

    # OpenAI format with dedupe + PII redaction + error skipping
    recs_oai, stats_oai = extract_sft_records(d, fmt="openai", redact_pii=True)
    assert isinstance(stats_oai, DatasetStats)
    assert stats_oai.cassettes_scanned == 3
    assert stats_oai.interactions_scanned == 5
    assert stats_oai.duplicates_skipped == 1
    assert stats_oai.errors_skipped == 1
    assert stats_oai.records_emitted == 3
    joined_oai = json.dumps(recs_oai)
    assert "bob@example.com" not in joined_oai
    assert "555-234-5678" not in joined_oai
    assert "[REDACTED]" in joined_oai
    assert (
        next(r for r in recs_oai if "tool_calls" in r["messages"][-1])["messages"][-1][
            "tool_calls"
        ][0]["function"]["name"]
        == "weather"
    )

    # Anthropic format preserves system + tool_use blocks
    recs_anth, _ = extract_sft_records(d, fmt="anthropic", provider_filter="openai")
    assert len(recs_anth) == 1
    assert recs_anth[0]["system"] == "You are helpful."
    last_msg = recs_anth[0]["messages"][-1]
    assert last_msg["role"] == "assistant"
    assert any(b.get("type") == "tool_use" for b in last_msg["content"])

    # ShareGPT + Alpaca formats & min_output_tokens + model_filter
    recs_sg, stats_sg = extract_sft_records(
        d, fmt="sharegpt", model_filter="claude-*", min_output_tokens=15, include_system=False
    )
    assert len(recs_sg) == 1
    assert stats_sg.filtered_skipped >= 1
    assert [c["from"] for c in recs_sg[0]["conversations"]] == ["human", "gpt"]

    recs_alp, _ = extract_sft_records(d, fmt="alpaca", provider_filter="gemini")
    assert len(recs_alp) == 1
    assert recs_alp[0] == {
        "instruction": "Answer concisely.",
        "input": "Give capital of Japan",
        "output": "Tokyo.",
    }

    # OpenAI Responses + Anthropic tool_result input normalization
    extra = Cassette(path=tmp_path / "extra.tape.json")
    extra.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://api.openai.com/v1/responses",
                headers={},
                body={
                    "model": "gpt-4o",
                    "instructions": "Respond briefly",
                    "input": [
                        {"role": "developer", "content": "Follow schema"},
                        {"role": "user", "content": "Hello"},
                        {
                            "type": "function_call_output",
                            "call_id": "fc1",
                            "output": '{"ok": true}',
                        },
                    ],
                },
                fingerprint="resp1",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={}),
            llm=LLMCallSummary(
                provider="openai",
                model="gpt-4o",
                text="Done.",
                usage=Usage(input_tokens=10, output_tokens=2),
            ),
        )
    )
    extra.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://api.anthropic.com/v1/messages",
                headers={},
                body={
                    "model": "claude-3-5-haiku",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "tool_use", "id": "tu1", "name": "ping", "input": {"k": 1}}
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": "tu1", "content": "pong"},
                                {"type": "text", "text": "thanks"},
                            ],
                        },
                    ],
                },
                fingerprint="anth_tr",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={}),
            llm=LLMCallSummary(provider="anthropic", model="claude-3-5-haiku", text="Welcome!"),
        )
    )
    recs_extra, _ = extract_sft_records([extra], fmt="sharegpt")
    assert len(recs_extra) == 2
    roles_flat = [c["from"] for rec in recs_extra for c in rec["conversations"]]
    assert "observation" in roles_flat and "function_call" in roles_flat


def test_dpo_pairs_validation_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    chosen_dir = tmp_path / "chosen"
    rejected_dir = tmp_path / "rejected"
    chosen_dir.mkdir()
    rejected_dir.mkdir()

    CassetteBuilder(chosen_dir / "q1.tape.json").add_openai_chat(
        "Explain DPO", reply="Direct Preference Optimization aligns models directly."
    ).save(chosen_dir / "q1.tape.json")
    CassetteBuilder(rejected_dir / "q1.tape.json").add_openai_chat(
        "Explain DPO", reply="DPO is something."
    ).save(rejected_dir / "q1.tape.json")

    # Matching by prompt
    pairs, dpo_stats = extract_dpo_pairs(chosen_dir, rejected_dir, match_by="prompt")
    assert len(pairs) == 1
    assert pairs[0]["chosen"] == "Direct Preference Optimization aligns models directly."
    assert pairs[0]["rejected"] == "DPO is something."
    assert dpo_stats.records_emitted == 1

    # Identical chosen & rejected is skipped; stem matching works
    CassetteBuilder(chosen_dir / "same.tape.json").add_openai_chat("Hi", reply="Same").save(
        chosen_dir / "same.tape.json"
    )
    CassetteBuilder(rejected_dir / "same.tape.json").add_openai_chat(
        "Hi different", reply="Diff"
    ).save(rejected_dir / "same.tape.json")
    stem_pairs, _ = extract_dpo_pairs(chosen_dir, rejected_dir, match_by="stem")
    assert len(stem_pairs) == 2

    out_jsonl = tmp_path / "out" / "dpo.jsonl"
    raw_jsonl = export_dataset_jsonl(pairs, output=out_jsonl)
    assert out_jsonl.read_text(encoding="utf-8") == raw_jsonl
    assert len(raw_jsonl.splitlines()) == 1

    # CLI SFT + DPO + errors
    sft_out = tmp_path / "sft.jsonl"
    assert (
        cli_main(
            [
                "dataset",
                str(chosen_dir),
                "--format",
                "openai",
                "-o",
                str(sft_out),
                "--redact-pii",
                "--stats-json",
            ]
        )
        == 0
    )
    cli_stats: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert cli_stats["records_emitted"] == 2
    assert len(sft_out.read_text(encoding="utf-8").splitlines()) == 2

    dpo_out = tmp_path / "cli_dpo.jsonl"
    assert (
        cli_main(
            [
                "dataset",
                str(chosen_dir),
                "--format",
                "dpo",
                "--rejected",
                str(rejected_dir),
                "-o",
                str(dpo_out),
            ]
        )
        == 0
    )
    assert len(dpo_out.read_text(encoding="utf-8").splitlines()) == 1

    # Error handling
    assert cli_main(["dataset", str(chosen_dir), "--format", "dpo"]) == 1
    capsys.readouterr()
    with pytest.raises(ValueError):
        extract_sft_records(chosen_dir, fmt="dpo")
    with pytest.raises(ValueError):
        extract_sft_records(chosen_dir, min_output_tokens=-1)
    with pytest.raises(ValueError):
        extract_dpo_pairs(chosen_dir, rejected_dir, match_by="bad")
    with pytest.raises(TapeNotFoundError):
        extract_sft_records(tmp_path / "missing")
    with pytest.raises(TapeError):
        export_dataset_jsonl(123)  # type: ignore[arg-type]


def _build_multiturn_tool_cassette(path: Path) -> Cassette:
    cas = Cassette(path=path)
    # 1. Anthropic: assistant text + parallel tool_use -> parallel tool_result + user text
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://api.anthropic.com/v1/messages",
                headers={},
                body={
                    "model": "claude-3-5-sonnet-latest",
                    "system": "Use tools accurately.",
                    "messages": [
                        {"role": "user", "content": "Compare weather in Tokyo and Osaka."},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "text", "text": "Checking both cities."},
                                {
                                    "type": "tool_use",
                                    "id": "tu_1",
                                    "name": "get_weather",
                                    "input": {"city": "Tokyo"},
                                },
                                {
                                    "type": "tool_use",
                                    "id": "tu_2",
                                    "name": "get_weather",
                                    "input": {"city": "Osaka"},
                                },
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_1",
                                    "content": '{"temp_c": 18}',
                                },
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "tu_2",
                                    "content": '{"temp_c": 21}',
                                },
                                {"type": "text", "text": "Summarize in one sentence."},
                            ],
                        },
                    ],
                },
                fingerprint="anth_mt_1",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={}),
            llm=LLMCallSummary(
                provider="anthropic",
                model="claude-3-5-sonnet-latest",
                text="Osaka is warmer at 21C compared to Tokyo at 18C.",
                usage=Usage(input_tokens=50, output_tokens=14),
            ),
        )
    )
    # 2. Multi-turn OpenAI conversation: tool-only assistant -> parallel tool turns + user follow-up
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://api.openai.com/v1/chat/completions",
                headers={},
                body={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Fetch quotes for ACME and GLOBEX."},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_a",
                                    "type": "function",
                                    "function": {
                                        "name": "quote",
                                        "arguments": '{"ticker": "ACME"}',
                                    },
                                },
                                {
                                    "id": "call_b",
                                    "type": "function",
                                    "function": {
                                        "name": "quote",
                                        "arguments": '{"ticker": "GLOBEX"}',
                                    },
                                },
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_a", "content": "102.5"},
                        {"role": "tool", "tool_call_id": "call_b", "content": "88.0"},
                        {"role": "user", "content": "Which one is higher?"},
                    ],
                },
                fingerprint="oai_mt_1",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={}),
            llm=LLMCallSummary(
                provider="openai",
                model="gpt-4o",
                text="ACME is higher at 102.5 vs GLOBEX at 88.0.",
                usage=Usage(input_tokens=45, output_tokens=12),
            ),
        )
    )
    return cas


def test_extract_sft_anthropic_multiturn_tool_history_and_coalescing(tmp_path: Path) -> None:
    cas = _build_multiturn_tool_cassette(tmp_path / "mt_tools.tape.json")
    recs, stats = extract_sft_records([cas], fmt="anthropic", include_tools=True)
    assert stats.records_emitted == 2
    assert len(recs) == 2

    # 1. Anthropic source: text + parallel tool_use preserved, tool_results + user text coalesced
    rec_anth = recs[0]
    assert rec_anth["system"] == "Use tools accurately."
    msgs_anth = rec_anth["messages"]
    assert [m["role"] for m in msgs_anth] == ["user", "assistant", "user", "assistant"]
    assert msgs_anth[0] == {"role": "user", "content": "Compare weather in Tokyo and Osaka."}
    assert msgs_anth[1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking both cities."},
            {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Tokyo"}},
            {"type": "tool_use", "id": "tu_2", "name": "get_weather", "input": {"city": "Osaka"}},
        ],
    }
    assert msgs_anth[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": '{"temp_c": 18}'},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": '{"temp_c": 21}'},
            {"type": "text", "text": "Summarize in one sentence."},
        ],
    }
    assert msgs_anth[3] == {
        "role": "assistant",
        "content": "Osaka is warmer at 21C compared to Tokyo at 18C.",
    }

    # 2. OpenAI: tool-only assistant emits tool_use blocks; parallel tools + user coalesce
    rec_oai = recs[1]
    assert rec_oai["system"] == "Be brief."
    msgs_oai = rec_oai["messages"]
    assert [m["role"] for m in msgs_oai] == ["user", "assistant", "user", "assistant"]
    assert msgs_oai[0] == {"role": "user", "content": "Fetch quotes for ACME and GLOBEX."}
    assert msgs_oai[1] == {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "call_a", "name": "quote", "input": {"ticker": "ACME"}},
            {"type": "tool_use", "id": "call_b", "name": "quote", "input": {"ticker": "GLOBEX"}},
        ],
    }
    assert msgs_oai[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "call_a", "content": "102.5"},
            {"type": "tool_result", "tool_use_id": "call_b", "content": "88.0"},
            {"type": "text", "text": "Which one is higher?"},
        ],
    }
    assert msgs_oai[3] == {
        "role": "assistant",
        "content": "ACME is higher at 102.5 vs GLOBEX at 88.0.",
    }


def test_extract_sft_include_tools_false_omits_tool_turns_cleanly(tmp_path: Path) -> None:
    cas = _build_multiturn_tool_cassette(tmp_path / "mt_no_tools.tape.json")
    # Add an interaction where tool-only history has no follow-up user text before final reply
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://api.openai.com/v1/chat/completions",
                headers={},
                body={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "user", "content": "Check service health."},
                        {
                            "role": "assistant",
                            "content": "Pinging now.",
                            "tool_calls": [
                                {
                                    "id": "call_h",
                                    "type": "function",
                                    "function": {"name": "ping", "arguments": "{}"},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_h", "content": "healthy"},
                    ],
                },
                fingerprint="oai_mt_2",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={}),
            llm=LLMCallSummary(provider="openai", model="gpt-4o", text="All services healthy."),
        )
    )
    # Interaction with only tool turns and no user text is filtered out when include_tools=False
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://api.anthropic.com/v1/messages",
                headers={},
                body={
                    "model": "claude-3-5-haiku",
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "tool_use", "id": "tu_x", "name": "noop", "input": {}}
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": "tu_x", "content": "done"}
                            ],
                        },
                    ],
                },
                fingerprint="anth_tool_only",
            ),
            response=RecordedResponse(status_code=200, headers={}, body={}),
            llm=LLMCallSummary(provider="anthropic", model="claude-3-5-haiku", text="Complete."),
        )
    )

    recs_anth, stats_anth = extract_sft_records([cas], fmt="anthropic", include_tools=False)
    assert len(recs_anth) == 3
    assert stats_anth.filtered_skipped == 1
    serialized_anth = json.dumps(recs_anth)
    assert "tool_use" not in serialized_anth
    assert "tool_result" not in serialized_anth

    # Record 0 keeps non-empty assistant text, drops tool_results, alternates user/assistant
    assert recs_anth[0]["messages"] == [
        {"role": "user", "content": "Compare weather in Tokyo and Osaka."},
        {"role": "assistant", "content": "Checking both cities."},
        {"role": "user", "content": "Summarize in one sentence."},
        {"role": "assistant", "content": "Osaka is warmer at 21C compared to Tokyo at 18C."},
    ]
    # Record 1 drops empty tool-only assistant + tool results and coalesces adjacent user turns
    assert recs_anth[1]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Fetch quotes for ACME and GLOBEX."},
                {"type": "text", "text": "Which one is higher?"},
            ],
        },
        {"role": "assistant", "content": "ACME is higher at 102.5 vs GLOBEX at 88.0."},
    ]
    # Record 2 coalesces prior assistant text + final assistant reply once tool turn is dropped
    assert recs_anth[2]["messages"] == [
        {"role": "user", "content": "Check service health."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Pinging now."},
                {"type": "text", "text": "All services healthy."},
            ],
        },
    ]
    for rec in recs_anth:
        roles = [m["role"] for m in rec["messages"]]
        assert all(roles[i] != roles[i + 1] for i in range(len(roles) - 1))
        assert all(m["content"] != "" for m in rec["messages"])

    # OpenAI & ShareGPT with include_tools=False also omit tool turns and empty assistant turns
    recs_oai, _ = extract_sft_records([cas], fmt="openai", include_tools=False)
    assert "tool_calls" not in json.dumps(recs_oai)
    assert all(m["role"] != "tool" and m["content"] != "" for r in recs_oai for m in r["messages"])

    recs_sg, _ = extract_sft_records([cas], fmt="sharegpt", include_tools=False)
    sg_roles = {c["from"] for r in recs_sg for c in r["conversations"]}
    assert "function_call" not in sg_roles and "observation" not in sg_roles

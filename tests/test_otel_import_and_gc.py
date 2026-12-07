"""Tests for OTel/OpenInference/Langfuse importer, cassette GC, and categorized CLI --help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    collect_unused_cassettes,
    import_from_otel,
    render_gc_markdown,
    render_gc_text,
)
from rhinotape.cli import build_parser
from rhinotape.cli import main as cli_main


def test_import_otel_openinference_langfuse_ndjson_and_cli_codegen(tmp_path: Path) -> None:
    # Line 1: Non-LLM PostgreSQL span (should be skipped when filter_llm_only=True)
    db_line = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "name": "SELECT users",
                                "attributes": [
                                    {"key": "db.system", "value": {"stringValue": "postgresql"}},
                                    {
                                        "key": "http.url",
                                        "value": {"stringValue": "http://db.internal:5432/query"},
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }

    # Line 2: OpenInference / Arize Phoenix span (`llm.*` flattened indexed attributes)
    phoenix_line = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "name": "ChatCompletion",
                                "startTimeUnixNano": "1700000000000000000",
                                "endTimeUnixNano": "1700000000250000000",
                                "attributes": [
                                    {"key": "llm.system", "value": {"stringValue": "openai"}},
                                    {"key": "llm.model_name", "value": {"stringValue": "gpt-4o"}},
                                    {
                                        "key": "llm.input_messages.0.message.role",
                                        "value": {"stringValue": "user"},
                                    },
                                    {
                                        "key": "llm.input_messages.0.message.content",
                                        "value": {
                                            "stringValue": "Email bob@example.com the weather"
                                        },
                                    },
                                    {
                                        "key": "llm.output_messages.0.message.role",
                                        "value": {"stringValue": "assistant"},
                                    },
                                    {
                                        "key": "llm.output_messages.0.message.content",
                                        "value": {"stringValue": "Checking weather now."},
                                    },
                                    {
                                        "key": (
                                            "llm.output_messages.0.message"
                                            ".tool_calls.0.tool_call.function.name"
                                        ),
                                        "value": {"stringValue": "get_weather"},
                                    },
                                    {
                                        "key": (
                                            "llm.output_messages.0.message"
                                            ".tool_calls.0.tool_call.function.arguments"
                                        ),
                                        "value": {"stringValue": '{"city":"Tokyo"}'},
                                    },
                                    {
                                        "key": "llm.token_count.prompt",
                                        "value": {"intValue": "24"},
                                    },
                                    {
                                        "key": "llm.token_count.completion",
                                        "value": {"intValue": "12"},
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }

    # Line 3: Langfuse / Traceloop span (`gen_ai.prompt.0.*` + `gen_ai.completion.0.*`) + OTel v1.28
    langfuse_line = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "name": "anthropic.chat",
                                "attributes": [
                                    {
                                        "key": "gen_ai.system",
                                        "value": {"stringValue": "anthropic"},
                                    },
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "claude-sonnet-4-20250514"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.role",
                                        "value": {"stringValue": "user"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.content",
                                        "value": {"stringValue": "Summarize Tokyo forecast"},
                                    },
                                    {
                                        "key": "gen_ai.completion.0.role",
                                        "value": {"stringValue": "assistant"},
                                    },
                                    {
                                        "key": "gen_ai.completion.0.content",
                                        "value": {"stringValue": "Sunny, 22C in Tokyo."},
                                    },
                                    {
                                        "key": "gen_ai.usage.prompt_tokens",
                                        "value": {"intValue": "18"},
                                    },
                                    {
                                        "key": "gen_ai.usage.completion_tokens",
                                        "value": {"intValue": "9"},
                                    },
                                ],
                            },
                            {
                                "name": "otel.v128.chat",
                                "attributes": [
                                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "gpt-4o-mini"},
                                    },
                                    {
                                        "key": "gen_ai.input.messages",
                                        "value": {
                                            "stringValue": json.dumps(
                                                [{"role": "user", "content": "Say hi"}]
                                            )
                                        },
                                    },
                                    {
                                        "key": "gen_ai.output.messages",
                                        "value": {
                                            "stringValue": json.dumps(
                                                [
                                                    {
                                                        "role": "assistant",
                                                        "content": "Hi from OTel v1.28!",
                                                    }
                                                ]
                                            )
                                        },
                                    },
                                ],
                            },
                        ]
                    }
                ]
            }
        ]
    }

    ndjson_path = tmp_path / "collector.otel.jsonl"
    ndjson_path.write_text(
        "\n".join(json.dumps(row) for row in (db_line, phoenix_line, langfuse_line)) + "\n",
        encoding="utf-8",
    )

    cas = import_from_otel(ndjson_path, filter_llm_only=True, redact_pii=True)
    assert len(cas.interactions) == 3

    # Turn 0: OpenInference/Phoenix with PII redacted & tool call extracted
    i0 = cas.interactions[0]
    assert i0.llm.provider == "openai"
    assert i0.llm.model == "gpt-4o"
    assert [tc.name for tc in i0.llm.tool_calls] == ["get_weather"]
    assert i0.llm.usage.total_tokens == 36
    assert "bob@example.com" not in json.dumps(i0.request.body)

    # Turn 1: Langfuse/Anthropic
    i1 = cas.interactions[1]
    assert i1.llm.provider == "anthropic"
    assert i1.llm.text == "Sunny, 22C in Tokyo."
    assert i1.llm.usage.total_tokens == 27

    # Turn 2: OTel GenAI v1.28 structured messages
    i2 = cas.interactions[2]
    assert i2.llm.text == "Hi from OTel v1.28!"

    # CLI `rhinotape import-otel --llm-only --codegen`
    out_cas = tmp_path / "prod.tape.json"
    out_test = tmp_path / "test_prod_otel.py"
    rc = cli_main(
        [
            "import-otel",
            str(ndjson_path),
            "-o",
            str(out_cas),
            "--llm-only",
            "--redact-pii",
            "--codegen",
            str(out_test),
            "--json",
        ]
    )
    assert rc == 0
    assert out_cas.is_file()
    assert len(Cassette.load(out_cas).interactions) == 3
    generated_py = out_test.read_text(encoding="utf-8")
    assert "def test_" in generated_py
    assert "get_weather" in generated_py


def test_cassette_gc_report_source_scan_and_cli_delete(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tapes_dir = tmp_path / "cassettes"
    tests_dir = tmp_path / "tests"
    tapes_dir.mkdir()
    tests_dir.mkdir()

    used_by_src = tapes_dir / "checkout_flow.tape.json"
    used_by_report = tapes_dir / "billing_sync.tape.jsonl"
    orphan = tapes_dir / "legacy_dead_agent.tape.json"
    for p in (used_by_src, used_by_report, orphan):
        CassetteBuilder(p).add_openai_chat("hello", reply="world").save()

    (tests_dir / "test_checkout.py").write_text(
        '@pytest.mark.tape("checkout_flow")\ndef test_checkout(): pass\n',
        encoding="utf-8",
    )
    report_json = tmp_path / "tape-report.json"
    report_json.write_text(
        json.dumps(
            {"tests": [{"nodeid": "tests/test_b.py::test_b", "cassette": str(used_by_report)}]}
        ),
        encoding="utf-8",
    )

    rep = collect_unused_cassettes(
        tapes_dir,
        tape_report=report_json,
        source_dirs=[tests_dir],
        delete=False,
    )
    assert rep.total_cassettes == 3
    assert rep.referenced_cassettes == 2
    assert rep.unused_cassettes == ("legacy_dead_agent.tape.json",)
    assert rep.reclaimable_bytes > 0
    assert "legacy_dead_agent.tape.json" in render_gc_text(rep)
    assert "### Unused Cassettes" in render_gc_markdown(rep)

    # CLI `--fail-on-unused` returns 1 in dry-run mode
    rc_fail = cli_main(
        [
            "gc",
            str(tapes_dir),
            "--tape-report",
            str(report_json),
            "--source-dir",
            str(tests_dir),
            "--fail-on-unused",
        ]
    )
    assert rc_fail == 1
    capsys.readouterr()

    # CLI `--delete --json` deletes only the orphaned cassette and exits 0
    rc_del = cli_main(
        [
            "gc",
            str(tapes_dir),
            "--tape-report",
            str(report_json),
            "--source-dir",
            str(tests_dir),
            "--delete",
            "--json",
        ]
    )
    assert rc_del == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["deleted_cassettes"] == ["legacy_dead_agent.tape.json"]
    assert not orphan.exists()
    assert used_by_src.exists()
    assert used_by_report.exists()


def test_categorized_cli_root_help_includes_all_categories_and_every_subcommand() -> None:
    parser = build_parser()
    help_text = parser.format_help()
    for section in (
        "Core Record, Replay & Lifecycle:",
        "Servers, Proxies & Execution:",
        "Import, Export & Codegen:",
        "Eval, FinOps & Analytics:",
        "Security, Safety & Domain Audits:",
    ):
        assert section in help_text

    sub_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    assert len(sub_actions) == 1
    for cmd_name in sub_actions[0].choices:
        assert f"  {cmd_name} " in help_text, f"Subcommand {cmd_name!r} missing from --help"


def test_otel_import_tolerates_invalid_ints_extracts_parts_and_gc_resolves_short_stems(
    tmp_path: Path,
) -> None:
    # 1. OTel import handles non-numeric strings/NaN/bool tokens, bad timestamps, and v1.29 parts
    otel_payload = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "name": "gen_ai.chat",
                                "startTimeUnixNano": "not-a-ns",
                                "endTimeUnixNano": True,
                                "attributes": [
                                    {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "gpt-4o"},
                                    },
                                    {
                                        "key": "gen_ai.usage.input_tokens",
                                        "value": {"stringValue": "oops"},
                                    },
                                    {
                                        "key": "gen_ai.usage.output_tokens",
                                        "value": {"boolValue": True},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.role",
                                        "value": {"stringValue": "assistant"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.content",
                                        "value": {"stringValue": ""},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.tool_calls.0.id",
                                        "value": {"stringValue": "call_prev"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.tool_calls.0.function.name",
                                        "value": {"stringValue": "fetch_doc"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.0.tool_calls.0.function.arguments",
                                        "value": {"stringValue": '{"id": 1}'},
                                    },
                                    {
                                        "key": "gen_ai.prompt.1.role",
                                        "value": {"stringValue": "tool"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.1.tool_call_id",
                                        "value": {"stringValue": "call_prev"},
                                    },
                                    {
                                        "key": "gen_ai.prompt.1.content",
                                        "value": {"stringValue": "doc-body"},
                                    },
                                    {
                                        "key": "gen_ai.output.messages",
                                        "value": {
                                            "stringValue": json.dumps(
                                                [
                                                    {
                                                        "role": "assistant",
                                                        "parts": [
                                                            {
                                                                "type": "text",
                                                                "content": "Checking parts.",
                                                            },
                                                            {
                                                                "type": "tool_call",
                                                                "id": "call_part_1",
                                                                "name": "lookup_order",
                                                                "arguments": {"order_id": "A1"},
                                                            },
                                                        ],
                                                    }
                                                ]
                                            )
                                        },
                                    },
                                ],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    otel_path = tmp_path / "edge.otel.json"
    otel_path.write_text(json.dumps(otel_payload), encoding="utf-8")
    cas = import_from_otel(otel_path)
    assert len(cas.interactions) == 1
    inter = cas.interactions[0]
    assert inter.llm.usage.input_tokens == 0
    assert inter.llm.usage.output_tokens == 0
    assert inter.latency_ms == 0.0
    assert inter.llm.text == "Checking parts."
    assert [tc.name for tc in inter.llm.tool_calls] == ["lookup_order"]
    assert inter.llm.tool_calls[0].call_id == "call_part_1"
    assert isinstance(inter.request.body, dict)
    assert inter.request.body["messages"][0]["tool_calls"][0]["function"]["name"] == "fetch_doc"
    assert inter.request.body["messages"][1]["tool_call_id"] == "call_prev"

    # 2. GC resolves relative paths against tape_report.parent and short (<3 char) stems via markers
    tapes_dir = tmp_path / "tapes"
    reports_dir = tmp_path / "reports"
    tests_dir = tmp_path / "gc_tests"
    tapes_dir.mkdir()
    reports_dir.mkdir()
    tests_dir.mkdir()

    short_stem = tapes_dir / "qa.tape.json"
    rel_reported = tapes_dir / "report_rel.tape.json"
    unreferenced_short = tapes_dir / "in.tape.json"
    for p in (short_stem, rel_reported, unreferenced_short):
        CassetteBuilder(p).add_openai_chat("hi", reply="ok").save()

    (tests_dir / "test_short.py").write_text(
        '@pytest.mark.tape("qa")\ndef test_qa(): pass\n# uses python keyword in here\n',
        encoding="utf-8",
    )
    report_path = reports_dir / "tape-report.json"
    report_path.write_text(
        json.dumps({"tests": [{"nodeid": "test_x", "cassette": "../tapes/report_rel.tape.json"}]}),
        encoding="utf-8",
    )

    gc_rep = collect_unused_cassettes(tapes_dir, tape_report=report_path, source_dirs=[tests_dir])
    assert gc_rep.unused_cassettes == ("in.tape.json",)

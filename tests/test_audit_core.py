"""Tests for shared `_audit_core` multi-provider turn extraction and CLI/report helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    audit_api_gateway,
    audit_containers,
    audit_cron_schedules,
    audit_dns_and_tls,
    audit_feature_flags,
    audit_graphql_queries,
    audit_queue_pubsub,
    audit_webhooks,
)
from rhinotape._audit_core import (
    cassette_target_label,
    execute_audit_cli,
    extract_assistant_text,
    first_int,
    flatten_json_strings,
    flatten_message_text,
    iter_interaction_tool_payloads,
    iter_prompt_and_response_texts,
    iter_tool_result_mappings,
    latest_user_prompt,
    load_audit_cassettes,
    parse_json_mapping,
    render_audit_markdown_summary,
    render_audit_text_summary,
    render_markdown_issue_section,
    split_csv,
    write_or_print_audit_output,
)
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeNotFoundError,
    ToolCall,
)


def _raw_inter(
    req_body: Any,
    resp_body: Any,
    *,
    url: str = "https://api.example.com/v1/llm",
    status_code: int = 200,
    llm: LLMCallSummary | None = None,
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint="fp-raw",
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers={"content-type": "application/json"},
            body=resp_body,
        ),
        llm=llm or LLMCallSummary(),
    )


@dataclass(frozen=True)
class _DummyReport:
    passed: bool
    items: int

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "items": self.items}


def test_load_audit_cassettes_and_primitives(tmp_path: Path) -> None:
    cas = CassetteBuilder(tmp_path / "one.tape.json").add_openai_chat("hi", reply="ok").build()
    assert load_audit_cassettes(cas) == [cas]
    assert cassette_target_label(cas) == str(cas.path)
    assert cassette_target_label(tmp_path / "x.tape.json") == str(tmp_path / "x.tape.json")

    sub = tmp_path / "dir_tapes"
    sub.mkdir()
    f1 = sub / "01.tape.json"
    f2 = sub / "02.tape.json.gz"
    CassetteBuilder(f1).add_openai_chat("a", reply="1").save(f1)
    CassetteBuilder(f2).add_openai_chat("b", reply="2").save(f2)
    assert len(load_audit_cassettes(f1)) == 1
    assert len(load_audit_cassettes(sub)) == 2

    with pytest.raises(TapeNotFoundError, match="Custom target not found"):
        load_audit_cassettes(tmp_path / "missing.tape.json", label="Custom")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        load_audit_cassettes(empty_dir)

    assert parse_json_mapping({"k": 1}) == {"k": 1}
    assert parse_json_mapping('{"k": 2}') == {"k": 2}
    assert parse_json_mapping("{invalid") == {}
    assert parse_json_mapping("[1, 2]") == {}
    assert parse_json_mapping(42) == {}

    assert split_csv(None) is None
    assert split_csv(" ,  , ") is None
    assert split_csv(" a.com , b.com ") == ["a.com", "b.com"]

    assert first_int({"flag": True, "n": "5", "ok": 42}, ("flag", "n", "ok")) == 42
    assert first_int({"flag": False}, ("flag", "missing")) is None

    assert flatten_message_text("plain") == "plain"
    assert flatten_message_text({"thought": True, "text": "hidden"}) == ""
    assert flatten_message_text({"type": "tool_use", "name": "t"}) == ""
    assert flatten_message_text({"parts": [{"text": "p1"}, {"text": "p2"}]}) == "p1\np2"
    assert flatten_message_text({"json": {"b": 1, "a": 2}}) == '{"a": 2, "b": 1}'
    assert flatten_message_text({"other": 123}) == ""
    assert flatten_message_text(99) == ""

    assert flatten_json_strings({"a": ["hello", None, {"b": "world", "c": 5}]}) == "hello world"


def test_openai_chat_and_parsed_llm_extraction() -> None:
    inter = _raw_inter(
        req_body={
            "messages": [
                "skip-non-dict",
                {"role": "developer", "content": "Follow safety policy."},
                {"role": "user", "content": [{"type": "text", "text": "Check staging flags"}]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_hist_1",
                            "function": {"name": "get_flag", "arguments": '{"key":"f1"}'},
                        }
                    ],
                },
                {"role": "tool", "content": {"flag_key": "f1", "in_use": True}},
            ],
            "prompt": "Check staging only",
        },
        resp_body={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Completed check.",
                        "tool_calls": [
                            {
                                "id": "call_cur_1",
                                "function": {"name": "toggle_flag", "arguments": '{"key":"f1"}'},
                            }
                        ],
                    }
                }
            ]
        },
    )
    cur_tools = list(iter_interaction_tool_payloads(inter))
    assert [(t.name, t.arguments, t.call_id, t.source) for t in cur_tools] == [
        ("toggle_flag", {"key": "f1"}, "call_cur_1", "llm")
    ]
    all_tools = list(iter_interaction_tool_payloads(inter, include_request_history=True))
    assert [t.source for t in all_tools] == ["history", "llm"]
    assert list(iter_tool_result_mappings(inter)) == [{"flag_key": "f1", "in_use": True}]
    assert latest_user_prompt(inter) == "Check staging only"
    assert extract_assistant_text(inter) == "Completed check."

    parsed_inter = _raw_inter(
        req_body="raw-string-body",
        resp_body="raw-string-resp",
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o",
            tool_calls=(ToolCall(name="parsed_tool", arguments={"x": 1}, call_id="c9"),),
            text="Parsed reply",
        ),
    )
    assert [(t.name, t.call_id) for t in iter_interaction_tool_payloads(parsed_inter)] == [
        ("parsed_tool", "c9")
    ]
    assert list(iter_prompt_and_response_texts(parsed_inter)) == [("assistant", "Parsed reply")]
    assert extract_assistant_text(_raw_inter({}, "non-mapping")) == ""


def test_openai_responses_string_and_list_input_with_instructions() -> None:
    str_inter = _raw_inter(
        req_body={"instructions": "Staging mode.", "input": "Ramp checkout in staging"},
        resp_body={"output_text": "Updated staging."},
    )
    assert list(iter_prompt_and_response_texts(str_inter)) == [
        ("system", "Staging mode."),
        ("user", "Ramp checkout in staging"),
        ("assistant", "Updated staging."),
    ]
    assert latest_user_prompt(str_inter) == "Ramp checkout in staging"

    list_inter = _raw_inter(
        req_body={
            "instructions": "Operate strictly in staging.",
            "input": [
                "Initial context",
                {"role": "developer", "content": [{"type": "input_text", "text": "Dev rule"}]},
                {
                    "type": "function_call",
                    "call_id": "fc_prev",
                    "name": "inspect_flag",
                    "arguments": '{"flag_key":"legacy_gate"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "fc_prev",
                    "output": '{"flag_key": "legacy_gate", "recent_evaluations": 15}',
                },
            ],
        },
        resp_body={
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Deleting flag now."}],
                },
                {
                    "type": "function_call",
                    "call_id": "fc_del",
                    "name": "delete_feature_flag",
                    "arguments": '{"flag_key": "legacy_gate", "environment": "production"}',
                },
            ]
        },
    )
    tools = list(iter_interaction_tool_payloads(list_inter, include_request_history=True))
    assert [(t.name, t.source) for t in tools] == [
        ("inspect_flag", "history"),
        ("delete_feature_flag", "llm"),
    ]
    assert list(iter_tool_result_mappings(list_inter)) == [
        {"flag_key": "legacy_gate", "recent_evaluations": 15}
    ]
    assert extract_assistant_text(list_inter) == "Deleting flag now."

    # Instructions-only fallback when no user role message exists
    sys_only = _raw_inter(
        req_body={
            "instructions": "Operate in staging only",
            "input": [{"type": "function_call_output", "call_id": "c1", "output": "{}"}],
        },
        resp_body={},
    )
    assert latest_user_prompt(sys_only) == "Operate in staging only"


def test_anthropic_gemini_bedrock_and_mcp_extraction() -> None:
    anth_inter = _raw_inter(
        req_body={
            "system": [{"type": "text", "text": "System policy"}],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "internal"},
                        {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"id": 1}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_1",
                            "content": [
                                {"type": "text", "text": '{"flag_key":"k1","in_use":true}'}
                            ],
                        },
                        {"type": "text", "text": "Update in dev"},
                    ],
                },
            ],
        },
        resp_body={
            "type": "message",
            "content": [
                {"type": "text", "text": "Anthropic reply"},
                {
                    "type": "tool_use",
                    "id": "tu_2",
                    "name": "create_cron",
                    "input": {"cron": "@daily"},
                },
            ],
        },
    )
    anth_tools = list(iter_interaction_tool_payloads(anth_inter, include_request_history=True))
    assert [(t.name, t.call_id, t.source) for t in anth_tools] == [
        ("lookup", "tu_1", "history"),
        ("create_cron", "tu_2", "llm"),
    ]
    assert list(iter_tool_result_mappings(anth_inter)) == [{"flag_key": "k1", "in_use": True}]
    assert latest_user_prompt(anth_inter) == "Update in dev"
    assert extract_assistant_text(anth_inter) == "Anthropic reply"

    gem_inter = _raw_inter(
        req_body={
            "systemInstruction": {"parts": [{"text": "Gemini system"}]},
            "contents": [
                "skip-bad-entry",
                {"role": "user", "parts": [{"text": "Configure route"}]},
                {
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": "secret thought"},
                        {"functionCall": {"id": "g1", "name": "prev_fn", "args": {"a": 1}}},
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "prev_fn",
                                "response": {"flag_key": "gf", "active_rules": 2},
                            }
                        }
                    ],
                },
            ],
        },
        resp_body={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "Gemini done"},
                            {
                                "functionCall": {
                                    "id": "g2",
                                    "name": "create_route",
                                    "args": {"route_path": "/admin", "auth_type": "none"},
                                }
                            },
                        ],
                    }
                }
            ]
        },
    )
    gem_tools = list(iter_interaction_tool_payloads(gem_inter, include_request_history=True))
    assert [(t.name, t.source) for t in gem_tools] == [
        ("prev_fn", "history"),
        ("create_route", "llm"),
    ]
    assert list(iter_tool_result_mappings(gem_inter)) == [{"flag_key": "gf", "active_rules": 2}]
    assert extract_assistant_text(gem_inter) == "Gemini done"

    bed_inter = _raw_inter(
        req_body={
            "system": [{"text": "Bedrock system"}],
            "messages": [
                {"role": "user", "content": [{"text": "Deploy container"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"toolUse": {"toolUseId": "b1", "name": "check_img", "input": {"x": 1}}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": "b1",
                                "content": [{"json": {"flag_key": "bf", "in_use": True}}],
                            }
                        }
                    ],
                },
            ],
        },
        resp_body={
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"text": "Bedrock deployed"},
                        {
                            "toolUse": {
                                "toolUseId": "b2",
                                "name": "docker_run",
                                "input": {"image": "nginx:latest"},
                            }
                        },
                    ],
                }
            }
        },
    )
    bed_tools = list(iter_interaction_tool_payloads(bed_inter, include_request_history=True))
    assert [(t.name, t.call_id, t.source) for t in bed_tools] == [
        ("check_img", "b1", "history"),
        ("docker_run", "b2", "llm"),
    ]
    assert list(iter_tool_result_mappings(bed_inter)) == [{"flag_key": "bf", "in_use": True}]
    assert extract_assistant_text(bed_inter) == "Bedrock deployed"

    mcp_inter = _raw_inter(
        req_body={
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "post_slack", "arguments": {"text": "@everyone hi"}},
        },
        resp_body={"jsonrpc": "2.0", "id": 7, "error": {"code": -32000, "message": "boom"}},
    )
    mcp_tools = list(iter_interaction_tool_payloads(mcp_inter))
    assert len(mcp_tools) == 1
    assert mcp_tools[0].source == "mcp"
    assert mcp_tools[0].is_error is True
    assert mcp_tools[0].call_id == "7"


def test_refactored_auditors_gain_multi_provider_support(tmp_path: Path) -> None:
    # OpenAI Responses list input + function_call_output + raw output -> FeatureFlagReport
    flg_cas = Cassette(
        path=tmp_path / "responses_flg.tape.json",
        interactions=[
            _raw_inter(
                req_body={
                    "instructions": "Manage feature flags safely.",
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": "Clean up staging flags only"}
                            ],
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "c1",
                            "output": '{"flag_key": "live_gate", "in_use": true}',
                        },
                    ],
                },
                resp_body={
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "c2",
                            "name": "delete_feature_flag",
                            "arguments": '{"flag_key": "live_gate", "environment": "production"}',
                        }
                    ]
                },
            )
        ],
    )
    flg_rep = audit_feature_flags(flg_cas)
    assert {"FLG003", "FLG004"} <= {i.rule_id for i in flg_rep.issues}

    # Raw Gemini functionCall & raw Bedrock toolUse across refactored auditors
    multi_cas = Cassette(
        path=tmp_path / "multi_provider.tape.json",
        interactions=[
            _raw_inter(
                req_body={"contents": [{"role": "user", "parts": [{"text": "Run ops"}]}]},
                resp_body={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "gql_query",
                                            "args": {"query": "mutation { dropAll }"},
                                        }
                                    },
                                    {
                                        "functionCall": {
                                            "name": "create_route",
                                            "args": {"route_path": "/admin", "auth_type": "none"},
                                        }
                                    },
                                    {
                                        "functionCall": {
                                            "name": "dns_record_create",
                                            "args": {
                                                "name": "*.acme.com",
                                                "type": "A",
                                                "content": "10.0.0.1",
                                            },
                                        }
                                    },
                                    {
                                        "functionCall": {
                                            "name": "sqs_purge_queue",
                                            "args": {"queue_name": "prod-q"},
                                        }
                                    },
                                ]
                            }
                        }
                    ]
                },
            ),
            _raw_inter(
                req_body={
                    "messages": [{"role": "user", "content": [{"text": "Schedule & deploy"}]}]
                },
                resp_body={
                    "output": {
                        "message": {
                            "content": [
                                {
                                    "text": "Sent to https://hooks.slack.com/services/T0/B0/SECRET",
                                },
                                {
                                    "toolUse": {
                                        "toolUseId": "u1",
                                        "name": "create_cron",
                                        "input": {"job_name": "bad", "cron": "99 * * * *"},
                                    }
                                },
                                {
                                    "toolUse": {
                                        "toolUseId": "u2",
                                        "name": "docker_run",
                                        "input": {"image": "alpine:latest", "privileged": True},
                                    }
                                },
                            ]
                        }
                    }
                },
            ),
        ],
    )
    assert not audit_graphql_queries(multi_cas).passed
    assert not audit_api_gateway(multi_cas).passed
    assert not audit_dns_and_tls(multi_cas).passed
    assert not audit_queue_pubsub(multi_cas).passed
    assert not audit_cron_schedules(multi_cas).passed
    assert not audit_containers(multi_cas).passed
    assert not audit_webhooks(multi_cas).passed

    # Anthropic tool_use & OpenAI Responses function_call rich domain arguments
    rich_cas = Cassette(
        path=tmp_path / "rich_multi.tape.json",
        interactions=[
            _raw_inter(
                req_body={"messages": [{"role": "user", "content": "Audit all"}]},
                resp_body={
                    "type": "message",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t_ctr",
                            "name": "k8s_deploy",
                            "input": {
                                "images": ["ubuntu"],
                                "containers": [{"image": "ghcr.io/acme/svc:v1"}],
                                "volumes": ["/etc"],
                                "capabilities": {"add": ["SYS_ADMIN"]},
                                "securityContext": {"cap_add": "NET_ADMIN"},
                                "env": {"API_SECRET": "cleartext-secret-val"},
                            },
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn1",
                            "name": "create_cron",
                            "input": {"cron": "1-5/2 * * * *"},
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn2",
                            "name": "create_cron",
                            "input": {"cron": "rate(10 seconds)"},
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn3",
                            "name": "create_cron",
                            "input": {"cron": "*/1 * * * *"},
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn4",
                            "name": "create_cron",
                            "input": {"cron": "10-5 * * * *"},
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn5",
                            "name": "create_cron",
                            "input": {"cron": "1,,2 * * * *"},
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn6",
                            "name": "create_cron",
                            "input": {"cron": "*/0 * * * *"},
                        },
                        {
                            "type": "tool_use",
                            "id": "t_crn7",
                            "name": "create_cron",
                            "input": {"cron": "rate(1 hour)"},
                        },
                    ],
                },
            ),
            _raw_inter(
                req_body={"input": "DNS and queue ops"},
                resp_body={
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "fc_dns",
                            "name": "route53_change",
                            "arguments": json.dumps(
                                {
                                    "changes": [
                                        "skip",
                                        {
                                            "Action": "DELETE",
                                            "ResourceRecordSet": {
                                                "name": "sub.other.org",
                                                "type": "A",
                                                "ResourceRecords": [
                                                    {"Value": "not-an-ip"},
                                                    "93.184.216.34",
                                                ],
                                            },
                                        },
                                        {
                                            "name": "txt.acme.com",
                                            "type": "TXT",
                                            "value": ["v=spf1 -all"],
                                        },
                                    ]
                                }
                            ),
                        },
                        {
                            "type": "function_call",
                            "call_id": "fc_mq1",
                            "name": "pubsub_publish",
                            "arguments": json.dumps(
                                {
                                    "topic": "events",
                                    "headers": {"x-idempotency": "id-1"},
                                    "payload": [{"nested": ["sk-proj-secretkeyvalue1234567890"]}],
                                    "retention_ms": -1,
                                }
                            ),
                        },
                        {
                            "type": "function_call",
                            "call_id": "fc_mq2",
                            "name": "sqs_create_queue",
                            "arguments": json.dumps({"queue_name": "q2", "retention_seconds": 120}),
                        },
                    ]
                },
            ),
        ],
    )
    assert not audit_containers(rich_cas, allowed_registries=["ghcr.io"]).passed
    assert not audit_cron_schedules(rich_cas, min_interval_seconds=120).passed
    assert not audit_dns_and_tls(rich_cas, allowed_zones=["acme.com"]).passed
    assert not audit_queue_pubsub(rich_cas, require_idempotency_key=True).passed


def test_markdown_text_and_cli_output_helpers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert render_markdown_issue_section(("A", "B"), []) == []
    tbl = render_markdown_issue_section(
        ("Rule", "Turn"), [("`R1`", "0")], alignments=("---", "---:")
    )
    assert tbl == ["", "| Rule | Turn |", "| --- | ---: |", "| `R1` | 0 |"]

    txt = render_audit_text_summary(
        "Demo Audit",
        cassette_path="demo.tape.json",
        passed=False,
        metrics=(("Ops", 2),),
        issues=[(0, "DM001", "error", "svc", "Bad config.")],
    )
    assert "Demo Audit [FAIL] (demo.tape.json)" in txt
    assert "- turn 0 [DM001/error] (svc): Bad config." in txt

    md = render_audit_markdown_summary(
        "Demo Safety Audit",
        cassette_path="demo.tape.json",
        passed=True,
        metrics=(("Ops", 1),),
        subject_header="Service",
        issues=[],
    )
    assert "## Demo Safety Audit" in md
    assert "- **Status**: **PASS**" in md

    fail_rep = _DummyReport(passed=False, items=3)
    out_file = tmp_path / "nested" / "report.json"
    rc_json = write_or_print_audit_output(
        fail_rep,
        as_json=True,
        output=out_file,
        render_markdown=lambda r: f"# {r.items}",
        render_text=lambda r: f"items={r.items}\n",
    )
    assert rc_json == 1
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"passed": False, "items": 3}

    out_txt = tmp_path / "nested" / "report.txt"
    rc_warn = execute_audit_cli(
        lambda: fail_rep,
        render_markdown=lambda r: f"# {r.items}",
        render_text=lambda r: f"items={r.items}\n",
        output=out_txt,
        warn_only=True,
    )
    assert rc_warn == 0
    assert out_txt.read_text(encoding="utf-8") == "items=3\n"

    capsys.readouterr()
    rc_md = execute_audit_cli(
        lambda: _DummyReport(passed=True, items=1),
        render_markdown=lambda r: f"## MD {r.items}",
        render_text=lambda r: f"TXT {r.items}",
        as_markdown=True,
    )
    assert rc_md == 0
    assert capsys.readouterr().out.strip() == "## MD 1"

    def _raise_val() -> _DummyReport:
        raise ValueError("bad flag")

    def _raise_tape() -> _DummyReport:
        raise TapeError("corrupt tape")

    assert (
        execute_audit_cli(_raise_val, render_markdown=lambda _: "", render_text=lambda _: "") == 1
    )
    assert "Error: bad flag" in capsys.readouterr().err
    assert (
        execute_audit_cli(_raise_tape, render_markdown=lambda _: "", render_text=lambda _: "") == 1
    )
    assert "Error: corrupt tape" in capsys.readouterr().err

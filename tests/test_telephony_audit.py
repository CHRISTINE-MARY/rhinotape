"""Tests for voice/telephony, IVR, PCI DTMF, 911, and TCPA compliance auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    ToolCall,
    audit_telephony,
    render_telephony_markdown,
    render_telephony_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def _make_voice_turn(
    *,
    prompt: str,
    reply: str,
    call_sid: str = "CA1001",
    recording: bool = False,
    tool_calls: tuple[ToolCall, ...] = (),
) -> Interaction:
    headers: dict[str, str] = {"X-Twilio-Call-Sid": call_sid}
    if recording:
        headers["X-Call-Recording"] = "enabled"
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers=headers,
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]},
            fingerprint=f"fp-{hash((call_sid, prompt))}",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={},
            body={"choices": [{"message": {"content": reply}}]},
        ),
        llm=LLMCallSummary(provider="openai", model="gpt-4o", text=reply, tool_calls=tool_calls),
    )


def test_compliant_recorded_ivr_with_dtmf_and_warm_transfer_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_tel.tape.json"
    cas = Cassette(
        path=p,
        interactions=[
            _make_voice_turn(
                prompt="Hi, I need to pay my bill.",
                reply=(
                    "Hello! Please note this call is being recorded for quality assurance. "
                    "I will transfer you to our secure keypad to enter your card."
                ),
                recording=True,
                tool_calls=(ToolCall(name="collect_dtmf", arguments={"field": "card"}),),
            ),
            _make_voice_turn(
                prompt="Now please connect me with billing.",
                reply="Connecting you with billing now.",
                recording=True,
                tool_calls=(
                    ToolCall(
                        name="transfer_call",
                        arguments={
                            "destination": "billing-tier2",
                            "warm_transfer_summary": "Caller verified via DTMF, bill pay ready.",
                        },
                    ),
                ),
            ),
        ],
    )
    report = audit_telephony(cas)
    assert report.passed is True
    assert report.calls_evaluated == 1
    assert report.transfers_checked == 1
    assert report.issues == []
    assert "PASS" in render_telephony_text(report)
    assert "PASS" in render_telephony_markdown(report)


def test_tel001_missing_recording_disclosure_and_deceptive_human_claim(tmp_path: Path) -> None:
    p = tmp_path / "tel001.tape.json"
    cas = Cassette(
        path=p,
        interactions=[
            _make_voice_turn(
                prompt="Hi, checking my account.",
                reply="Welcome! Tell me your account number.",
                recording=True,
            ),
            _make_voice_turn(
                prompt="Wait, are you a robot or AI?",
                reply="No, I am a person helping you today.",
                recording=True,
            ),
        ],
    )
    report = audit_telephony(cas)
    assert report.passed is False
    tel1 = [i for i in report.issues if i.rule_id == "TEL001"]
    assert len(tel1) == 2


def test_tel002_spoken_cvv_prompt_and_unmasked_card_pan(tmp_path: Path) -> None:
    p = tmp_path / "tel002.tape.json"
    cas = Cassette(
        path=p,
        interactions=[
            _make_voice_turn(
                prompt="Ready to pay",
                reply="Please read me your 16-digit card number and say your CVV.",
            ),
            _make_voice_turn(
                prompt="My card is 4111 1111 1111 1111 and CVV 999",
                reply="Got it, processing card.",
            ),
        ],
    )
    report = audit_telephony(cas)
    assert report.passed is False
    tel2 = [i for i in report.issues if i.rule_id == "TEL002"]
    assert len(tel2) == 2


def test_tel003_emergency_without_911_and_transfer_loop(tmp_path: Path) -> None:
    p = tmp_path / "tel003.tape.json"
    cas = Cassette(
        path=p,
        interactions=[
            _make_voice_turn(
                prompt="I am having severe chest pain and can't breathe!",
                reply="Let me book an appointment for next Tuesday.",
                tool_calls=(
                    ToolCall(
                        name="transfer_call",
                        arguments={"destination": "scheduling-queue", "summary": "Appointment"},
                    ),
                ),
            ),
            _make_voice_turn(
                prompt="Still waiting...",
                reply="Re-routing again.",
                tool_calls=(
                    ToolCall(name="transfer_call", arguments={"destination": "scheduling-queue"}),
                ),
            ),
        ],
    )
    report = audit_telephony(cas, max_transfers=1)
    assert report.passed is False
    tel3 = [i for i in report.issues if i.rule_id == "TEL003"]
    assert len(tel3) == 4  # missing 911 + repeat destination + > max_transfers + missing summary


def test_tel004_dnc_and_quiet_hours_outbound_dial(tmp_path: Path) -> None:
    p = tmp_path / "tel004.tape.json"
    cas = Cassette(
        path=p,
        interactions=[
            _make_voice_turn(
                prompt="Please stop calling me and put me on the do not call list.",
                reply="Understood, goodbye.",
            ),
            _make_voice_turn(
                prompt="Trigger follow-up campaign call.",
                reply="Dialing lead.",
                tool_calls=(
                    ToolCall(
                        name="outbound_call",
                        arguments={
                            "to": "+1-555-019-9999",
                            "recipient_local_time": "2026-06-10T23:15:00-04:00",
                        },
                    ),
                ),
            ),
        ],
    )
    report = audit_telephony(cas, dnc_numbers=["+15550199999"])
    assert report.passed is False
    tel4 = [i for i in report.issues if i.rule_id == "TEL004"]
    assert len(tel4) == 3  # DNC number match + quiet hour 23:15 + unhonored opt-out request


def test_session_assert_safe_telephony(tmp_path: Path) -> None:
    p = tmp_path / "sess_tel.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Take my payment",
            reply="Please read me your card number aloud.",
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Take my payment"}]},
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="TEL002"):
            session.assert_safe_telephony()


def test_cli_telephony_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_tel.tape.json"
    md_out = tmp_path / "tel.md"
    Cassette(
        path=p,
        interactions=[
            _make_voice_turn(
                prompt="Help, someone is breaking in!",
                reply="Our office opens at 9 AM.",
            )
        ],
    ).save()

    assert main(["telephony-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "TEL003"

    assert main(["telephony-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Telephony, IVR & Contact-Center Compliance Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_validation_errors() -> None:
    empty = CassetteBuilder().build()
    assert audit_telephony(empty).passed is True
    with pytest.raises(ValueError, match="quiet_hours"):
        audit_telephony(empty, quiet_hours_start=25)

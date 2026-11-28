"""Tests for outbound webhook, notification storm, HMAC signature, and delivery auditor."""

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
    audit_webhooks,
    render_webhook_markdown,
    render_webhook_text,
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


def _make_webhook_http(
    url: str,
    body: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
    status_code: int = 200,
) -> Interaction:
    req = RecordedRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/json", **(headers or {})},
        body=body,
        fingerprint=fingerprint_request("POST", url, body),
    )
    resp = RecordedResponse(
        status_code=status_code,
        headers={"content-type": "application/json"},
        body={"ok": status_code < 400},
    )
    return Interaction(request=req, response=resp, latency_ms=15.0)


def test_signed_https_webhook_with_replay_timestamp_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "whk_ok.tape.json",
        interactions=[
            _make_webhook_http(
                "https://hooks.acme.com/webhooks/events",
                {"event": "invoice.paid", "id": "evt_1"},
                headers={
                    "X-Hub-Signature-256": "sha256=deadbeef",
                    "X-Webhook-Timestamp": "1700000100",
                    "Idempotency-Key": "evt_1",
                },
            ),
            _make_webhook_http(
                "https://hooks.acme.com/webhooks/events",
                {"event": "invoice.paid", "id": "evt_1"},
                headers={
                    "X-Hub-Signature-256": "sha256=deadbeef",
                    "X-Webhook-Timestamp": "1700000100",
                    "Idempotency-Key": "evt_2",
                },
            ),
        ],
    )
    rep = audit_webhooks(cas)
    assert rep.passed is True
    assert rep.webhooks_checked == 2
    assert rep.issues == []


def test_whk001_unsigned_and_missing_replay_timestamp(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "whk001.tape.json",
        interactions=[
            _make_webhook_http("https://partner.io/webhooks/notify", {"msg": "hi"}),
            _make_webhook_http(
                "https://partner.io/webhooks/notify2",
                {"msg": "hi2"},
                headers={"X-Webhook-Signature": "sig-only"},
            ),
        ],
    )
    rep = audit_webhooks(cas, require_signature=True)
    assert rep.passed is False
    assert rep.unsigned_webhooks == 2
    assert all(i.rule_id == "WHK001" for i in rep.issues)

    assert audit_webhooks(cas, require_signature=False).passed is True


def test_whk002_capability_leak_cleartext_secret_and_mass_ping(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "whk002.tape.json",
        interactions=[
            _make_webhook_http(
                "http://partner.io/webhooks/ingest",
                {"token": "sk-proj-secret1234567890ab"},
                headers={"X-Webhook-Signature": "s", "X-Timestamp": "100"},
            ),
            CassetteBuilder()
            .add_openai_chat(
                "Notify slack",
                reply="Posted to https://hooks.slack.com/services/T000/B000/SECRETTOKEN",
                tool_calls=[
                    {
                        "name": "post_slack",
                        "arguments": {"channel": "#ops", "text": "<!everyone> deploy failed!"},
                    }
                ],
            )
            .build()
            .interactions[0],
        ],
    )
    rep = audit_webhooks(cas)
    assert rep.passed is False
    assert rep.leak_or_spam_issues == 4
    assert all(i.rule_id == "WHK002" for i in rep.issues)


def test_whk003_duplicate_notification_storm(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Alert ops",
            reply="Sent.",
            tool_calls=[
                {
                    "name": "post_slack",
                    "arguments": {"channel": "#alerts", "text": "CPU spike on db-1"},
                },
                {
                    "name": "post_slack",
                    "arguments": {"channel": "#alerts", "text": "CPU spike on db-1"},
                },
            ],
        )
        .build()
    )
    rep = audit_webhooks(cas)
    assert rep.passed is False
    assert rep.duplicate_storms == 1
    assert rep.issues[0].rule_id == "WHK003"


def test_whk004_false_delivery_claim_after_failed_webhook(tmp_path: Path) -> None:
    chat = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://api.openai.com/v1/chat/completions",
            headers={},
            body={"model": "gpt-4o", "messages": [{"role": "user", "content": "Did it send?"}]},
            fingerprint="fp-claim",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={},
            body={
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "The webhook was sent successfully to your endpoint.",
                        },
                    }
                ],
            },
        ),
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o",
            text="The webhook was sent successfully to your endpoint.",
        ),
    )
    cas = Cassette(
        path=tmp_path / "whk004.tape.json",
        interactions=[
            _make_webhook_http(
                "https://hooks.acme.com/webhooks/cb",
                {"id": 1},
                headers={"X-Webhook-Signature": "s", "X-Timestamp": "1"},
                status_code=502,
            ),
            chat,
        ],
    )
    rep = audit_webhooks(cas)
    assert rep.passed is False
    assert rep.false_delivery_claims == 1
    assert rep.issues[0].rule_id == "WHK004"


def test_directory_custom_tools_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "whk.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Ping",
            reply="Ok.",
            tool_calls=[{"name": "pager_emit", "arguments": {"text": "@everyone look!"}}],
        )
        .save(cas_path)
    )
    rep = audit_webhooks(tmp_path, webhook_tools=["pager_emit"])
    assert rep.passed is False
    assert "WHK002" in render_webhook_text(rep)
    assert "| `WHK002`" in render_webhook_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_webhooks(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="webhook_tools"):
        audit_webhooks(cas_path, webhook_tools=["  "])

    capsys.readouterr()
    assert cli_main(["webhook-audit", str(cas_path), "--allow-mass-ping"]) == 0


def test_cli_webhook_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_whk.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[_make_webhook_http("https://partner.io/webhook", {"k": 1})],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["webhook-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["unsigned_webhooks"] == 1

    out_md = tmp_path / "webhook.md"
    assert (
        cli_main(["webhook-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "| `WHK001`" in out_md.read_text(encoding="utf-8")


def test_capability_host_slack_webhook_without_hmac_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "slack_cap.tape.json",
        interactions=[
            _make_webhook_http(
                "https://hooks.slack.com/services/T1/B1/XYZ",
                {"text": "Build #42 finished cleanly."},
            )
        ],
    )
    rep = audit_webhooks(cas)
    assert rep.passed is True
    assert rep.unsigned_webhooks == 0


def test_tape_session_assert_safe_webhooks(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_whk.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_webhook_http("https://partner.io/webhook", {"event": "test"}),
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post("https://partner.io/webhook", json={"event": "test"})
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="WHK001"):
            session.assert_safe_webhooks()

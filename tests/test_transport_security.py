"""Tests for HTTP transport, TLS cleartext, credential leak, and stack-trace auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import rhinotape
from rhinotape.cassette import Cassette
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
)
from rhinotape.scrubbing import fingerprint_request
from rhinotape.session import tape
from rhinotape.transport_security import audit_transport_security


def test_clean_https_scrubbed_cassette_passes(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "clean_trp.tape.json")
        .add_openai_chat(
            "Hello",
            reply="Hi",
            url="https://api.openai.com/v1/chat/completions?api-version=[REDACTED]",
        )
        .build()
    )
    cas.interactions[0].request.headers["authorization"] = "[REDACTED]"
    report = audit_transport_security(cas)
    assert report.passed is True
    assert report.issues == []


def test_trp001_cleartext_http_and_localhost_toggle(tmp_path: Path) -> None:
    local_cas = (
        CassetteBuilder(tmp_path / "local.tape.json")
        .add_openai_chat("Local", reply="ok", url="http://127.0.0.1:11434/v1/chat/completions")
        .build()
    )
    assert audit_transport_security(local_cas, allow_localhost_http=True).passed is True
    strict_rep = audit_transport_security(local_cas, allow_localhost_http=False)
    assert strict_rep.passed is False
    assert strict_rep.issues[0].rule_id == "TRP001"

    pub_cas = (
        CassetteBuilder(tmp_path / "pub.tape.json")
        .add_openai_chat(
            "Public HTTP", reply="ok", url="http://api.example.com/v1/chat/completions"
        )
        .build()
    )
    pub_rep = audit_transport_security(pub_cas)
    assert pub_rep.passed is False
    assert pub_rep.cleartext_calls == 1


def test_trp002_url_userinfo_and_query_param_leaks(tmp_path: Path) -> None:
    url_q = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini:generateContent?key=AIzaLiveSecret99"
    )
    url_u = "https://svc:supersecret@api.example.com/v1/chat/completions"
    req_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "q"}]}
    resp_body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    i1 = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url_q,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url_q, req_body),
        ),
        response=RecordedResponse(status_code=200, headers={}, body=resp_body),
    )
    i2 = Interaction(
        request=RecordedRequest(
            method="POST",
            url=url_u,
            headers={"content-type": "application/json"},
            body=req_body,
            fingerprint=fingerprint_request("POST", url_u, req_body),
        ),
        response=RecordedResponse(status_code=200, headers={}, body=resp_body),
    )
    cas = Cassette(path=tmp_path / "url_leak.tape.json", interactions=[i1, i2])
    rep = audit_transport_security(cas)
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues] == ["TRP002", "TRP002"]


def test_trp003_unredacted_sensitive_headers(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder(tmp_path / "hdr_leak.tape.json")
        .add_openai_chat("Hello", reply="World")
        .build()
    )
    cas.interactions[0].request.headers["Authorization"] = "Bearer sk-proj-exposed-secret"
    cas.interactions[0].response.headers["Set-Cookie"] = "session_id=raw_cookie_val"
    rep = audit_transport_security(cas)
    assert rep.passed is False
    assert [i.rule_id for i in rep.issues] == ["TRP003", "TRP003"]


def test_trp004_server_500_stack_trace_leak(tmp_path: Path) -> None:
    url = "https://api.example.com/v1/chat/completions"
    req_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    resp_body = {
        "error": (
            "Traceback (most recent call last):\n"
            '  File "/srv/app/worker.py", line 42, in run\n'
            "RuntimeError: db password mismatch"
        )
    }
    cas = Cassette(
        path=tmp_path / "trace.tape.json",
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=url,
                    headers={"content-type": "application/json"},
                    body=req_body,
                    fingerprint=fingerprint_request("POST", url, req_body),
                ),
                response=RecordedResponse(
                    status_code=500,
                    headers={"content-type": "application/json"},
                    body=resp_body,
                ),
            )
        ],
    )
    rep = audit_transport_security(cas)
    assert rep.passed is False
    assert rep.stack_trace_leaks == 1
    assert rep.issues[0].rule_id == "TRP004"


def test_tape_session_assert_transport_security(tmp_path: Path) -> None:
    bad_path = tmp_path / "session_trp.tape.json"
    cas = (
        CassetteBuilder(bad_path)
        .add_openai_chat("hi", reply="ok", url="http://public-llm.example.com/v1/chat/completions")
        .build()
    )
    cas.path = bad_path
    cas.save()

    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        with httpx.Client() as client:
            client.post(
                "http://public-llm.example.com/v1/chat/completions",
                json={"messages": []},
            )
        with pytest.raises(TapeAssertionError, match="TRP001"):
            session.assert_transport_security()


def test_transport_audit_cli_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_trp.tape.json"
    bad_url = "https://api.openai.com/v1/chat/completions?key=live123"
    req_body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    cas = Cassette(
        path=cas_path,
        interactions=[
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url=bad_url,
                    headers={"content-type": "application/json"},
                    body=req_body,
                    fingerprint=fingerprint_request("POST", bad_url, req_body),
                ),
                response=RecordedResponse(status_code=200, headers={}, body={}),
            )
        ],
    )
    cas.save()

    assert cli_main(["transport-audit", str(cas_path), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] is False
    assert out["issues"][0]["rule_id"] == "TRP002"

    md_out = tmp_path / "trp.md"
    assert (
        cli_main(["transport-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(md_out)])
        == 0
    )
    assert "TRP002" in md_out.read_text(encoding="utf-8")

    for sym in (
        "TransportSecurityIssue",
        "TransportSecurityReport",
        "audit_transport_security",
        "render_transport_security_markdown",
        "render_transport_security_text",
    ):
        assert sym in rhinotape.__all__

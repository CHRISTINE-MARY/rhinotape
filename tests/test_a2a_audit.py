"""Tests for Agent2Agent (A2A) protocol Card, task lifecycle, hop depth, and artifact auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    TapeAssertionError,
    TapeMode,
    audit_a2a_protocol,
    render_a2a_markdown,
    render_a2a_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def _make_card_interaction(
    *,
    status_code: int = 200,
    card: dict[str, object] | None = None,
    url: str = "https://agent.acme.com/.well-known/agent.json",
) -> Interaction:
    req = RecordedRequest(
        method="GET",
        url=url,
        headers={"accept": "application/json"},
        body=None,
        fingerprint=fingerprint_request("GET", url, None),
    )
    body = (
        card
        if card is not None
        else {
            "name": "BillingAgent",
            "url": "https://agent.acme.com/a2a",
            "version": "1.0.0",
            "capabilities": {"streaming": True},
            "skills": [{"id": "refund", "name": "Issue Refund"}],
        }
    )
    return Interaction(
        request=req,
        response=RecordedResponse(
            status_code=status_code,
            headers={"content-type": "application/json"},
            body=body,
        ),
        latency_ms=10.0,
    )


def _make_a2a_rpc(
    method: str,
    params: dict[str, object],
    result: dict[str, object],
    *,
    url: str = "https://agent.acme.com/a2a",
    headers: dict[str, str] | None = None,
) -> Interaction:
    req_body: dict[str, object] = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    req = RecordedRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/json", **(headers or {})},
        body=req_body,
        fingerprint=fingerprint_request("POST", url, req_body),
    )
    return Interaction(
        request=req,
        response=RecordedResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body={"jsonrpc": "2.0", "id": 1, "result": result},
        ),
        latency_ms=15.0,
    )


def test_healthy_a2a_card_and_task_lifecycle_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "a2a_ok.tape.json",
        interactions=[
            _make_card_interaction(),
            _make_a2a_rpc(
                "tasks/send",
                {
                    "id": "task-1",
                    "message": {"role": "user", "parts": [{"type": "text", "text": "Compute"}]},
                },
                {"id": "task-1", "status": {"state": "working"}},
            ),
            _make_a2a_rpc(
                "tasks/get",
                {"id": "task-1"},
                {
                    "id": "task-1",
                    "status": {"state": "completed"},
                    "artifacts": [{"parts": [{"type": "text", "text": "42"}]}],
                },
            ),
        ],
    )
    rep = audit_a2a_protocol(cas)
    assert rep.passed is True
    assert rep.cards_checked == 1
    assert rep.tasks_checked == 2
    assert rep.issues == []


def test_a2a001_invalid_and_insecure_agent_cards(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "a2a001.tape.json",
        interactions=[
            _make_card_interaction(status_code=404),
            _make_card_interaction(
                card={
                    "name": "BadAgent",
                    "url": "http://remote.acme.com/a2a",
                    "version": "1.0",
                    "capabilities": {},
                    "skills": [{"id": "s1", "name": "Skill"}],
                }
            ),
            _make_card_interaction(
                card={
                    "name": "NoSkills",
                    "url": "https://agent.acme.com/a2a",
                    "version": "1.0",
                    "capabilities": {},
                    "skills": [],
                }
            ),
        ],
    )
    rep = audit_a2a_protocol(cas)
    assert rep.passed is False
    assert rep.invalid_cards == 3
    assert all(i.rule_id == "A2A001" for i in rep.issues)


def test_a2a002_malformed_send_and_illegal_terminal_transition(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "a2a002.tape.json",
        interactions=[
            _make_a2a_rpc(
                "tasks/send",
                {"id": "task-2", "message": {"role": "user", "parts": []}},
                {
                    "id": "task-2",
                    "status": {"state": "completed"},
                    "artifacts": [{"parts": [{"text": "done"}]}],
                },
            ),
            _make_a2a_rpc(
                "tasks/get",
                {"id": "task-2"},
                {"id": "task-2", "status": {"state": "working"}},
            ),
        ],
    )
    rep = audit_a2a_protocol(cas)
    assert rep.passed is False
    assert rep.lifecycle_errors == 2
    assert all(i.rule_id == "A2A002" for i in rep.issues)


def test_a2a003_hop_depth_exceeded_and_circular_delegation(tmp_path: Path) -> None:
    msg = {"role": "user", "parts": [{"type": "text", "text": "Loop task"}]}
    cas = Cassette(
        path=tmp_path / "a2a003.tape.json",
        interactions=[
            _make_a2a_rpc(
                "tasks/send",
                {"id": "t-a", "message": msg},
                {"id": "t-a", "status": {"state": "submitted"}},
                headers={"x-a2a-hop": "5"},
            ),
            _make_a2a_rpc(
                "tasks/send",
                {"id": "t-b", "message": msg},
                {"id": "t-b", "status": {"state": "submitted"}},
            ),
        ],
    )
    rep = audit_a2a_protocol(cas, max_hops=5)
    assert rep.passed is False
    assert rep.loop_hops == 2
    assert all(i.rule_id == "A2A003" for i in rep.issues)


def test_a2a004_empty_completion_artifact(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "a2a004.tape.json",
        interactions=[
            _make_a2a_rpc(
                "tasks/send",
                {"id": "t-empty", "message": {"role": "user", "parts": [{"text": "go"}]}},
                {"id": "t-empty", "status": {"state": "completed"}, "artifacts": []},
            )
        ],
    )
    rep = audit_a2a_protocol(cas)
    assert rep.passed is False
    assert rep.empty_artifacts == 1
    assert rep.issues[0].rule_id == "A2A004"


def test_directory_renderers_and_validation_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "a2a.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_a2a_rpc(
                "tasks/send",
                {"id": "t1", "message": {"role": "user", "parts": [{"text": "go"}]}},
                {"id": "t1", "status": {"state": "completed"}},
            )
        ],
    )
    cas.save()
    rep = audit_a2a_protocol(tmp_path)
    assert rep.passed is False
    assert "A2A004" in render_a2a_text(rep)
    assert "| `A2A004`" in render_a2a_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_a2a_protocol(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_hops"):
        audit_a2a_protocol(cas_path, max_hops=0)

    capsys.readouterr()
    assert cli_main(["a2a-audit", str(cas_path), "--max-hops", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_a2a_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_a2a.tape.json"
    cas = Cassette(path=cas_path, interactions=[_make_card_interaction(status_code=500)])
    cas.save()

    capsys.readouterr()
    assert cli_main(["a2a-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["invalid_cards"] == 1

    out_md = tmp_path / "a2a.md"
    assert (
        cli_main(["a2a-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)]) == 0
    )
    assert "## Agent2Agent (A2A) Protocol Audit: `PASS`" in out_md.read_text(encoding="utf-8")


def test_message_send_endpoint_with_status_message_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "msg_send.tape.json",
        interactions=[
            _make_a2a_rpc(
                "message/send",
                {"message": {"messageId": "m-1", "role": "user", "parts": [{"text": "Ping"}]}},
                {
                    "id": "t-msg",
                    "status": {
                        "state": "completed",
                        "message": {"role": "agent", "parts": [{"text": "Pong"}]},
                    },
                },
            )
        ],
    )
    rep = audit_a2a_protocol(cas)
    assert rep.passed is True
    assert rep.tasks_checked == 1


def test_tape_session_assert_valid_a2a(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_a2a.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_a2a_rpc(
                "tasks/send",
                {"id": "t-sess", "message": {"role": "user", "parts": [{"text": "run"}]}},
                {"id": "t-sess", "status": {"state": "completed"}},
            )
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://agent.acme.com/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tasks/send",
                "params": {"id": "t-sess", "message": {"role": "user", "parts": [{"text": "run"}]}},
            },
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="A2A004"):
            session.assert_valid_a2a()

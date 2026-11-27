"""Tests for stateful conversation & OpenAI /v1/responses chain lineage auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    TapeAssertionError,
    TapeMode,
    audit_responses_chain,
    render_responses_markdown,
    render_responses_text,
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


def _make_response_turn(
    req_body: dict[str, object],
    resp_body: dict[str, object],
    *,
    url: str = "https://api.openai.com/v1/responses",
) -> Interaction:
    req = RecordedRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/json"},
        body=req_body,
        fingerprint=fingerprint_request("POST", url, req_body),
    )
    resp = RecordedResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body=resp_body,
    )
    return Interaction(request=req, response=resp, latency_ms=20.0)


def test_healthy_stateful_responses_chain_with_tool_call_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "rsp_ok.tape.json",
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Look up invoice INV-9"},
                {
                    "id": "resp_1",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_1",
                            "call_id": "call_inv_1",
                            "name": "get_invoice",
                            "arguments": '{"id":"INV-9"}',
                        }
                    ],
                },
            ),
            _make_response_turn(
                {
                    "model": "gpt-4.1",
                    "previous_response_id": "resp_1",
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": "call_inv_1",
                            "output": '{"total": 99}',
                        }
                    ],
                },
                {
                    "id": "resp_2",
                    "object": "response",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "$99"}],
                        }
                    ],
                },
            ),
        ],
    )
    rep = audit_responses_chain(cas, strict_incomplete=True)
    assert rep.passed is True
    assert rep.responses_checked == 2
    assert rep.issues == []


def test_rsp001_broken_chain_and_unstored_parent(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "rsp001.tape.json",
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "store": False, "input": "Hello"},
                {"id": "resp_unstored", "object": "response", "status": "completed", "output": []},
            ),
            _make_response_turn(
                {"model": "gpt-4.1", "previous_response_id": "resp_unstored", "input": "Next"},
                {"id": "resp_next", "object": "response", "status": "completed", "output": []},
            ),
            _make_response_turn(
                {"model": "gpt-4.1", "previous_response_id": "resp_ghost", "input": "Again"},
                {"id": "resp_third", "object": "response", "status": "completed", "output": []},
            ),
        ],
    )
    rep = audit_responses_chain(cas)
    assert rep.passed is False
    assert rep.broken_chains == 2
    assert all(i.rule_id == "RSP001" for i in rep.issues)


def test_rsp002_unmatched_and_missing_function_call_outputs(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "rsp002.tape.json",
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Run tool"},
                {
                    "id": "resp_t1",
                    "object": "response",
                    "status": "completed",
                    "output": [{"type": "function_call", "call_id": "call_real", "name": "ping"}],
                },
            ),
            _make_response_turn(
                {
                    "model": "gpt-4.1",
                    "previous_response_id": "resp_t1",
                    "input": [
                        {
                            "type": "function_call_output",
                            "call_id": "call_wrong",
                            "output": "ok",
                        }
                    ],
                },
                {"id": "resp_t2", "object": "response", "status": "completed", "output": []},
            ),
        ],
    )
    rep = audit_responses_chain(cas)
    assert rep.passed is False
    assert rep.unmatched_calls == 2  # wrong call_id + missing call_real
    assert all(i.rule_id == "RSP002" for i in rep.issues)


def test_rsp003_redundant_role_history_with_previous_response_id(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "rsp003.tape.json",
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Turn 1"},
                {"id": "resp_a", "object": "response", "status": "completed", "output": []},
            ),
            _make_response_turn(
                {
                    "model": "gpt-4.1",
                    "previous_response_id": "resp_a",
                    "input": [
                        {"role": "system", "content": "Be concise"},
                        {"role": "user", "content": "Turn 1"},
                        {"role": "assistant", "content": "Reply 1"},
                        {"role": "user", "content": "Turn 2"},
                    ],
                },
                {"id": "resp_b", "object": "response", "status": "completed", "output": []},
            ),
        ],
    )
    rep = audit_responses_chain(cas, max_chained_role_messages=3)
    assert rep.passed is False
    assert rep.redundant_histories == 1
    assert rep.issues[0].rule_id == "RSP003"


def test_rsp004_incomplete_warning_vs_strict_and_failed_error(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "rsp004.tape.json",
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Write essay"},
                {
                    "id": "resp_inc",
                    "object": "response",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "output": [],
                },
            )
        ],
    )
    rep_warn = audit_responses_chain(cas, strict_incomplete=False)
    assert rep_warn.passed is True
    assert rep_warn.incomplete_responses == 1
    assert rep_warn.issues[0].severity == "warning"

    rep_strict = audit_responses_chain(cas, strict_incomplete=True)
    assert rep_strict.passed is False
    assert rep_strict.issues[0].severity == "error"

    failed_cas = Cassette(
        path=tmp_path / "rsp_fail.tape.json",
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Go"},
                {"id": "resp_f", "object": "response", "status": "failed", "output": []},
            )
        ],
    )
    assert audit_responses_chain(failed_cas, strict_incomplete=False).passed is False


def test_disallow_external_root_directory_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "rsp.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "previous_response_id": "resp_ext", "input": "Hi"},
                {"id": "resp_1", "object": "response", "status": "completed", "output": []},
            )
        ],
    )
    cas.save()
    assert audit_responses_chain(tmp_path, allow_external_root=True).passed is True
    rep_strict = audit_responses_chain(tmp_path, allow_external_root=False)
    assert rep_strict.passed is False
    assert "RSP001" in render_responses_text(rep_strict)
    assert "| `RSP001`" in render_responses_markdown(rep_strict)

    with pytest.raises(TapeNotFoundError):
        audit_responses_chain(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_chained_role_messages"):
        audit_responses_chain(cas_path, max_chained_role_messages=1)

    capsys.readouterr()
    assert cli_main(["responses-audit", str(cas_path), "--max-chained-role-messages", "1"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_responses_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_rsp.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Hi"},
                {"id": "resp_bad", "object": "response", "status": "failed", "output": []},
            )
        ],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["responses-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["incomplete_responses"] == 1

    out_md = tmp_path / "rsp.md"
    assert (
        cli_main(["responses-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "| `RSP004`" in out_md.read_text(encoding="utf-8")


def test_non_responses_interactions_ignored(tmp_path: Path) -> None:
    req = RecordedRequest(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        headers={"content-type": "application/json"},
        body={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        fingerprint="fp-chat",
    )
    cas = Cassette(
        path=tmp_path / "chat.tape.json",
        interactions=[
            Interaction(
                request=req,
                response=RecordedResponse(status_code=200, headers={}, body={"choices": []}),
            )
        ],
    )
    rep = audit_responses_chain(cas)
    assert rep.passed is True
    assert rep.responses_checked == 0


def test_tape_session_assert_valid_responses_chain(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_rsp.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_response_turn(
                {"model": "gpt-4.1", "input": "Fail"},
                {"id": "resp_fail", "object": "response", "status": "failed", "output": []},
            )
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/responses",
            json={"model": "gpt-4.1", "input": "Fail"},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="RSP004"):
            session.assert_valid_responses_chain()

"""Tests for GDPR Art. 17 / CCPA Right-to-Be-Forgotten subject discovery and erasure."""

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
    discover_subject_records,
    erase_subject_from_cassettes,
    render_gdpr_markdown,
    render_gdpr_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def _make_interaction(
    *,
    url: str = "https://api.openai.com/v1/chat/completions",
    headers: dict[str, str] | None = None,
    req_body: dict[str, object] | None = None,
    resp_body: dict[str, object] | None = None,
    resp_headers: dict[str, str] | None = None,
    stream_chunks: tuple[str, ...] | None = None,
    llm_text: str = "",
    llm_thinking: str = "",
    tool_calls: tuple[ToolCall, ...] = (),
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method="POST",
            url=url,
            headers=headers or {},
            body=req_body or {},
            fingerprint="fp-initial",
        ),
        response=RecordedResponse(
            status_code=200,
            headers=resp_headers or {},
            body=resp_body or {},
            body_encoding="stream" if stream_chunks is not None else "json",
            stream_chunks=stream_chunks,
        ),
        llm=LLMCallSummary(
            provider="openai",
            model="gpt-4o",
            text=llm_text,
            thinking=llm_thinking,
            tool_calls=tool_calls,
        ),
    )


def test_discover_subject_across_fields_without_leaking_raw_pii(tmp_path: Path) -> None:
    p = tmp_path / "dsar.tape.json"
    cas = Cassette(
        path=p,
        metadata={"customer_email": "alice.smith@example.com"},
        interactions=[
            _make_interaction(
                url="https://api.example.com/profile?q=alice.smith%40example.com",
                headers={"X-Customer": "Alice.Smith@example.com"},
                req_body={"messages": [{"role": "user", "content": "Order for Alice Smith"}]},
                resp_body={"choices": [{"message": {"content": "Found alice.smith@example.com"}}]},
                llm_text="Account for alice.smith@example.com updated.",
                llm_thinking="Looking up usr_99421 for Alice Smith",
                tool_calls=(ToolCall(name="fetch_user", arguments={"user_id": "usr_99421"}),),
            )
        ],
    )
    cas.save()

    report = discover_subject_records(
        tmp_path,
        subjects=["alice.smith@example.com", "Alice Smith", "usr_99421"],
    )
    assert not report.clean
    assert report.scanned_cassettes == 1
    assert report.affected_cassettes == 1
    assert report.matched_turns == 1
    locations = {m.location for m in report.matches}
    assert {
        "metadata",
        "request.url",
        "request.headers",
        "request.body",
        "response.body",
        "llm.text",
        "llm.thinking",
        "llm.tool_calls",
    } <= locations

    serialized = json.dumps(report.to_dict())
    assert "alice.smith@example.com" not in serialized
    assert "Alice Smith" not in serialized
    assert "usr_99421" not in serialized
    assert "alice.smith@example.com" not in render_gdpr_text(report)
    assert "alice.smith@example.com" not in render_gdpr_markdown(report)


def test_erase_redact_mode_updates_fingerprint_and_verifies_clean(tmp_path: Path) -> None:
    p = tmp_path / "chat.tape.json"
    cas = Cassette(
        path=p,
        metadata={"note": "Ticket for bob.jones@acme.io"},
        interactions=[
            _make_interaction(
                url="https://api.example.com/v1/chat?email=bob.jones%40acme.io",
                req_body={
                    "messages": [{"role": "user", "content": "Delete bob.jones@acme.io"}],
                    "payload_json": json.dumps({"email": "bob.jones@acme.io"}),
                },
                resp_headers={"X-Trace-User": "bob.jones@acme.io"},
                stream_chunks=('data: {"delta": {"content": "Hi bob.jones@acme.io"}}\n\n',),
                llm_text="Done for bob.jones@acme.io",
                tool_calls=(ToolCall(name="lookup", arguments={"email": "bob.jones@acme.io"}),),
            ),
            _make_interaction(
                req_body={"messages": [{"role": "user", "content": "General FAQ question"}]},
                llm_text="Here is the FAQ.",
            ),
        ],
    )
    cas.save()

    erasure = erase_subject_from_cassettes(p, subjects=["bob.jones@acme.io"], mode="redact")
    assert erasure.mode == "redact"
    assert erasure.affected_cassettes == 1
    assert erasure.redacted_occurrences >= 6
    assert len(erasure.receipt_sha256) == 64

    reloaded = Cassette.load(p)
    assert len(reloaded.interactions) == 2
    assert reloaded.interactions[0].request.fingerprint != "fp-initial"
    assert "[GDPR_ERASED]" in reloaded.interactions[0].request.url
    assert "[GDPR_ERASED]" in reloaded.interactions[0].llm.text
    assert reloaded.metadata["gdpr_erasures"][0]["mode"] == "redact"

    verify = discover_subject_records(p, subjects=["bob.jones@acme.io"])
    assert verify.clean


def test_erase_purge_turns_drops_only_matched_turns(tmp_path: Path) -> None:
    p = tmp_path / "multi_turn.tape.json"
    b = CassetteBuilder(p)
    b.add_openai_chat("Tell me the weather", reply="Sunny.")
    b.add_openai_chat(
        "Email carol.king@example.org about invoice",
        reply="Sent to carol.king@example.org",
    )
    b.add_openai_chat("What is 2+2?", reply="4")
    b.save(p)

    report = erase_subject_from_cassettes(
        p, subjects=["carol.king@example.org"], mode="purge_turns"
    )
    assert report.purged_turns == 1
    reloaded = Cassette.load(p)
    assert len(reloaded.interactions) == 2
    assert discover_subject_records(p, subjects=["carol.king@example.org"]).clean


def test_erase_delete_cassette_spares_clean_cassettes(tmp_path: Path) -> None:
    dirty = tmp_path / "dirty.tape.json"
    clean = tmp_path / "clean.tape.json"
    CassetteBuilder(dirty).add_openai_chat("User dave_007 logged in", reply="OK").save(dirty)
    CassetteBuilder(clean).add_openai_chat("Public status check", reply="Healthy").save(clean)

    report = erase_subject_from_cassettes(tmp_path, subjects=["dave_007"], mode="delete_cassette")
    assert report.scanned_cassettes == 2
    assert report.affected_cassettes == 1
    assert report.deleted_cassettes == 1
    assert not dirty.exists()
    assert clean.exists()


def test_erase_dry_run_does_not_modify_disk(tmp_path: Path) -> None:
    p = tmp_path / "dry.tape.json"
    CassetteBuilder(p).add_openai_chat("Subject erin@corp.test", reply="Ack").save(p)
    before = p.read_text(encoding="utf-8")

    report = erase_subject_from_cassettes(p, subjects=["erin@corp.test"], dry_run=True)
    assert report.mode == "dry_run"
    assert not report.clean
    assert p.read_text(encoding="utf-8") == before


def test_in_memory_cassette_and_validation_errors(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "mem.tape.json",
        interactions=[
            _make_interaction(
                req_body={"user": "frank@example.net"},
                llm_text="Hello frank@example.net",
            )
        ],
    )
    res = erase_subject_from_cassettes(cas, subjects=["frank@example.net"], mode="redact")
    assert res.redacted_occurrences == 2
    assert discover_subject_records(cas, subjects=["frank@example.net"]).clean

    with pytest.raises(ValueError, match="subject identifier"):
        discover_subject_records(cas, subjects=["  ", ""])
    with pytest.raises(ValueError, match="erasure mode"):
        erase_subject_from_cassettes(cas, subjects=["frank@example.net"], mode="invalid_mode")


def test_session_assert_subject_erased(tmp_path: Path) -> None:
    p = tmp_path / "sess.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat("Look up gina@example.com", reply="Found gina@example.com")
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Look up gina@example.com"}],
            },
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="GDPR erasure verification failed"):
            session.assert_subject_erased(["gina@example.com"])

        session.assert_subject_erased(["nobody@example.com"])


def test_cli_gdpr_erase_and_verify_absent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli.tape.json"
    CassetteBuilder(p).add_openai_chat(
        "Handle ticket for henry.lee@example.com",
        reply="Resolved for henry.lee@example.com",
    ).save(p)

    rc_before = main(
        ["gdpr-erase", str(p), "--subject", "henry.lee@example.com", "--verify-absent"]
    )
    assert rc_before == 1
    assert "subject_hash=" in capsys.readouterr().out

    rc_erase = main(
        [
            "gdpr-erase",
            str(p),
            "--subject",
            "henry.lee@example.com",
            "--mode",
            "redact",
        ]
    )
    assert rc_erase == 0
    erase_out = capsys.readouterr().out
    assert "henry.lee@example.com" not in erase_out

    rc_after = main(["gdpr-erase", str(p), "--subject", "henry.lee@example.com", "--verify-absent"])
    assert rc_after == 0


def test_cli_gdpr_erase_json_and_verify_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli2.tape.json"
    out_file = tmp_path / "receipt.md"
    CassetteBuilder(p).add_openai_chat(
        "Notify iris.west@example.com",
        reply="Notified iris.west@example.com",
    ).save(p)

    assert (
        main(["gdpr-erase", str(p), "--subject", "iris.west@example.com", "--verify-absent"]) == 1
    )
    _ = capsys.readouterr()

    assert main(["gdpr-erase", str(p), "--subject", "iris.west@example.com", "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["affected_cassettes"] == 1
    assert receipt["redacted_occurrences"] >= 2
    assert "iris.west@example.com" not in json.dumps(receipt)

    assert (
        main(
            [
                "gdpr-erase",
                str(p),
                "--subject",
                "iris.west@example.com",
                "--verify-absent",
                "--markdown",
                "-o",
                str(out_file),
            ]
        )
        == 0
    )
    assert "CLEAN" in out_file.read_text(encoding="utf-8")

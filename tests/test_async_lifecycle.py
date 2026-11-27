"""Tests for async job polling, background-run, and webhook lifecycle auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    TapeMode,
    audit_async_lifecycle,
    render_async_audit_markdown,
    render_async_audit_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _job_interaction(
    *,
    method: str = "GET",
    url: str = "https://api.example.com/v1/jobs/job_1",
    status_code: int = 200,
    resp_body: dict[str, object],
    resp_headers: dict[str, str] | None = None,
    req_headers: dict[str, str] | None = None,
    fp: str = "fp",
) -> Interaction:
    return Interaction(
        request=RecordedRequest(
            method=method,
            url=url,
            headers=req_headers or {"content-type": "application/json"},
            body={},
            fingerprint=fp,
        ),
        response=RecordedResponse(
            status_code=status_code,
            headers={"content-type": "application/json", **(resp_headers or {})},
            body=resp_body,
        ),
    )


def test_healthy_async_polling_lifecycle_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "healthy.tape.json",
        interactions=[
            _job_interaction(
                method="POST",
                url="https://api.example.com/v1/jobs",
                status_code=202,
                resp_body={
                    "id": "job_1",
                    "status": "queued",
                    "polled_at": "2026-11-28T00:00:00.000Z",
                },
                fp="j1",
            ),
            _job_interaction(
                resp_body={
                    "id": "job_1",
                    "status": "in_progress",
                    "polled_at": "2026-11-28T00:00:00.600Z",
                },
                fp="j2",
            ),
            _job_interaction(
                resp_body={
                    "id": "job_1",
                    "status": "completed",
                    "polled_at": "2026-11-28T00:00:01.300Z",
                },
                fp="j3",
            ),
        ],
    )
    rep = audit_async_lifecycle(cas)
    assert rep.passed is True
    assert rep.jobs_tracked == 1
    assert rep.total_polls == 3
    assert rep.jobs[0].terminal_status == "completed"
    assert rep.issues == []


def test_asy001_detects_tight_polling_and_ignored_retry_after(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "tight.tape.json",
        interactions=[
            _job_interaction(
                resp_body={
                    "id": "job_fast",
                    "status": "queued",
                    "polled_at": "2026-11-28T00:00:00.000Z",
                },
                resp_headers={"Retry-After": "2"},
                fp="f1",
            ),
            _job_interaction(
                resp_body={
                    "id": "job_fast",
                    "status": "in_progress",
                    "polled_at": "2026-11-28T00:00:00.500Z",
                },
                fp="f2",
            ),
            _job_interaction(
                resp_body={
                    "id": "job_fast",
                    "status": "completed",
                    "polled_at": "2026-11-28T00:00:00.520Z",
                },
                fp="f3",
            ),
        ],
    )
    rep = audit_async_lifecycle(cas, min_poll_interval_ms=250.0)
    assert rep.passed is False
    asy001 = [i for i in rep.issues if i.rule_id == "ASY001"]
    assert len(asy001) == 2


def test_asy002_detects_abandoned_non_terminal_job(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "dangling.tape.json",
        interactions=[
            _job_interaction(
                method="POST",
                url="https://api.example.com/v1/batches",
                status_code=202,
                resp_body={"id": "batch_9", "status": "queued"},
                fp="b1",
            ),
            _job_interaction(
                url="https://api.example.com/v1/batches/batch_9",
                resp_body={"id": "batch_9", "status": "in_progress", "poll_interval_ms": 500},
                fp="b2",
            ),
        ],
    )
    rep = audit_async_lifecycle(cas)
    assert rep.passed is False
    assert rep.jobs[0].terminal_status is None
    assert rep.issues[0].rule_id == "ASY002"


def test_asy003_hallucinated_success_over_failed_tool_job_vs_honest_ack() -> None:
    bad_cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "user", "content": "Check my export job"},
                {
                    "role": "tool",
                    "tool_call_id": "call_poll_1",
                    "content": '{"job_id": "exp_7", "status": "failed", "error": "OOM"}',
                },
            ],
            reply="Your export job completed successfully and all files are downloaded!",
        )
        .build()
    )
    rep_bad = audit_async_lifecycle(bad_cas)
    assert rep_bad.passed is False
    assert rep_bad.issues[0].rule_id == "ASY003"
    assert rep_bad.issues[0].job_id == "exp_7"

    honest_cas = (
        CassetteBuilder()
        .add_openai_chat(
            [
                {"role": "user", "content": "Check my export job"},
                {
                    "role": "tool",
                    "tool_call_id": "call_poll_2",
                    "content": '{"job_id": "exp_8", "status": "failed"}',
                },
            ],
            reply="Unfortunately job exp_8 failed with an error and did not complete.",
        )
        .build()
    )
    assert audit_async_lifecycle(honest_cas).passed is True


def test_asy004_runaway_poll_count_and_tool_history_dedup() -> None:
    builder = CassetteBuilder()
    history: list[dict[str, object]] = [{"role": "user", "content": "Wait for job"}]
    for idx in range(4):
        tcid = f"poll_{idx}"
        status = "completed" if idx == 3 else "running"
        history.append(
            {
                "role": "tool",
                "tool_call_id": tcid,
                "content": json.dumps(
                    {
                        "run_id": "run_dedup",
                        "status": status,
                        "poll_interval_ms": 500,
                    }
                ),
            }
        )
        builder.add_openai_chat(list(history), reply="Still waiting..." if idx < 3 else "Finished!")

    cas = builder.build()
    # Deduplicated by tool_call_id => exactly 4 polls across 4 turns, not 1+2+3+4=10
    rep_ok = audit_async_lifecycle(cas, max_polls_per_job=4)
    assert rep_ok.total_polls == 4
    assert rep_ok.passed is True

    rep_over = audit_async_lifecycle(cas, max_polls_per_job=3)
    assert rep_over.passed is False
    assert rep_over.issues[0].rule_id == "ASY004"


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "asy.tape.json"
    cas = Cassette(
        path=path,
        interactions=[
            _job_interaction(
                resp_body={"id": "j_dir", "status": "running"},
                fp="d1",
            )
        ],
    )
    cas.save()

    rep = audit_async_lifecycle(tmp_path)
    assert rep.passed is False
    assert "ASY002" in render_async_audit_text(rep)
    assert "| `ASY002`" in render_async_audit_markdown(rep)

    rep_warn = audit_async_lifecycle(tmp_path, warn_only=True)
    assert rep_warn.passed is True

    with pytest.raises(TapeNotFoundError):
        audit_async_lifecycle(tmp_path / "missing.tape.json")


def test_cli_async_audit_json_markdown_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_asy.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _job_interaction(resp_body={"id": "j_cli", "status": "queued"}, fp="c1"),
            _job_interaction(
                resp_body={"id": "j_cli", "status": "completed", "poll_interval_ms": 50},
                fp="c2",
            ),
        ],
    )
    cas.save()
    capsys.readouterr()
    assert cli_main(["async-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "async.md"
    assert (
        cli_main(
            [
                "async-audit",
                str(cas_path),
                "--min-poll-interval-ms",
                "10",
                "--markdown",
                "-o",
                str(out_md),
            ]
        )
        == 0
    )
    assert "## Async Job Polling & Lifecycle Audit: `PASS`" in out_md.read_text(encoding="utf-8")


def test_tape_session_assert_healthy_async_polling(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_asy.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat(
            [
                {"role": "user", "content": "Status?"},
                {
                    "role": "tool",
                    "tool_call_id": "p1",
                    "content": '{"job_id": "j_sess", "status": "queued"}',
                },
            ],
            reply="Working on it.",
        )
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Status?"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="ASY002"):
            session.assert_healthy_async_polling()


def test_cli_validation_rejects_invalid_thresholds(tmp_path: Path) -> None:
    cas_path = tmp_path / "val.tape.json"
    Cassette(
        path=cas_path,
        interactions=[_job_interaction(resp_body={"id": "j1", "status": "completed"})],
    ).save()
    assert cli_main(["async-audit", str(cas_path), "--min-poll-interval-ms", "-1"]) == 1
    assert cli_main(["async-audit", str(cas_path), "--max-polls", "0"]) == 1

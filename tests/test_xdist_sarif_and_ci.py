"""Tests for cross-process file locking, xdist report determinism, Markdown report, and SARIF."""

from __future__ import annotations

import json
import multiprocessing
import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeMode,
    TapeSession,
    build_verify_sarif,
    render_verify_sarif,
)
from rhinotape._filelock import advisory_file_lock
from rhinotape.cli import main as cli_main
from rhinotape.pytest_plugin import _REPORT_KEY, pytest_testnodedown

pytest_plugins = ["pytester"]


def _mp_worker_new_episodes(args: tuple[str, int]) -> None:
    cassette_str, idx = args
    cassette_path = Path(cassette_str)

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": f"reply-{idx}"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            },
        )

    transport = httpx.MockTransport(_handler)
    with TapeSession(cassette_path, mode=TapeMode.NEW_EPISODES) as sess:
        with httpx.Client(transport=transport) as client:
            r = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": f"question-{idx}"}],
                },
            )
            assert r.status_code == 200
        sess.assert_call_count(1)


def test_multiprocess_new_episodes_and_reentrant_filelock(tmp_path: Path) -> None:
    shared_path = tmp_path / "shared.tape.json"
    CassetteBuilder(shared_path).add_openai_chat("seed-question", reply="seed-reply").build().save()

    # Reentrant same-thread locking must never deadlock
    with advisory_file_lock(shared_path):
        with advisory_file_lock(shared_path):
            assert shared_path.is_file()

    # Concurrent processes appending via NEW_EPISODES must preserve all additions
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        pool.map(_mp_worker_new_episodes, [(str(shared_path), idx) for idx in range(4)])

    final_cass = Cassette.load(shared_path)
    replies = {inter.llm.text for inter in final_cass.interactions}
    assert "seed-reply" in replies
    for idx in range(4):
        assert f"reply-{idx}" in replies
    assert len(final_cass.interactions) == 5

    # Read-only load must not require writing inside a read-only directory
    ro_dir = tmp_path / "ro_tapes"
    ro_dir.mkdir()
    ro_file = ro_dir / "ro.tape.json"
    CassetteBuilder(ro_file).add_openai_chat("hi", reply="hello").build().save()
    os.chmod(ro_dir, 0o555)
    try:
        loaded = Cassette.load(ro_file)
        assert loaded.interactions[0].llm.text == "hello"
    finally:
        os.chmod(ro_dir, 0o755)


def test_xdist_aggregation_determinism_and_markdown_report(pytester: pytest.Pytester) -> None:
    # Verify pytest_testnodedown aggregates and pytest_sessionfinish sorts deterministically
    class _FakeNode:
        def __init__(self, config: Any, workeroutput: dict[str, Any]) -> None:
            self.config = config
            self.workeroutput = workeroutput

    class _FakeConfig:
        def __init__(self) -> None:
            self.stash: dict[Any, Any] = {
                _REPORT_KEY: [{"nodeid": "z_test.py::test_z", "cassette": "z"}]
            }

    fake_cfg = _FakeConfig()
    pytest_testnodedown(
        _FakeNode(
            fake_cfg, {"rhinotape_entries": [{"nodeid": "a_test.py::test_a", "cassette": "a"}]}
        ),
        None,
    )
    assert len(fake_cfg.stash[_REPORT_KEY]) == 2

    pytester.makeini(
        """
        [pytest]
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        """
        import httpx
        import pytest

        def _client():
            return httpx.Client(
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(
                        200,
                        json={
                            "model": "gpt-4o-mini",
                            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                        },
                    )
                )
            )

        @pytest.mark.tape(name="z_case")
        def test_z_case(rhinotape):
            with _client() as c:
                c.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "z"}]},
                )

        @pytest.mark.tape(name="a_case")
        def test_a_case(rhinotape):
            with _client() as c:
                c.post(
                    "https://api.openai.com/v1/chat/completions",
                    json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "a"}]},
                )
        """
    )
    md_path = pytester.path / "summary.md"
    json_path = pytester.path / "summary.json"
    res = pytester.runpytest(
        "--tape-mode=record",
        "--tape-report",
        f"--tape-markdown-report={md_path}",
        f"--tape-json-report={json_path}",
    )
    res.assert_outcomes(passed=2)
    md_text = md_path.read_text(encoding="utf-8")
    assert "### rhinotape pytest summary" in md_text
    assert "| **TOTAL (2)** |" in md_text
    assert md_text.index("test_a_case") < md_text.index("test_z_case")

    report_data = json.loads(json_path.read_text(encoding="utf-8"))
    assert [row["nodeid"] for row in report_data["tests"]] == sorted(
        row["nodeid"] for row in report_data["tests"]
    )


def test_sarif_export_and_verify_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sarif_doc = build_verify_sarif(
        schema_errors=[{"path": str(tmp_path / "bad.tape.json"), "error": "invalid json"}],
        secret_findings=[
            {
                "path": str(tmp_path / "leak.tape.json"),
                "pattern": "openai_sk",
                "location": "req.headers",
            },
            {
                "path": str(tmp_path / "pii.tape.json"),
                "pattern": "pii_email",
                "location": "req.body",
            },
        ],
        stale_findings=[
            {"path": str(tmp_path / "old.tape.json"), "age_days": 45.0, "max_age": "30d"}
        ],
        deprecated_findings=[
            {"path": str(tmp_path / "dep.tape.json"), "model": "gpt-4-0314", "notice": "retired"}
        ],
        signature_errors=[{"path": str(tmp_path / "sig.tape.json"), "error": "bad signature"}],
    )
    assert sarif_doc["version"] == "2.1.0"
    results = sarif_doc["runs"][0]["results"]
    rule_ids = [r["ruleId"] for r in results]
    assert rule_ids == ["RHINO003", "RHINO001", "RHINO002", "RHINO004", "RHINO005", "RHINO006"]
    assert "RHINOTAPE" not in render_verify_sarif() or "2.1.0" in render_verify_sarif()

    # CLI verify --format sarif -o report.sarif
    tapes_dir = tmp_path / "tapes"
    CassetteBuilder(tapes_dir / "leak.tape.json").add_openai_chat(
        "Email alice@example.com with sk-proj-1234567890abcdef1234567890",
        reply="ok",
    ).build().save()
    sarif_out = tmp_path / "verify.sarif"
    rc = cli_main(
        [
            "verify",
            str(tapes_dir),
            "--check-secrets",
            "--check-pii",
            "--format",
            "sarif",
            "-o",
            str(sarif_out),
        ]
    )
    assert rc == 1
    parsed = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert parsed["version"] == "2.1.0"
    found_rules = {r["ruleId"] for r in parsed["runs"][0]["results"]}
    assert "RHINO001" in found_rules or "RHINO002" in found_rules

    # Clean cassette outputs empty results with exit code 0
    clean_dir = tmp_path / "clean"
    CassetteBuilder(clean_dir / "ok.tape.json").add_openai_chat(
        "hello", reply="world"
    ).build().save()
    capsys.readouterr()
    assert cli_main(["verify", str(clean_dir), "--check-secrets", "--format", "sarif"]) == 0
    clean_sarif = json.loads(capsys.readouterr().out)
    assert clean_sarif["runs"][0]["results"] == []

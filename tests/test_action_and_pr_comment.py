"""Tests for hardened GitHub Action (action.yml) and sticky PR comment upsert."""

from __future__ import annotations

import http.server
import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest

from rhinotape.ci_reporters import (
    format_pr_comment_markdown,
    resolve_github_pr_number,
    upsert_github_pr_comment,
)
from rhinotape.cli import main as cli_main
from rhinotape.mock import CassetteBuilder


def test_action_yml_has_no_inline_expression_injection_and_appends_summary() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    raw = (repo_root / "action.yml").read_text(encoding="utf-8")

    # Ensure zero `${{ ... }}` template interpolations appear inside `run:` shell blocks.
    lines = raw.splitlines()
    in_run = False
    run_indent = 0
    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if in_run:
            if stripped and indent <= run_indent:
                in_run = False
            else:
                assert "${{" not in line, (
                    f"Unsafe GitHub expression inside run block at action.yml:{lineno}"
                )
                continue
        if re.match(r"^run:\s*(\||>|$|\S)", stripped):
            if "${{" in stripped:
                pytest.fail(f"Unsafe inline GitHub expression in run at action.yml:{lineno}")
            if stripped.endswith("|") or stripped.endswith(">"):
                in_run = True
                run_indent = indent

    # Ensure GITHUB_STEP_SUMMARY is never truncated via `-o "$GITHUB_STEP_SUMMARY"`
    assert '-o "$GITHUB_STEP_SUMMARY"' not in raw
    assert '>> "$GITHUB_STEP_SUMMARY"' in raw


def test_step_summary_file_appends_without_clobbering_existing_summary(tmp_path: Path) -> None:
    cas_path = tmp_path / "ok.tape.json"
    CassetteBuilder(cas_path).add_openai_chat("hello", reply="world").save()
    summary_file = tmp_path / "step_summary.md"
    summary_file.write_text("# Earlier CI Step\n\nAll lint checks green.\n\n", encoding="utf-8")

    rc = cli_main(
        [
            "ci-report",
            str(cas_path),
            "--step-summary-file",
            str(summary_file),
        ]
    )
    assert rc == 0
    combined = summary_file.read_text(encoding="utf-8")
    assert "# Earlier CI Step" in combined
    assert "## rhinotape CI Report — PASS" in combined


def test_resolve_github_pr_number_from_event_payload_and_ref(tmp_path: Path) -> None:
    ev_pr = tmp_path / "pr_event.json"
    ev_pr.write_text(json.dumps({"pull_request": {"number": 42}}), encoding="utf-8")
    assert resolve_github_pr_number(event_path=ev_pr) == 42

    ev_issue_pr = tmp_path / "issue_comment_event.json"
    ev_issue_pr.write_text(
        json.dumps({"issue": {"number": 77, "pull_request": {"url": "https://api.github.com"}}}),
        encoding="utf-8",
    )
    assert resolve_github_pr_number(event_path=ev_issue_pr) == 77

    assert resolve_github_pr_number(github_ref="refs/pull/108/merge") == 108
    assert resolve_github_pr_number(github_ref="refs/heads/master") is None


def test_upsert_github_pr_comment_creates_then_updates_sticky_comment() -> None:
    comments: list[dict[str, Any]] = [
        {"id": 1001, "body": "Unrelated human review comment", "html_url": "http://local/c/1001"}
    ]
    requests_seen: list[tuple[str, str]] = []

    class _MockGitHubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_GET(self) -> None:
            requests_seen.append(("GET", self.path))
            assert self.headers.get("Authorization") == "Bearer ghp_test_token"
            payload = json.dumps(comments).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            requests_seen.append(("POST", self.path))
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            data = json.loads(raw.decode("utf-8"))
            new_item = {
                "id": 2002,
                "body": data["body"],
                "html_url": "http://local/c/2002",
            }
            comments.append(new_item)
            out = json.dumps(new_item).encode("utf-8")
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_PATCH(self) -> None:
            requests_seen.append(("PATCH", self.path))
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            data = json.loads(raw.decode("utf-8"))
            cid = int(self.path.rsplit("/", 1)[-1])
            for item in comments:
                if item["id"] == cid:
                    item["body"] = data["body"]
                    out = json.dumps(item).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
            self.send_response(404)
            self.end_headers()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockGitHubHandler)
    port = httpd.server_address[1]
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        api_base = f"http://127.0.0.1:{port}"
        res1 = upsert_github_pr_comment(
            "Hoaiduc195/rhinotape",
            15,
            "## Cost Delta: +$0.0012",
            token="ghp_test_token",
            api_url=api_base,
        )
        assert res1 == {
            "action": "created",
            "comment_id": 2002,
            "html_url": "http://local/c/2002",
        }
        assert len(comments) == 2
        assert "<!-- rhinotape-ci-report -->" in comments[1]["body"]

        res2 = upsert_github_pr_comment(
            "Hoaiduc195/rhinotape",
            15,
            "## Cost Delta: +$0.0000 (optimized)",
            token="ghp_test_token",
            api_url=api_base,
        )
        assert res2 == {
            "action": "updated",
            "comment_id": 2002,
            "html_url": "http://local/c/2002",
        }
        assert len(comments) == 2
        assert "optimized" in comments[1]["body"]
    finally:
        httpd.shutdown()
        httpd.server_close()

    with pytest.raises(ValueError, match="repository slug"):
        upsert_github_pr_comment("bad/slug/extra", 1, "hi", token="tok")
    with pytest.raises(ValueError, match="comment_tag"):
        format_pr_comment_markdown("hi", comment_tag="bad-->tag")

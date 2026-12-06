"""Tests for WCAG 2.2 / EAA accessibility auditing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_accessibility,
    render_accessibility_markdown,
    render_accessibility_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_accessible_markdown_and_ui_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_a11y.tape.json"
    reply = (
        "# Dashboard Guide\n\n"
        "## Images & Links\n\n"
        "![Sales chart showing Q4 growth](https://example.com/chart.png)\n\n"
        "Review [Q4 Financial Summary](https://example.com/q4) or look at the table:\n\n"
        "| Region | Revenue |\n| --- | --- |\n| US | $10M |\n\n"
        "```html\n"
        '<img src="deco.png" alt="" aria-hidden="true" />\n'
        '<label for="email">Work Email</label>\n'
        '<input id="email" type="email" />\n'
        '<button type="button" aria-label="Close modal">X</button>\n'
        '<div role="button" tabIndex="0" onClick="save()">Save</div>\n'
        '<div onClick={() => save()} role="button" tabIndex={0}>Save JSX</div>\n'
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Build accessible dashboard", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is True
    assert report.issues == []
    assert report.checked_images >= 2
    assert report.checked_controls >= 3
    assert report.checked_links >= 1
    assert "PASS" in render_accessibility_text(report)
    assert "PASS" in render_accessibility_markdown(report)


def test_acc001_missing_or_generic_alt_text(tmp_path: Path) -> None:
    p = tmp_path / "acc001.tape.json"
    reply = (
        "![](https://example.com/hero.png)\n"
        "![screenshot_2026.png](https://example.com/s.png)\n"
        '```html\n<img src="photo.jpg" />\n<img src="b.jpg" alt="image" />\n```'
    )
    cas = CassetteBuilder(p).add_openai_chat("Show screenshots", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is False
    acc1 = [i for i in report.issues if i.rule_id == "ACC001"]
    assert len(acc1) == 4


def test_acc002_unlabeled_controls_and_nonsemantic_onclick(tmp_path: Path) -> None:
    p = tmp_path / "acc002.tape.json"
    reply = (
        "```jsx\n"
        '<input type="text" placeholder="Search" />\n'
        "<button><svg></svg></button>\n"
        "<div onClick={() => submit()}>Submit</div>\n"
        '<span onClick="open()" role="button">Open</span>\n'
        "```"
    )
    cas = CassetteBuilder(p).add_openai_chat("Render form", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is False
    acc2 = [i for i in report.issues if i.rule_id == "ACC002"]
    assert len(acc2) == 4


def test_acc003_ambiguous_links_and_skipped_headings(tmp_path: Path) -> None:
    p = tmp_path / "acc003.tape.json"
    reply = (
        "# Overview\n\n"
        "### Details Skipped Level Two\n\n"
        "Please [click here](https://example.com/docs) or [Read More](https://example.com/more).\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Write docs", reply=reply).build()
    warn_report = audit_accessibility(cas, strict_headings=False)
    assert warn_report.passed is False  # ambiguous links are errors
    assert any(i.rule_id == "ACC003" and i.severity == "warning" for i in warn_report.issues)

    # Headings-only check: warning when strict_headings=False, error when strict_headings=True
    h_only = CassetteBuilder(p).add_openai_chat("Outline", reply="# H1\n\n### H3\n").build()
    assert audit_accessibility(h_only, strict_headings=False).passed is True
    assert audit_accessibility(h_only, strict_headings=True).passed is False


def test_acc004_box_drawing_and_emoji_flood(tmp_path: Path) -> None:
    p = tmp_path / "acc004.tape.json"
    reply = "┌──────┬──────┐\n│ Name │ Role │\n└──────┴──────┘\n\nGreat launch! 🔥🔥🔥🔥🔥🔥🔥\n"
    cas = CassetteBuilder(p).add_openai_chat("Show table", reply=reply).build()
    report = audit_accessibility(cas, max_consecutive_emoji=5)
    acc4 = [i for i in report.issues if i.rule_id == "ACC004"]
    assert len(acc4) == 2
    assert all(i.severity == "warning" for i in acc4)
    assert report.passed is True  # warnings alone keep passed=True


def test_fenced_non_ui_code_blocks_are_not_false_positives(tmp_path: Path) -> None:
    p = tmp_path / "code.tape.json"
    reply = (
        "Here is a Python comment & ASCII diagram:\n\n"
        "```python\n"
        "# section 1\n"
        "### skipped level comment\n"
        "x = '![alt](not_rendered)'\n"
        "```\n\n"
        "```text\n"
        "+----+----+\n"
        "| a  | b  |\n"
        "+----+----+\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Show python", reply=reply).build()
    report = audit_accessibility(cas)
    assert report.passed is True
    assert report.issues == []


def test_session_assert_accessible_output(tmp_path: Path) -> None:
    p = tmp_path / "sess_a11y.tape.json"
    CassetteBuilder(p).add_openai_chat(
        "Link me",
        reply="See [click here](https://example.com) for info.",
    ).save(p)
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Link me"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="ACC003"):
            session.assert_accessible_output()


def test_cli_a11y_audit_json_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_a11y.tape.json"
    md_out = tmp_path / "a11y.md"
    CassetteBuilder(p).add_openai_chat("Show image", reply="![](https://x.test/a.png)").save(p)

    assert main(["a11y-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "ACC001"

    assert main(["a11y-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "WCAG 2.2 / EAA Accessibility Audit" in md_out.read_text(encoding="utf-8")


def test_cli_a11y_audit_fail_on_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_warn.tape.json"
    CassetteBuilder(p).add_openai_chat("Headings", reply="# Title\n\n### Subsection\n").save(p)

    assert main(["a11y-audit", str(p)]) == 0
    _ = capsys.readouterr()
    assert main(["a11y-audit", str(p), "--fail-on-warnings"]) == 1
    assert "ACC003" in capsys.readouterr().out


def test_ascii_prose_fast_paths_and_punctuation_link_labels() -> None:
    from rhinotape.accessibility_audit import audit_accessibility

    cas = (
        CassetteBuilder()
        .add_openai_chat("Plain", reply="Pure ASCII explanation without markup or emojis.")
        .add_openai_chat("Box", reply="+----+----+\n| A  | B  |\n+----+----+")
        .add_openai_chat("Link", reply='<a href="/docs">Click here!</a>')
        .build()
    )
    rep = audit_accessibility(cas)
    assert rep.evaluated_turns == 3
    assert [(i.turn_index, i.rule_id) for i in rep.issues] == [(1, "ACC004"), (2, "ACC003")]

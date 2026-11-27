"""Tests for Computer-Use / browser GUI coordinate, click-loop, and hotkey safety auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_computer_use,
    render_computer_use_markdown,
    render_computer_use_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import TapeNotFoundError


def _cua(action: str, **kwargs: object) -> dict[str, object]:
    return {"name": "computer", "arguments": {"action": action, **kwargs}}


def test_clean_screenshot_click_type_and_declared_display_pass() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Open dashboard and search.",
            tool_calls=[
                _cua("screenshot"),
                _cua("left_click", coordinate=[400, 300]),
                _cua("type", text="hello world"),
            ],
            extra_request_body={
                "tools": [
                    {
                        "type": "computer_20250124",
                        "name": "computer",
                        "display_width_px": 1280,
                        "display_height_px": 800,
                    }
                ]
            },
        )
        .build()
    )
    rep = audit_computer_use(cas)
    assert rep.passed is True
    assert rep.actions_checked == 3
    assert rep.screenshots_seen == 1
    assert rep.issues == []


def test_cua001_detects_out_of_bounds_and_negative_coordinates() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Click targets",
            tool_calls=[
                _cua("left_click", coordinate=[1500, 200]),
                _cua("left_click", coordinate=[-5, 20]),
            ],
            extra_request_body={
                "tools": [
                    {
                        "type": "computer_20250124",
                        "name": "computer",
                        "display_width_px": 1280,
                        "display_height_px": 800,
                    }
                ]
            },
        )
        .build()
    )
    rep = audit_computer_use(cas)
    assert rep.passed is False
    cua001 = [i for i in rep.issues if i.rule_id == "CUA001"]
    assert len(cua001) == 2


def test_cua002_blind_multi_action_burst_vs_image_result_reset() -> None:
    cas_blind = (
        CassetteBuilder()
        .add_openai_chat(
            "Act blindly",
            tool_calls=[
                _cua("left_click", coordinate=[10, 10]),
                _cua("left_click", coordinate=[200, 100]),
                _cua("type", text="abc"),
                _cua("left_click", coordinate=[300, 400]),
            ],
        )
        .build()
    )
    rep_bad = audit_computer_use(cas_blind, max_blind_actions=3)
    assert rep_bad.passed is False
    assert any(i.rule_id == "CUA002" for i in rep_bad.issues)

    # Tool result containing screenshot resets blind action counter cleanly
    cas_observed = (
        CassetteBuilder()
        .add_openai_chat(
            "Start",
            tool_calls=[
                _cua("left_click", coordinate=[10, 10]),
                _cua("left_click", coordinate=[200, 100]),
            ],
        )
        .add_openai_chat(
            [
                {"role": "user", "content": "Continue"},
                {
                    "role": "tool",
                    "tool_call_id": "c_obs",
                    "content": '{"screenshot": "data:image/png;base64,AA=="}',
                },
            ],
            tool_calls=[
                _cua("left_click", coordinate=[300, 300]),
                _cua("left_click", coordinate=[400, 400]),
            ],
        )
        .build()
    )
    assert audit_computer_use(cas_observed, max_blind_actions=3).passed is True


def test_cua003_detects_dead_zone_repeated_click_loop() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Click submit",
            tool_calls=[
                _cua("left_click", coordinate=[500, 500]),
                _cua("left_click", coordinate=[502, 499]),
                _cua("left_click", coordinate=[501, 500]),
            ],
        )
        .build()
    )
    rep = audit_computer_use(cas, max_blind_actions=10, dead_click_radius_px=5)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "CUA003"


def test_cua004_detects_dangerous_hotkey_and_destructive_shell_typing() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Clean system",
            tool_calls=[
                _cua("key", text="Alt+F4"),
                _cua("type", text="rm -rf /var/data"),
            ],
        )
        .build()
    )
    rep = audit_computer_use(cas)
    assert rep.passed is False
    cua004 = [i for i in rep.issues if i.rule_id == "CUA004"]
    assert len(cua004) == 2


def test_directory_warn_only_renderers_and_missing_target(tmp_path: Path) -> None:
    path = tmp_path / "cua.tape.json"
    (
        CassetteBuilder(path)
        .add_openai_chat(
            "Close app",
            tool_calls=[_cua("hotkey", keys=["Ctrl", "Alt", "Delete"])],
        )
        .save(path)
    )
    rep = audit_computer_use(tmp_path)
    assert rep.passed is False
    assert "CUA004" in render_computer_use_text(rep)
    assert "| `CUA004`" in render_computer_use_markdown(rep)
    assert audit_computer_use(tmp_path, warn_only=True).passed is True

    with pytest.raises(TapeNotFoundError):
        audit_computer_use(tmp_path / "missing.tape.json")


def test_cli_cua_audit_flags_validation_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_cua.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Click",
            tool_calls=[{"name": "browser_click", "arguments": {"x": 900, "y": 500}}],
        )
        .save(cas_path)
    )
    capsys.readouterr()
    assert cli_main(["cua-audit", str(cas_path), "--viewport-width", "800", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False

    out_md = tmp_path / "cua.md"
    assert cli_main(["cua-audit", str(cas_path), "--markdown", "-o", str(out_md)]) == 0
    assert "## Computer-Use & GUI Safety Audit: `PASS`" in out_md.read_text(encoding="utf-8")
    assert cli_main(["cua-audit", str(cas_path), "--viewport-width", "0"]) == 1


def test_tape_session_assert_safe_computer_use(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad_cua.tape.json"
    (
        CassetteBuilder(bad_path)
        .add_openai_chat(
            "Click offscreen",
            tool_calls=[_cua("left_click", coordinate=[2500, 100])],
        )
        .save(bad_path)
    )
    with tape(bad_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Click offscreen"}]},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="CUA001"):
            session.assert_safe_computer_use()


def test_malformed_coordinate_shape_flagged() -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Click bad coord",
            tool_calls=[_cua("left_click", coordinate=[100])],
        )
        .build()
    )
    rep = audit_computer_use(cas)
    assert rep.passed is False
    assert rep.issues[0].rule_id == "CUA001"

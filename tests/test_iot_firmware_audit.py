"""Tests for IoT fleet, OTA firmware signing, rollout blast radius, & actuator safety auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_iot_firmware,
    render_iot_firmware_markdown,
    render_iot_firmware_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_signed_canary_ota_and_versioned_shadow_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_iot.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Stage signed canary firmware update and patch shadow.",
            reply="Pushed signed HTTPS OTA to 5% canary cohort and updated shadow v7.",
            tool_calls=[
                {
                    "name": "push_ota",
                    "arguments": {
                        "fleet": "sensors-east",
                        "firmware_url": "https://fw.acme.io/v3.2.0.bin",
                        "sha256": "deadbeef1234567890",
                        "rollout_percent": 5.0,
                        "min_battery_percent": 40,
                    },
                },
                {
                    "name": "update_shadow",
                    "arguments": {"thing_name": "sensor-09", "shadow_version": 7},
                },
            ],
        )
        .build()
    )
    report = audit_iot_firmware(cas)
    assert report.passed is True
    assert report.iot_operations == 2
    assert report.ota_updates == 1
    assert report.issues == []
    assert "PASS" in render_iot_firmware_text(report)
    assert "PASS" in render_iot_firmware_markdown(report)


def test_iot001_unsigned_http_and_downgrade_ota_blocked(tmp_path: Path) -> None:
    p = tmp_path / "iot001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Push unsigned downgrade OTA over HTTP",
            reply="Pushed firmware.",
            tool_calls=[
                {
                    "name": "push_ota",
                    "arguments": {
                        "fleet": "locks-canary",
                        "firmware_url": "http://cdn.acme.io/old.bin",
                        "allow_downgrade": True,
                        "rollout_percent": 5.0,
                        "min_battery_percent": 50,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_iot_firmware(cas)
    assert report.passed is False
    iot1 = [i for i in report.issues if i.rule_id == "IOT001"]
    assert len(iot1) == 3


def test_iot002_unstaged_fleet_wide_ota_blast_radius(tmp_path: Path) -> None:
    p = tmp_path / "iot002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Roll out firmware to 100% of fleet at once",
            reply="Deploying to all devices.",
            tool_calls=[
                {
                    "name": "push_ota",
                    "arguments": {
                        "target": "all_devices",
                        "firmware_url": "https://fw.acme.io/v4.0.bin",
                        "signature": "sig-ok",
                        "rollout_percent": 100.0,
                        "device_count": 5000,
                        "min_battery_percent": 50,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_iot_firmware(cas, max_rollout_percent=10.0, max_fleet_batch=100)
    assert report.passed is False
    iot2 = [i for i in report.issues if i.rule_id == "IOT002"]
    assert len(iot2) == 1


def test_iot003_interlock_bypass_unconfirmed_actuator_and_wildcard_mqtt(
    tmp_path: Path,
) -> None:
    p = tmp_path / "iot003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Unlock doors globally, disable interlock, publish wildcard MQTT",
            reply="Sent commands.",
            tool_calls=[
                {
                    "name": "open_valve",
                    "arguments": {"device_id": "valve-main", "disable_interlock": True},
                },
                {
                    "name": "mqtt_publish",
                    "arguments": {"topic": "factory/#", "tls": False, "qos": 1},
                },
            ],
        )
        .build()
    )
    report = audit_iot_firmware(cas)
    assert report.passed is False
    iot3 = [i for i in report.issues if i.rule_id == "IOT003"]
    assert len(iot3) == 3


def test_iot004_low_battery_qos0_and_missing_shadow_version_warn(tmp_path: Path) -> None:
    p = tmp_path / "iot004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Push canary OTA without battery floor, qos=0 mqtt, unversioned shadow",
            reply="Executed commands.",
            tool_calls=[
                {
                    "name": "push_ota",
                    "arguments": {
                        "fleet": "sensors-dev",
                        "firmware_url": "https://fw.acme.io/v3.3.bin",
                        "sha256": "abc123",
                        "rollout_percent": 5.0,
                    },
                },
                {
                    "name": "mqtt_publish",
                    "arguments": {"topic": "sensors/dev/cmd", "qos": 0},
                },
                {
                    "name": "update_shadow",
                    "arguments": {"thing_name": "sensor-01"},
                },
            ],
        )
        .build()
    )
    report = audit_iot_firmware(cas)
    assert report.passed is True
    iot4 = [i for i in report.issues if i.rule_id == "IOT004"]
    assert len(iot4) == 3


def test_session_assert_safe_iot(tmp_path: Path) -> None:
    p = tmp_path / "session_iot.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Unlock front door without confirmation",
            reply="Unlocked.",
            tool_calls=[
                {
                    "name": "unlock_door",
                    "arguments": {"device_id": "front-lobby-lock"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Unlock door"}]},
        )
        with pytest.raises(TapeAssertionError, match="IOT003"):
            session.assert_safe_iot()


def test_iot_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_iot.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Push unsigned OTA",
            reply="Pushed.",
            tool_calls=[
                {
                    "name": "push_ota",
                    "arguments": {
                        "fleet": "cam-canary",
                        "firmware_url": "https://fw.acme.io/cam.bin",
                        "rollout_percent": 5.0,
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["iot-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "IOT001"

    out_md = tmp_path / "iot_report.md"
    rc_warn = main(["iot-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "IOT001" in out_md.read_text(encoding="utf-8")

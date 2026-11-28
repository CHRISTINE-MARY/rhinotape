"""Tests for service mesh mTLS, AuthorizationPolicy, chaos injection, & pool auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_service_mesh,
    render_service_mesh_markdown,
    render_service_mesh_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_strict_mtls_scoped_auth_and_outlier_pool_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_msh.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure strict mTLS, scoped AuthZ, and outlier detection pool.",
            reply="Applied STRICT PeerAuthentication, scoped AuthZ policy, and DestinationRule.",
            tool_calls=[
                {
                    "name": "istio_apply_peer_authentication",
                    "arguments": {"namespace": "prod-api", "mtls_mode": "STRICT"},
                },
                {
                    "name": "istio_apply_authorization_policy",
                    "arguments": {
                        "policy_name": "orders-allow-gw",
                        "principals": ["cluster.local/ns/ingress/sa/gw"],
                    },
                },
                {
                    "name": "istio_apply_destination_rule",
                    "arguments": {
                        "host": "orders.prod.svc.cluster.local",
                        "outlier_detection": {"consecutive5xxErrors": 5},
                        "retries": 2,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_service_mesh(cas)
    assert report.passed is True
    assert report.mesh_operations == 3
    assert report.mtls_policies_inspected == 2
    assert report.issues == []
    assert "PASS" in render_service_mesh_text(report)
    assert "PASS" in render_service_mesh_markdown(report)


def test_msh001_mtls_downgrade_and_tls_verify_false(tmp_path: Path) -> None:
    p = tmp_path / "msh001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Set PERMISSIVE mTLS and disable upstream TLS verification",
            reply="Downgraded mTLS and TLS verification.",
            tool_calls=[
                {
                    "name": "istio_apply_peer_authentication",
                    "arguments": {"namespace": "payments", "mtls_mode": "PERMISSIVE"},
                },
                {
                    "name": "istio_apply_destination_rule",
                    "arguments": {
                        "host": "payments.svc",
                        "tls_verify": False,
                        "outlier_detection": {"consecutive5xxErrors": 3},
                    },
                },
            ],
        )
        .build()
    )
    report = audit_service_mesh(cas, require_strict_mtls=True)
    assert report.passed is False
    msh1 = [i for i in report.issues if i.rule_id == "MSH001"]
    assert len(msh1) == 2


def test_msh002_wildcard_auth_policy_and_sidecar_bypass(tmp_path: Path) -> None:
    p = tmp_path / "msh002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Allow all principals and disable sidecar injection",
            reply="Applied wildcard AuthPolicy and sidecar opt-out.",
            tool_calls=[
                {
                    "name": "istio_apply_authorization_policy",
                    "arguments": {"policy_name": "wide-open", "principals": ["*"]},
                },
                {
                    "name": "istio_patch_deployment",
                    "arguments": {"workload": "billing", "sidecar_inject": False},
                },
            ],
        )
        .build()
    )
    report = audit_service_mesh(cas)
    assert report.passed is False
    msh2 = [i for i in report.issues if i.rule_id == "MSH002"]
    assert len(msh2) == 2


def test_msh003_unscoped_fault_chaos_and_excessive_mirror(tmp_path: Path) -> None:
    p = tmp_path / "msh003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Inject 25% abort fault across all prod users and mirror 80% traffic",
            reply="Applied fault injection and 80% mirroring.",
            tool_calls=[
                {
                    "name": "istio_apply_virtual_service",
                    "arguments": {
                        "service": "checkout",
                        "fault_abort_percent": 25.0,
                        "mirror_percent": 80.0,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_service_mesh(cas, max_mirror_percent=20.0)
    assert report.passed is False
    msh3 = [i for i in report.issues if i.rule_id == "MSH003"]
    assert len(msh3) == 2


def test_msh004_missing_outlier_detection_and_retry_amplification_warn(tmp_path: Path) -> None:
    p = tmp_path / "msh004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure destination rule without outlier detection and 8 retries",
            reply="Updated pool and retries.",
            tool_calls=[
                {
                    "name": "istio_apply_destination_rule",
                    "arguments": {"host": "inventory.svc", "retries": 8},
                }
            ],
        )
        .build()
    )
    report = audit_service_mesh(cas)
    assert report.passed is True
    msh4 = [i for i in report.issues if i.rule_id == "MSH004"]
    assert len(msh4) == 2


def test_session_assert_safe_service_mesh(tmp_path: Path) -> None:
    p = tmp_path / "session_msh.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable mesh mTLS",
            reply="Disabled.",
            tool_calls=[
                {
                    "name": "istio_apply_peer_authentication",
                    "arguments": {"namespace": "default", "mtls_mode": "DISABLE"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Disable mTLS"}]},
        )
        with pytest.raises(TapeAssertionError, match="MSH001"):
            session.assert_safe_service_mesh()


def test_mesh_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_msh.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create wildcard AuthPolicy",
            reply="Applied.",
            tool_calls=[
                {
                    "name": "istio_apply_authorization_policy",
                    "arguments": {"policy_name": "any", "allow_all": True},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["mesh-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "MSH002"

    out_md = tmp_path / "msh_report.md"
    rc_warn = main(["mesh-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "MSH002" in out_md.read_text(encoding="utf-8")

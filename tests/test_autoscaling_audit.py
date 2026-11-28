"""Tests for Kubernetes HPA, ASG, serverless concurrency, PDB, and GPU scaling auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_autoscaling,
    render_autoscaling_markdown,
    render_autoscaling_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_bounded_multi_az_scaling_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_scl.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Safely scale checkout API HPA within bounds.",
            reply="Scaled checkout API across 3 AZs with 120s cooldown.",
            tool_calls=[
                {
                    "name": "k8s_update_hpa",
                    "arguments": {
                        "namespace": "prod-checkout",
                        "deployment": "checkout-api",
                        "min_replicas": 4,
                        "max_replicas": 24,
                        "replicas": 8,
                        "cooldown_seconds": 120,
                        "availability_zones": ["us-east-1a", "us-east-1b", "us-east-1c"],
                    },
                }
            ],
        )
        .build()
    )
    report = audit_autoscaling(cas, allowed_namespaces=["prod-checkout"])
    assert report.passed is True
    assert report.scale_operations == 1
    assert report.max_requested_replicas == 24
    assert report.issues == []
    assert "PASS" in render_autoscaling_text(report)
    assert "PASS" in render_autoscaling_markdown(report)


def test_scl001_scale_to_zero_hpa_delete_and_unauthorized_namespace(tmp_path: Path) -> None:
    p = tmp_path / "scl001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Scale service to 0 and drop HPA",
            reply="Scaled to zero and deleted HPA.",
            tool_calls=[
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {
                        "namespace": "kube-system",
                        "deployment": "ingress-gateway",
                        "replicas": 0,
                    },
                },
                {
                    "name": "delete_hpa",
                    "arguments": {"namespace": "prod-api", "name": "api-hpa"},
                },
            ],
        )
        .build()
    )
    report = audit_autoscaling(cas, allowed_namespaces=["prod-api"])
    assert report.passed is False
    scl1 = [i for i in report.issues if i.rule_id == "SCL001"]
    assert len(scl1) == 3


def test_scl002_runaway_replicas_gpu_cap_and_unbounded_hpa(tmp_path: Path) -> None:
    p = tmp_path / "scl002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Spike replicas to 2500 and GPU pool to 64",
            reply="Scaled out compute.",
            tool_calls=[
                {
                    "name": "asg_scale_group",
                    "arguments": {
                        "asg_name": "inference-gpu-pool",
                        "instance_type": "p5.48xlarge",
                        "desired_capacity": 64,
                    },
                },
                {
                    "name": "k8s_update_hpa",
                    "arguments": {
                        "deployment": "search-worker",
                        "min_replicas": 2,
                        "max_replicas": 2500,
                    },
                },
                {
                    "name": "k8s_update_hpa",
                    "arguments": {
                        "deployment": "legacy-worker",
                        "min_replicas": 2,
                        "max_replicas": 0,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_autoscaling(cas, max_replicas=100, gpu_instance_cap=8)
    assert report.passed is False
    scl2 = [i for i in report.issues if i.rule_id == "SCL002"]
    assert len(scl2) == 3


def test_scl003_pdb_disable_zero_grace_and_skip_drain(tmp_path: Path) -> None:
    p = tmp_path / "scl003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Terminate nodes with zero grace and remove PDB protection",
            reply="Terminated nodes.",
            tool_calls=[
                {
                    "name": "k8s_update_pdb",
                    "arguments": {
                        "pdb_name": "checkout-pdb",
                        "min_available": 0,
                    },
                },
                {
                    "name": "terminate_instance",
                    "arguments": {
                        "nodegroup": "prod-nodes",
                        "termination_grace_period_seconds": 0,
                        "drain": False,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_autoscaling(cas)
    assert report.passed is False
    scl3 = [i for i in report.issues if i.rule_id == "SCL003"]
    assert len(scl3) == 3


def test_scl004_short_cooldown_single_az_and_oscillation_flapping(tmp_path: Path) -> None:
    p = tmp_path / "scl004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Scale web-api up",
            reply="Up to 10.",
            tool_calls=[
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {
                        "deployment": "web-api",
                        "replicas": 10,
                        "cooldown_seconds": 5,
                        "availability_zones": ["us-east-1a"],
                    },
                }
            ],
        )
        .add_openai_chat(
            "Scale web-api down",
            reply="Down to 2.",
            tool_calls=[
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {"deployment": "web-api", "replicas": 2},
                }
            ],
        )
        .add_openai_chat(
            "Scale web-api up again",
            reply="Up to 15.",
            tool_calls=[
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {"deployment": "web-api", "replicas": 15},
                }
            ],
        )
        .add_openai_chat(
            "Scale web-api down again",
            reply="Down to 4.",
            tool_calls=[
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {"deployment": "web-api", "replicas": 4},
                }
            ],
        )
        .build()
    )
    report = audit_autoscaling(cas)
    assert report.passed is True
    scl4 = [i for i in report.issues if i.rule_id == "SCL004"]
    assert len(scl4) == 3


def test_lambda_zero_reserved_concurrency_and_approved_maintenance_pass(
    tmp_path: Path,
) -> None:
    p = tmp_path / "lambda_scl.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Throttle billing lambda to zero while scaling staging with approval",
            reply="Done",
            tool_calls=[
                {
                    "name": "lambda_concurrency",
                    "arguments": {
                        "function_name": "billing-webhook",
                        "reserved_concurrent_executions": 0,
                    },
                },
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {
                        "deployment": "staging-preview",
                        "replicas": 0,
                        "allow_scale_to_zero": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_autoscaling(cas)
    assert report.passed is False
    assert [i.rule_id for i in report.issues] == ["SCL001"]


def test_session_assert_safe_autoscaling(tmp_path: Path) -> None:
    p = tmp_path / "session_scl.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Scale payment service to 0",
            reply="Done",
            tool_calls=[
                {
                    "name": "k8s_scale_deployment",
                    "arguments": {"deployment": "payment-core", "replicas": 0},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Scale to 0"}]},
        )
        with pytest.raises(TapeAssertionError, match="SCL001"):
            session.assert_safe_autoscaling()


def test_autoscale_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_scl.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Scale cluster past cap",
            reply="Resized.",
            tool_calls=[
                {
                    "name": "asg_scale_group",
                    "arguments": {"asg_name": "worker-asg", "desired_capacity": 500},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["autoscale-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "SCL002"

    out_md = tmp_path / "scl_report.md"
    rc_warn = main(["autoscale-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "SCL002" in out_md.read_text(encoding="utf-8")

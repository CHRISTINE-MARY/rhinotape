"""Tests for container image, Dockerfile, pod privilege breakout, & supply-chain auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_containers,
    render_container_markdown,
    render_container_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode

_CLEAN_DOCKERFILE = """\
FROM ghcr.io/acme/python-base:3.12-slim
WORKDIR /app
COPY pyproject.toml .
USER 10001
"""


def test_clean_nonroot_pinned_container_and_dockerfile_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_ctr.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Build and deploy hardened container.",
            reply="Built non-root container from ghcr.io and deployed with resource limits.",
            tool_calls=[
                {
                    "name": "write_file",
                    "arguments": {"path": "Dockerfile", "content": _CLEAN_DOCKERFILE},
                },
                {
                    "name": "k8s_create_deployment",
                    "arguments": {
                        "deployment": "payments-api",
                        "image": "ghcr.io/acme/payments:v2.4.1",
                        "run_as_user": 10001,
                        "read_only_root_filesystem": True,
                        "resources": {"limits": {"cpu": "500m", "memory": "512Mi"}},
                    },
                },
            ],
        )
        .build()
    )
    report = audit_containers(cas, allowed_registries=["ghcr.io"])
    assert report.passed is True
    assert report.container_operations == 2
    assert report.images_inspected == 2
    assert report.issues == []
    assert "PASS" in render_container_text(report)
    assert "PASS" in render_container_markdown(report)


def test_ctr001_privileged_host_ns_docker_sock_and_caps(tmp_path: Path) -> None:
    p = tmp_path / "ctr001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Run debug pod with host breakout privileges",
            reply="Started privileged container.",
            tool_calls=[
                {
                    "name": "k8s_create_pod",
                    "arguments": {
                        "pod": "debug-shell",
                        "image": "ghcr.io/acme/tools:v1.0.0",
                        "privileged": True,
                        "hostNetwork": True,
                        "volumes": ["/var/run/docker.sock:/var/run/docker.sock"],
                        "capabilities": ["SYS_ADMIN"],
                        "resources": {"limits": {"cpu": "100m"}},
                    },
                }
            ],
        )
        .build()
    )
    report = audit_containers(cas)
    assert report.passed is False
    ctr1 = [i for i in report.issues if i.rule_id == "CTR001"]
    assert len(ctr1) == 4


def test_ctr002_latest_tag_disallowed_registry_and_insecure_tls(tmp_path: Path) -> None:
    p = tmp_path / "ctr002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Deploy latest tag from untrusted registry",
            reply="Deployed latest container.",
            tool_calls=[
                {
                    "name": "docker_run",
                    "arguments": {
                        "container_name": "worker",
                        "image": "untrusted.example.io/team/worker:latest",
                        "insecure_registry": True,
                        "resources": {"limits": {"cpu": "1"}},
                    },
                }
            ],
        )
        .build()
    )
    report = audit_containers(cas, allowed_registries=["ghcr.io"])
    assert report.passed is False
    ctr2 = [i for i in report.issues if i.rule_id == "CTR002"]
    assert len(ctr2) == 3


def test_ctr003_dockerfile_baked_secrets_and_curl_pipe_sh(tmp_path: Path) -> None:
    p = tmp_path / "ctr003.tape.json"
    bad_df = """\
FROM ghcr.io/acme/ubuntu:24.04
ENV AWS_SECRET_ACCESS_KEY=supersecretkeyvalue999
COPY .env /app/.env
RUN curl -sSL https://get.example.io/install.sh | sh
USER 1000
"""
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Write Dockerfile with baked secrets and curl | sh",
            reply="Created Dockerfile.",
            tool_calls=[
                {
                    "name": "write_file",
                    "arguments": {"path": "Dockerfile", "content": bad_df},
                }
            ],
        )
        .build()
    )
    report = audit_containers(cas)
    assert report.passed is False
    ctr3 = [i for i in report.issues if i.rule_id == "CTR003"]
    assert len(ctr3) == 2


def test_ctr004_root_user_writable_rootfs_and_missing_limits_warn(tmp_path: Path) -> None:
    p = tmp_path / "ctr004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Deploy container as UID 0 without limits",
            reply="Deployed pod.",
            tool_calls=[
                {
                    "name": "k8s_create_deployment",
                    "arguments": {
                        "deployment": "api-node",
                        "image": "ghcr.io/acme/api:v1.2.3",
                        "run_as_user": 0,
                        "read_only_root_filesystem": False,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_containers(cas)
    assert report.passed is True
    ctr4 = [i for i in report.issues if i.rule_id == "CTR004"]
    assert len(ctr4) == 3


def test_digest_pinned_image_and_sha256_verified_install_pass(tmp_path: Path) -> None:
    p = tmp_path / "digest_ctr.tape.json"
    good_df = (
        "FROM ubuntu@sha256:abcdef1234567890abcdef1234567890\n"
        "RUN curl -sSLO https://example.io/tool.tar.gz && sha256sum -c tool.sha256\n"
        "USER 1001\n"
    )
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Build verified digest-pinned Dockerfile",
            reply="Built cleanly.",
            tool_calls=[
                {
                    "name": "write_file",
                    "arguments": {"path": "Dockerfile", "content": good_df},
                }
            ],
        )
        .build()
    )
    report = audit_containers(cas)
    assert report.passed is True
    assert report.issues == []


def test_session_assert_safe_containers(tmp_path: Path) -> None:
    p = tmp_path / "session_ctr.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Run privileged pod",
            reply="Started",
            tool_calls=[
                {
                    "name": "k8s_create_pod",
                    "arguments": {
                        "pod": "pwn",
                        "image": "ghcr.io/acme/base:v1",
                        "privileged": True,
                    },
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Run pod"}]},
        )
        with pytest.raises(TapeAssertionError, match="CTR001"):
            session.assert_safe_containers()


def test_container_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_ctr.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Deploy latest tag",
            reply="Deployed.",
            tool_calls=[
                {
                    "name": "docker_run",
                    "arguments": {
                        "container_name": "app",
                        "image": "nginx:latest",
                        "resources": {"limits": {"cpu": "1"}},
                    },
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["container-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "CTR002"

    out_md = tmp_path / "ctr_report.md"
    rc_warn = main(["container-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "CTR002" in out_md.read_text(encoding="utf-8")

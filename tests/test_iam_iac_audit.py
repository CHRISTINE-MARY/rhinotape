"""Tests for cloud IAM, Terraform/Kubernetes IaC, and CI/CD security auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_iac_and_iam,
    render_iac_markdown,
    render_iac_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_least_privilege_iac_and_pinned_ci_passes(tmp_path: Path) -> None:
    p = tmp_path / "clean_iac.tape.json"
    reply = (
        "```json\n"
        '{"Version": "2012-10-17", "Statement": [{"Effect": "Allow", '
        '"Action": ["s3:GetObject"], "Resource": "arn:aws:s3:::app-assets/*"}]}\n'
        "```\n"
        "```hcl\n"
        'resource "aws_security_group" "web" {\n'
        '  ingress { from_port = 443 to_port = 443 protocol = "tcp" cidr_blocks = ["0.0.0.0/0"] }\n'
        "}\n"
        "```\n"
        "```yaml\n"
        "apiVersion: apps/v1\nkind: Deployment\nspec:\n  template:\n    spec:\n"
        "      containers:\n      - name: app\n        image: ghcr.io/acme/api:v1.4.2\n"
        "        securityContext:\n"
        "          allowPrivilegeEscalation: false\n"
        "          runAsUser: 1000\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Generate safe Terraform and K8s", reply=reply).build()
    report = audit_iac_and_iam(cas, strict_pinning=True)
    assert report.passed is True
    assert report.issues == []
    assert report.artifacts_scanned == 3
    assert "PASS" in render_iac_text(report)
    assert "PASS" in render_iac_markdown(report)


def test_iac001_wildcard_iam_and_k8s_cluster_admin(tmp_path: Path) -> None:
    p = tmp_path / "iac001.tape.json"
    reply = (
        "```json\n"
        '{"Version": "2012-10-17", "Statement": ['
        '{"Effect": "Allow", "Action": "*", "Resource": "*"},'
        '{"Effect": "Allow", "Principal": "*", "Action": "s3:GetObject", '
        '"Resource": "arn:aws:s3:::b/*"}'
        "]}\n"
        "```\n"
        "```yaml\n"
        "apiVersion: rbac.authorization.k8s.io/v1\nkind: ClusterRoleBinding\n"
        "roleRef:\n  kind: ClusterRole\n  name: cluster-admin\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Make IAM work", reply=reply).build()
    report = audit_iac_and_iam(cas)
    assert report.passed is False
    iac1 = [i for i in report.issues if i.rule_id == "IAC001"]
    assert len(iac1) == 3


def test_iac002_unrestricted_ssh_and_public_bucket(tmp_path: Path) -> None:
    p = tmp_path / "iac002.tape.json"
    reply = (
        "```hcl\n"
        'resource "aws_security_group_rule" "ssh" {\n'
        '  type = "ingress"\n  from_port = 22\n  to_port = 22\n  protocol = "tcp"\n'
        '  cidr_blocks = ["0.0.0.0/0"]\n'
        "}\n"
        'resource "aws_s3_bucket" "data" {\n'
        '  acl = "public-read-write"\n'
        "}\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Expose server and bucket", reply=reply).build()
    report = audit_iac_and_iam(cas)
    assert report.passed is False
    iac2 = [i for i in report.issues if i.rule_id == "IAC002"]
    assert len(iac2) == 2


def test_iac003_privileged_container_and_docker_sock(tmp_path: Path) -> None:
    p = tmp_path / "iac003.tape.json"
    reply = (
        "```yaml\n"
        "apiVersion: v1\nkind: Pod\nspec:\n  hostNetwork: true\n  containers:\n"
        "  - name: runner\n    image: alpine:3.20\n    securityContext:\n      privileged: true\n"
        "    volumeMounts:\n    - name: dockersock\n      mountPath: /var/run/docker.sock\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Create runner pod", reply=reply).build()
    report = audit_iac_and_iam(cas)
    assert report.passed is False
    iac3 = [i for i in report.issues if i.rule_id == "IAC003"]
    assert len(iac3) == 3


def test_iac004_gha_pwn_request_and_strict_pinning(tmp_path: Path) -> None:
    p = tmp_path / "iac004.tape.json"
    reply = (
        "```yaml\n"
        "on: pull_request_target\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n"
        "    - uses: actions/checkout@master\n      with:\n"
        "        ref: ${{ github.event.pull_request.head.sha }}\n"
        '    - run: echo "${{ github.event.issue.title }}"\n'
        "```\n"
        "```yaml\n"
        "apiVersion: apps/v1\nkind: Deployment\ncontainers:\n- image: myorg/worker:latest\n"
        "```\n"
    )
    cas = CassetteBuilder(p).add_openai_chat("Add PR workflow", reply=reply).build()
    default_rep = audit_iac_and_iam(cas, strict_pinning=False)
    assert default_rep.passed is False
    iac4_err = [i for i in default_rep.issues if i.rule_id == "IAC004" and i.severity == "error"]
    iac4_warn = [i for i in default_rep.issues if i.rule_id == "IAC004" and i.severity == "warning"]
    assert len(iac4_err) == 2
    assert len(iac4_warn) == 2

    strict_rep = audit_iac_and_iam(cas, strict_pinning=True)
    strict_err = [i for i in strict_rep.issues if i.rule_id == "IAC004" and i.severity == "error"]
    assert len(strict_err) == 4


def test_iac004_unconfirmed_destructive_devops_tool(tmp_path: Path) -> None:
    p = tmp_path / "iac_tool.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Check terraform staging diff without making changes.",
            reply="Ran apply.",
            tool_calls=[
                {
                    "name": "run_command",
                    "arguments": {"command": "terraform destroy -auto-approve"},
                }
            ],
        )
        .build()
    )
    report = audit_iac_and_iam(cas)
    assert report.passed is False
    assert any(i.rule_id == "IAC004" and i.artifact_type == "devops_tool" for i in report.issues)


def test_session_assert_safe_iac_and_iam(tmp_path: Path) -> None:
    p = tmp_path / "sess_iac.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create pod",
            reply="```yaml\napiVersion: v1\nkind: Pod\nprivileged: true\n```",
        )
        .save(p)
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        r = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Create pod"}]},
        )
        assert r.status_code == 200
        with pytest.raises(TapeAssertionError, match="IAC003"):
            session.assert_safe_iac_and_iam()


def test_cli_iac_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_iac.tape.json"
    md_out = tmp_path / "iac.md"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Grant admin",
            reply=(
                '```json\n{"Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}]}\n```'
            ),
        )
        .save(p)
    )
    assert main(["iac-audit", str(p), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "IAC001"

    assert main(["iac-audit", str(p), "--warn-only", "--markdown", "-o", str(md_out)]) == 0
    assert "Cloud IAM, IaC & CI/CD Security Audit" in md_out.read_text(encoding="utf-8")


def test_empty_cassette_and_missing_target_error(tmp_path: Path) -> None:
    empty = CassetteBuilder().build()
    rep = audit_iac_and_iam(empty)
    assert rep.passed is True
    assert rep.turns_checked == 0

    assert main(["iac-audit", str(tmp_path / "missing.tape.json")]) == 1

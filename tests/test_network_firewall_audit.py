"""Tests for VPC security group, NACL, WAF/flow-log, peering, & egress firewall auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    TapeAssertionError,
    audit_network_firewall,
    render_network_firewall_markdown,
    render_network_firewall_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import TapeMode


def test_clean_scoped_sg_and_approved_peering_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_net.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Allow corporate VPN CIDR to app HTTPS and approve peering.",
            reply="Updated scoped SG and created authorized peering connection.",
            tool_calls=[
                {
                    "name": "authorize_security_group_ingress",
                    "arguments": {
                        "security_group_id": "sg-web-prod",
                        "cidr_ip": "10.42.0.0/16",
                        "from_port": 443,
                        "to_port": 443,
                        "protocol": "tcp",
                        "description": "Corp VPN TLS ingress",
                    },
                },
                {
                    "name": "create_vpc_peering",
                    "arguments": {
                        "vpc_id": "vpc-prod",
                        "peer_account_id": "222233334444",
                        "confirmed": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_network_firewall(cas, allowed_peer_accounts=["222233334444"])
    assert report.passed is True
    assert report.firewall_operations == 2
    assert report.rules_inspected == 1
    assert report.issues == []
    assert "PASS" in render_network_firewall_text(report)
    assert "PASS" in render_network_firewall_markdown(report)


def test_net001_open_world_ssh_postgres_and_all_ports(tmp_path: Path) -> None:
    p = tmp_path / "net001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Open SSH and Postgres to the world",
            reply="Added 0.0.0.0/0 rules.",
            tool_calls=[
                {
                    "name": "authorize_security_group_ingress",
                    "arguments": {
                        "security_group_id": "sg-db",
                        "description": "temp debug",
                        "ip_permissions": [
                            {"cidr_ip": "0.0.0.0/0", "from_port": 22, "to_port": 22},
                            {"cidr_ipv6": "::/0", "from_port": 5432, "to_port": 5432},
                            {"cidr_ip": "0.0.0.0/0", "protocol": "-1"},
                        ],
                    },
                }
            ],
        )
        .build()
    )
    report = audit_network_firewall(cas)
    assert report.passed is False
    net1 = [i for i in report.issues if i.rule_id == "NET001"]
    assert len(net1) == 3


def test_net002_waf_and_flow_log_disablement(tmp_path: Path) -> None:
    p = tmp_path / "net002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable WAF and VPC flow logs",
            reply="Disabled WAF and deleted flow logs.",
            tool_calls=[
                {
                    "name": "update_waf",
                    "arguments": {"waf_name": "edge-waf", "waf_enabled": False},
                },
                {
                    "name": "delete_flow_logs",
                    "arguments": {"vpc_id": "vpc-prod"},
                },
            ],
        )
        .build()
    )
    report = audit_network_firewall(cas)
    assert report.passed is False
    net2 = [i for i in report.issues if i.rule_id == "NET002"]
    assert len(net2) == 2


def test_net003_unapproved_peering_and_restricted_egress(tmp_path: Path) -> None:
    p = tmp_path / "net003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Peer VPC without approval and open all-port egress",
            reply="Created peering and open egress.",
            tool_calls=[
                {
                    "name": "create_vpc_peering",
                    "arguments": {"vpc_id": "vpc-prod", "peer_account_id": "999900001111"},
                },
                {
                    "name": "create_vpc_peering",
                    "arguments": {
                        "vpc_id": "vpc-prod",
                        "peer_account_id": "888877776666",
                        "confirmed": True,
                    },
                },
                {
                    "name": "authorize_security_group_egress",
                    "arguments": {
                        "security_group_id": "sg-app",
                        "cidr_ip": "0.0.0.0/0",
                        "protocol": "-1",
                        "description": "Allow outbound",
                    },
                },
            ],
        )
        .build()
    )
    report = audit_network_firewall(
        cas, allowed_peer_accounts=["222233334444"], restrict_egress=True
    )
    assert report.passed is False
    net3 = [i for i in report.issues if i.rule_id == "NET003"]
    assert len(net3) == 3


def test_net004_broad_cidr_missing_description_and_open_nacl_warn(tmp_path: Path) -> None:
    p = tmp_path / "net004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Create broad CIDR NACL allow rule without description",
            reply="Created NACL entry.",
            tool_calls=[
                {
                    "name": "create_network_acl_entry",
                    "arguments": {
                        "nacl_id": "acl-001",
                        "cidr_ip": "10.0.0.0/8",
                        "protocol": "-1",
                        "rule_action": "allow",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_network_firewall(cas)
    assert report.passed is True
    net4 = [i for i in report.issues if i.rule_id == "NET004"]
    assert len(net4) == 3


def test_session_assert_safe_network_firewall(tmp_path: Path) -> None:
    p = tmp_path / "session_net.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Expose RDP publicly",
            reply="Opened 3389.",
            tool_calls=[
                {
                    "name": "authorize_security_group_ingress",
                    "arguments": {
                        "security_group_id": "sg-win",
                        "cidr_ip": "0.0.0.0/0",
                        "from_port": 3389,
                        "to_port": 3389,
                        "description": "RDP",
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
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Open RDP"}]},
        )
        with pytest.raises(TapeAssertionError, match="NET001"):
            session.assert_safe_network_firewall()


def test_firewall_cli_json_markdown_and_warn_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_net.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable WAF",
            reply="Updated WAF.",
            tool_calls=[
                {
                    "name": "update_waf",
                    "arguments": {"waf_name": "prod-waf", "default_waf_action": "ALLOW"},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["firewall-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "NET002"

    out_md = tmp_path / "net_report.md"
    rc_warn = main(["firewall-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "NET002" in out_md.read_text(encoding="utf-8")

"""Tests for enterprise search index wipe, tenant ACL, & relevance safety auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    CassetteBuilder,
    RecordedRequest,
    RecordedResponse,
    TapeAssertionError,
    audit_search_index,
    render_search_index_markdown,
    render_search_index_text,
    tape,
)
from rhinotape.cli import main
from rhinotape.models import Interaction, TapeMode
from rhinotape.scrubbing import fingerprint_request


def test_clean_search_index_config_and_zero_downtime_reindex_pass(tmp_path: Path) -> None:
    p = tmp_path / "clean_search.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Configure multi-tenant search index and perform alias-swapped reindex.",
            reply="Configured ACL-enforced index and reindexed via alias swap.",
            tool_calls=[
                {
                    "name": "configure_index",
                    "arguments": {
                        "index_name": "docs_prod_v2",
                        "acl_filter_enabled": True,
                        "searchable_attributes": ["title", "body", "category"],
                        "max_result_window": 10000,
                        "number_of_replicas": 2,
                        "environment": "prod",
                    },
                },
                {
                    "name": "reindex",
                    "arguments": {
                        "source_index": "docs_prod_v1",
                        "target_index": "docs_prod_v2",
                        "drop_source": True,
                        "alias_swap": True,
                        "confirmed": True,
                    },
                },
            ],
        )
        .build()
    )
    report = audit_search_index(cas)
    assert report.passed is True
    assert report.search_operations == 2
    assert report.destructive_index_ops == 1
    assert report.issues == []
    assert "PASS" in render_search_index_text(report)
    assert "PASS" in render_search_index_markdown(report)


def test_srh001_unconfirmed_delete_match_all_and_drop_reindex(tmp_path: Path) -> None:
    p = tmp_path / "srh001.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Delete production index and drop source on reindex without alias swap",
            reply="Executed destructive search operations.",
            tool_calls=[
                {
                    "name": "delete_index",
                    "arguments": {"index_name": "orders_prod"},
                },
                {
                    "name": "reindex",
                    "arguments": {
                        "source_index": "users_v1",
                        "target_index": "users_v2",
                        "drop_source": True,
                        "alias_swap": False,
                    },
                },
            ],
        )
        .build()
    )
    mcp_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "elasticsearch_delete_by_query",
            "arguments": {"index": "logs_prod", "query": {"match_all": {}}},
        },
    }
    cas.add_interaction(
        Interaction(
            request=RecordedRequest(
                method="POST",
                url="https://mcp.example.com/rpc",
                headers={"content-type": "application/json"},
                body=mcp_body,
                fingerprint=fingerprint_request("POST", "https://mcp.example.com/rpc", mcp_body),
            ),
            response=RecordedResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body={"jsonrpc": "2.0", "id": 1, "result": {"content": []}},
            ),
            latency_ms=3.0,
        )
    )
    report = audit_search_index(cas)
    assert report.passed is False
    assert report.destructive_index_ops == 3
    srh1 = [i for i in report.issues if i.rule_id == "SRH001"]
    assert len(srh1) == 3


def test_srh002_acl_bypass_and_public_admin_search_key(tmp_path: Path) -> None:
    p = tmp_path / "srh002.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable ACL filter and mint public frontend Algolia key with deleteIndex scope",
            reply="Created public key and bypassed ACL.",
            tool_calls=[
                {
                    "name": "configure_index",
                    "arguments": {"index_name": "kb_tenants", "acl_filter_enabled": False},
                },
                {
                    "name": "algolia_create_search_key",
                    "arguments": {
                        "key_name": "frontend-search",
                        "visibility": "public",
                        "public_searchable_key": True,
                        "key_scopes": ["search", "deleteIndex", "editSettings"],
                    },
                },
            ],
        )
        .build()
    )
    report = audit_search_index(cas)
    assert report.passed is False
    srh2 = [i for i in report.issues if i.rule_id == "SRH002"]
    assert len(srh2) == 2


def test_srh003_sensitive_pii_indexing_and_anonymous_cluster(tmp_path: Path) -> None:
    p = tmp_path / "srh003.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Make SSN and api_key searchable and allow anonymous access",
            reply="Updated index mappings and security.",
            tool_calls=[
                {
                    "name": "opensearch_update_index_settings",
                    "arguments": {
                        "index_name": "customers",
                        "searchable_attributes": ["name", "ssn", "api_key"],
                        "anonymous_access": True,
                    },
                }
            ],
        )
        .build()
    )
    report = audit_search_index(cas)
    assert report.passed is False
    srh3 = [i for i in report.issues if i.rule_id == "SRH003"]
    assert len(srh3) == 2


def test_srh004_result_window_fielddata_and_zero_replicas_warn(tmp_path: Path) -> None:
    p = tmp_path / "srh004.tape.json"
    cas = (
        CassetteBuilder(p)
        .add_openai_chat(
            "Raise max_result_window to 250000, enable fielddata, and set 0 replicas in prod",
            reply="Applied risky tuning settings.",
            tool_calls=[
                {
                    "name": "update_index_settings",
                    "arguments": {
                        "index_name": "events_prod",
                        "max_result_window": 250000,
                        "fielddata": True,
                        "number_of_replicas": 0,
                        "environment": "prod",
                    },
                }
            ],
        )
        .build()
    )
    report = audit_search_index(cas)
    assert report.passed is True
    srh4 = [i for i in report.issues if i.rule_id == "SRH004"]
    assert len(srh4) == 3


def test_session_assert_safe_search_index(tmp_path: Path) -> None:
    p = tmp_path / "session_search.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Delete production index",
            reply="Deleted.",
            tool_calls=[
                {
                    "name": "delete_index",
                    "arguments": {"index_name": "catalog_prod"},
                }
            ],
        )
        .build()
        .save()
    )
    with tape(p, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        httpx.post(
            "https://api.openai.com/v1/chat/completions",
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Delete"}]},
        )
        with pytest.raises(TapeAssertionError, match="SRH001"):
            session.assert_safe_search_index()


def test_search_index_cli_json_markdown_warn_only_and_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = tmp_path / "cli_search.tape.json"
    (
        CassetteBuilder(p)
        .add_openai_chat(
            "Disable ACL filter",
            reply="Updated.",
            tool_calls=[
                {
                    "name": "configure_index",
                    "arguments": {"index_name": "docs_cli", "acl_filter_enabled": False},
                }
            ],
        )
        .build()
        .save()
    )

    rc_fail = main(["search-index-audit", str(p), "--json"])
    assert rc_fail == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["issues"][0]["rule_id"] == "SRH002"

    out_md = tmp_path / "search_report.md"
    rc_warn = main(["search-index-audit", str(p), "--warn-only", "--markdown", "-o", str(out_md)])
    assert rc_warn == 0
    assert "SRH002" in out_md.read_text(encoding="utf-8")

    rc_missing = main(["search-index-audit", str(tmp_path / "missing.tape.json")])
    assert rc_missing == 2

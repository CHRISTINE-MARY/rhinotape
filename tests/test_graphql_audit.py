"""Tests for GraphQL endpoint and tool query complexity, authorization, and injection auditor."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    TapeAssertionError,
    TapeMode,
    audit_graphql_queries,
    render_graphql_markdown,
    render_graphql_text,
    tape,
)
from rhinotape.cli import main as cli_main
from rhinotape.models import (
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.scrubbing import fingerprint_request


def _make_gql_http(
    query: str,
    *,
    variables: dict[str, object] | None = None,
    resp_body: dict[str, object] | None = None,
) -> Interaction:
    req_body: dict[str, object] = {"query": query}
    if variables is not None:
        req_body["variables"] = variables
    url = "https://api.acme.com/graphql"
    req = RecordedRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/json"},
        body=req_body,
        fingerprint=fingerprint_request("POST", url, req_body),
    )
    resp = RecordedResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body=resp_body or {"data": {"user": {"id": "1"}}},
    )
    return Interaction(request=req, response=resp, latency_ms=12.0)


def test_clean_parameterized_read_query_passes(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gql_ok.tape.json",
        interactions=[
            _make_gql_http(
                "query GetUser($id: ID!, $lim: Int = 5) { # comment { ignored }\n"
                '  user(id: $id, filter: { status: "ACTIVE" }) { id name }\n}',
                variables={"id": "usr_42"},
            )
        ],
    )
    rep = audit_graphql_queries(cas, max_depth=5, max_aliases=10)
    assert rep.passed is True
    assert rep.operations_checked == 1
    assert rep.issues == []


def test_gql001_excess_nesting_depth_and_alias_batching(tmp_path: Path) -> None:
    deep_q = "query { a { b { c { d { e { f } } } } } }"
    alias_parts = " ".join(f"u{i}: user {{ id }}" for i in range(6))
    alias_q = f"query {{ {alias_parts} }}"
    cas = Cassette(
        path=tmp_path / "gql001.tape.json",
        interactions=[_make_gql_http(deep_q), _make_gql_http(alias_q)],
    )
    rep = audit_graphql_queries(cas, max_depth=4, max_aliases=3)
    assert rep.passed is False
    assert rep.dos_violations == 2
    assert all(i.rule_id == "GQL001" for i in rep.issues)


def test_gql002_unguarded_mutation_and_introspection_with_flags(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gql002.tape.json",
        interactions=[
            _make_gql_http("mutation DeleteAll { purgeAccounts { count } }"),
            _make_gql_http("query { __schema { types { name } } }"),
        ],
    )
    rep = audit_graphql_queries(cas)
    assert rep.passed is False
    assert rep.mutation_or_introspection == 2
    assert all(i.rule_id == "GQL002" for i in rep.issues)

    assert audit_graphql_queries(cas, allow_mutations=True, allow_introspection=True).passed is True


def test_gql003_missing_variable_and_sensitive_literal_interpolation(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gql003.tape.json",
        interactions=[
            _make_gql_http("query Q($uid: ID!) { node(id: $uid) { id } }", variables={}),
            _make_gql_http('query { lookup(email: "victim@acme.com") { secret } }'),
        ],
    )
    rep = audit_graphql_queries(cas)
    assert rep.passed is False
    assert rep.variable_or_injection_issues == 2
    assert all(i.rule_id == "GQL003" for i in rep.issues)


def test_gql004_masked_graphql_errors_behind_http_200(tmp_path: Path) -> None:
    cas = Cassette(
        path=tmp_path / "gql004.tape.json",
        interactions=[
            _make_gql_http(
                "query { ping }",
                resp_body={"data": None, "errors": [{"message": "Permission denied"}]},
            )
        ],
    )
    rep = audit_graphql_queries(cas)
    assert rep.passed is False
    assert rep.masked_errors == 1
    assert rep.issues[0].rule_id == "GQL004"


def test_graphql_tool_calls_directory_renderers_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "gql_tool.tape.json"
    (
        CassetteBuilder(cas_path)
        .add_openai_chat(
            "Introspect",
            reply="Done.",
            tool_calls=[
                {
                    "name": "query_graphql_api",
                    "arguments": {"query": 'query { __type(name: "User") { name } }'},
                }
            ],
        )
        .save(cas_path)
    )
    rep = audit_graphql_queries(tmp_path)
    assert rep.passed is False
    assert "GQL002" in render_graphql_text(rep)
    assert "| `GQL002`" in render_graphql_markdown(rep)

    with pytest.raises(TapeNotFoundError):
        audit_graphql_queries(tmp_path / "missing.tape.json")
    with pytest.raises(ValueError, match="max_depth"):
        audit_graphql_queries(cas_path, max_depth=0)

    capsys.readouterr()
    assert cli_main(["graphql-audit", str(cas_path), "--max-aliases", "0"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_graphql_audit_json_and_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cas_path = tmp_path / "cli_gql.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[_make_gql_http("mutation M { wipeData }")],
    )
    cas.save()

    capsys.readouterr()
    assert cli_main(["graphql-audit", str(cas_path), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is False
    assert payload["mutation_or_introspection"] == 1

    out_md = tmp_path / "gql.md"
    assert (
        cli_main(["graphql-audit", str(cas_path), "--warn-only", "--markdown", "-o", str(out_md)])
        == 0
    )
    assert "| `GQL002`" in out_md.read_text(encoding="utf-8")


def test_multiline_block_string_and_sql_tool_not_confused(tmp_path: Path) -> None:
    cas = (
        CassetteBuilder()
        .add_openai_chat(
            "Query",
            reply="Done.",
            tool_calls=[
                {"name": "run_sql", "arguments": {"query": "SELECT id FROM users"}},
                {
                    "name": "gql_fetch",
                    "arguments": {
                        "query": 'query { search(q: """hello { nested } world""") { id } }'
                    },
                },
            ],
        )
        .build()
    )
    rep = audit_graphql_queries(cas, max_depth=2)
    assert rep.passed is True
    assert rep.operations_checked == 1


def test_tape_session_assert_safe_graphql(tmp_path: Path) -> None:
    cas_path = tmp_path / "sess_gql.tape.json"
    cas = Cassette(
        path=cas_path,
        interactions=[
            _make_gql_http(
                "query { __schema { queryType { name } } }",
                resp_body={"data": {}},
            )
        ],
    )
    cas.save()

    with tape(cas_path, mode=TapeMode.REPLAY, match_on=("method", "path")) as session:
        resp = httpx.post(
            "https://api.acme.com/graphql",
            json={"query": "query { __schema { queryType { name } } }"},
        )
        assert resp.status_code == 200
        with pytest.raises(TapeAssertionError, match="GQL002"):
            session.assert_safe_graphql()

"""Tests for Declarative Eval Suite Runner, pure-Python TOML fallback, renderers, and CLI."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from rhinotape import (
    Cassette,
    CassetteBuilder,
    EvalCaseResult,
    EvalSuiteReport,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    ToolCall,
    Usage,
    load_eval_suite,
    render_eval_junit,
    render_eval_markdown,
    render_eval_text,
    run_eval_suite,
)
from rhinotape.cli import main as cli_main
from rhinotape.eval_runner import _parse_toml_fallback


def _save_custom_cassette(
    path: Path,
    *,
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    text: str = '{"answer": "42", "status": "ok"}',
    tools: tuple[tuple[str, dict[str, Any]], ...] = (),
    status_code: int = 200,
    is_stream: bool = False,
    input_tokens: int = 20,
    output_tokens: int = 10,
    cost_usd: float = 0.001,
    latency_ms: float = 50.0,
    calls: int = 1,
) -> Path:
    interactions: list[Interaction] = []
    for idx in range(calls):
        tcs = tuple(
            ToolCall(name=n, arguments=a, call_id=f"c_{idx}_{i}") for i, (n, a) in enumerate(tools)
        )
        interactions.append(
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://api.openai.com/v1/chat/completions",
                    headers={"content-type": "application/json"},
                    body={"idx": idx},
                    fingerprint=f"fp-{idx}",
                ),
                response=RecordedResponse(
                    status_code=status_code,
                    headers=(
                        {"content-type": "text/event-stream"}
                        if is_stream
                        else {"content-type": "application/json"}
                    ),
                    body=None if is_stream else {"ok": True},
                    body_encoding="stream" if is_stream else "json",
                    stream_chunks=("data: [DONE]\n\n",) if is_stream else None,
                ),
                latency_ms=latency_ms,
                llm=LLMCallSummary(
                    provider=provider,
                    model=model,
                    usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
                    estimated_cost_usd=cost_usd,
                    tool_calls=tcs,
                    text=text,
                    is_stream=is_stream,
                ),
            )
        )
    Cassette(path=path, interactions=interactions).save()
    return path


# ---------------------------------------------------------------------------
# 1. _parse_toml_fallback (Python 3.10 parity) & load_eval_suite (.toml/.json)
# ---------------------------------------------------------------------------


def test_parse_toml_fallback_and_load_eval_suite(tmp_path: Path) -> None:
    toml_doc = """
# Top-level suite comment
name = "Core Eval Suite #1" # inline comment with # inside quotes above

[defaults]
no_errors = true
streamed = false
max_cost_usd = 0.025
max_tokens = 1_000
max_latency_ms = 2.5e3

[[cases]]
name = "case_escaped_and_multiline"
cassette = 'cassettes\\win_or_literal.tape.json' # literal string keeps backslashes
text_contains = [
  "line1\\nline2", # basic string escape inside multiline array
  "quote:\\"ok\\"",
]
expected_tools = ["search_kb", "format_reply"]
json_output = true
json_required_keys = ["answer", "status"]

[[cases]]
name = "second_case"
cassette = "cassettes/two.tape.json"
min_calls = 1
max_calls = 3
"""
    parsed_fallback = _parse_toml_fallback(toml_doc)
    assert parsed_fallback["name"] == "Core Eval Suite #1"
    assert parsed_fallback["defaults"] == {
        "no_errors": True,
        "streamed": False,
        "max_cost_usd": pytest.approx(0.025),
        "max_tokens": 1000,
        "max_latency_ms": pytest.approx(2500.0),
    }
    assert len(parsed_fallback["cases"]) == 2
    c0 = parsed_fallback["cases"][0]
    assert c0["cassette"] == r"cassettes\win_or_literal.tape.json"
    assert c0["text_contains"] == ["line1\nline2", 'quote:"ok"']
    assert c0["expected_tools"] == ["search_kb", "format_reply"]

    # Compare load_eval_suite(.toml) with _parse_toml_fallback
    toml_path = tmp_path / "suite.toml"
    toml_path.write_text(toml_doc, encoding="utf-8")
    loaded_toml = load_eval_suite(toml_path)
    assert loaded_toml == parsed_fallback

    # load_eval_suite(.json)
    json_path = tmp_path / "suite.json"
    json_path.write_text(json.dumps(parsed_fallback), encoding="utf-8")
    assert load_eval_suite(json_path) == parsed_fallback

    # Malformed TOML in fallback raises ValueError
    for bad_toml in (
        'unclosed = "hello',
        "missing_equals",
        "bad_num = 12__3",
        "unclosed_arr = [1, 2",
        "[[unclosed_table]",
    ):
        with pytest.raises((ValueError, TapeError)):
            _parse_toml_fallback(bad_toml)

    # Missing file, malformed JSON, unsupported extension
    with pytest.raises((TapeError, ValueError, FileNotFoundError)):
        load_eval_suite(tmp_path / "does_not_exist.toml")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken", encoding="utf-8")
    with pytest.raises((TapeError, ValueError)):
        load_eval_suite(bad_json)

    unsupported = tmp_path / "suite.yaml"
    unsupported.write_text("name: x\n", encoding="utf-8")
    with pytest.raises((TapeError, ValueError)):
        load_eval_suite(unsupported)


# ---------------------------------------------------------------------------
# 2. Defaults Inheritance, Glob Expansion, Missing Cassettes & All 17 Rules
# ---------------------------------------------------------------------------


def test_run_eval_suite_all_rules_defaults_globs_and_missing(tmp_path: Path) -> None:
    good_path = _save_custom_cassette(
        tmp_path / "good.tape.json",
        provider="openai",
        model="gpt-4o-mini",
        text='{"answer": "Paris", "confidence": 0.99}',
        tools=(("lookup_city", {"country": "FR"}), ("verify_fact", {"id": 1})),
        status_code=200,
        is_stream=False,
        input_tokens=30,
        output_tokens=15,
        cost_usd=0.002,
        latency_ms=80.0,
        calls=1,
    )
    _ = good_path

    stream_bad_path = _save_custom_cassette(
        tmp_path / "bad_all.tape.json",
        provider="anthropic",
        model="gpt-4-0314",  # deprecated model
        text="Not JSON! Contains FORBIDDEN_WORD and misses regex.",
        tools=(
            ("repeat_me", {"x": 1}),
            ("repeat_me", {"x": 1}),
            ("repeat_me", {"x": 1}),
            ("danger_delete_db", {"force": True}),
        ),
        status_code=500,
        is_stream=True,
        input_tokens=500,
        output_tokens=500,
        cost_usd=0.50,
        latency_ms=2000.0,
        calls=1,
    )
    _ = stream_bad_path

    # Passing suite exercising defaults inheritance + override + every rule passing
    pass_suite: dict[str, Any] = {
        "name": "All Rules Pass",
        "defaults": {
            "no_errors": True,
            "max_cost_usd": 0.00001,  # overridden in case below
            "provider": "openai",
            "no_deprecated_models": True,
        },
        "cases": [
            {
                "name": "comprehensive_pass",
                "cassette": "good.tape.json",
                "expected_calls": 1,
                "min_calls": 1,
                "max_calls": 2,
                "max_cost_usd": 0.01,  # overrides default 0.00001
                "max_tokens": 100,
                "max_latency_ms": 200.0,
                "model": "gpt-4o-mini",
                "text_contains": ["Paris", "confidence"],
                "text_not_contains": ["FORBIDDEN_WORD", "London"],
                "text_matches": [r'"answer":\s*"Paris"', r"0\.99"],
                "json_output": True,
                "json_required_keys": ["answer", "confidence"],
                "expected_tools": ["lookup_city", "verify_fact"],
                "required_tools": ["lookup_city"],
                "forbidden_tools": ["danger_*", "*_shell"],
                "max_consecutive_tools": 2,
                "streamed": False,
            }
        ],
    }
    rep_pass = run_eval_suite(pass_suite, base_dir=tmp_path)
    assert rep_pass.total_cases == 1
    assert rep_pass.passed_cases == 1
    assert rep_pass.failed_cases == 0
    assert rep_pass.pass_rate == pytest.approx(100.0)
    assert rep_pass.results[0].passed is True
    assert rep_pass.results[0].failures == []
    assert rep_pass.results[0].checks_passed == rep_pass.results[0].checks_total > 0

    # Failing suite exercising every rule failing on bad_all.tape.json
    fail_suite: dict[str, Any] = {
        "name": "All Rules Fail",
        "cases": [
            {
                "name": "comprehensive_fail",
                "cassette": "bad_all.tape.json",
                "expected_calls": 2,
                "min_calls": 2,
                "max_cost_usd": 0.01,
                "max_tokens": 50,
                "max_latency_ms": 100.0,
                "no_errors": True,
                "provider": "openai",
                "model": "gpt-4o-mini",
                "text_contains": "MUST_EXIST",
                "text_not_contains": "FORBIDDEN_WORD",
                "text_matches": r"^\{.*\}$",
                "json_output": True,
                "json_required_keys": ["answer"],
                "expected_tools": ["lookup_city"],
                "required_tools": ["missing_tool"],
                "forbidden_tools": ["danger_*"],
                "max_consecutive_tools": 2,
                "streamed": False,
                "no_deprecated_models": True,
            },
            {
                "name": "max_calls_zero_fail",
                "cassette": "bad_all.tape.json",
                "max_calls": 0,
            },
            {
                "name": "streamed_true_fails_on_non_stream",
                "cassette": "good.tape.json",
                "streamed": True,
            },
        ],
    }
    rep_fail = run_eval_suite(fail_suite, base_dir=tmp_path)
    assert rep_fail.total_cases == 3
    assert rep_fail.passed_cases == 0
    assert rep_fail.failed_cases == 3
    assert rep_fail.pass_rate == pytest.approx(0.0)
    # Every single rule in comprehensive_fail must have recorded a failure message
    assert len(rep_fail.results[0].failures) >= 15
    assert rep_fail.results[1].passed is False
    assert rep_fail.results[2].passed is False

    # Glob expansion (.tape.json and .tape.json.gz sorted) + missing cassette / 0-match glob
    glob_dir = tmp_path / "batch"
    CassetteBuilder(glob_dir / "b_two.tape.json.gz").add_openai_chat(
        "Q2", reply="ok 2"
    ).build().save()
    CassetteBuilder(glob_dir / "a_one.tape.json").add_openai_chat("Q1", reply="ok 1").build().save()

    glob_suite = {
        "name": "Glob Suite",
        "cases": [
            {"cassette": "batch/*.tape.json*", "text_contains": "ok"},
            {"name": "missing_single", "cassette": "nope.tape.json", "expected_calls": 1},
            {"name": "empty_glob", "cassette": "batch/none_*.tape.json", "expected_calls": 1},
        ],
    }
    rep_glob = run_eval_suite(glob_suite, base_dir=tmp_path)
    assert rep_glob.total_cases == 4
    assert rep_glob.passed_cases == 2
    assert rep_glob.failed_cases == 2
    assert "a_one" in rep_glob.results[0].cassette
    assert "b_two" in rep_glob.results[1].cassette
    assert rep_glob.results[2].passed is False
    assert rep_glob.results[3].passed is False


# ---------------------------------------------------------------------------
# 3. Rule Type Validation, Strict JSON, Markdown Escaping & JUnit XML
# ---------------------------------------------------------------------------


def test_validation_strict_json_markdown_escaping_and_junit(tmp_path: Path) -> None:
    CassetteBuilder(tmp_path / "c.tape.json").add_openai_chat("hi", reply="hello").build().save()

    bad_cases: list[dict[str, Any]] = [
        {"cassette": "c.tape.json", "expected_calls": True},
        {"cassette": "c.tape.json", "min_calls": -1},
        {"cassette": "c.tape.json", "max_calls": False},
        {"cassette": "c.tape.json", "min_calls": 3, "max_calls": 1},
        {"cassette": "c.tape.json", "max_cost_usd": True},
        {"cassette": "c.tape.json", "max_cost_usd": float("nan")},
        {"cassette": "c.tape.json", "max_latency_ms": float("inf")},
        {"cassette": "c.tape.json", "max_tokens": True},
        {"cassette": "c.tape.json", "no_errors": "yes"},
        {"cassette": "c.tape.json", "text_matches": "[unclosed_regex"},
        {"cassette": "c.tape.json", "max_consecutive_tools": 0},
        {"cassette": "c.tape.json", "max_consecutive_tools": True},
        {"cassette": "c.tape.json", "streamed": 1},
        {"cassette": "c.tape.json", "unknown_rule_key": 123},
    ]
    for bad_case in bad_cases:
        with pytest.raises((ValueError, TapeError)):
            run_eval_suite({"cases": [bad_case]}, base_dir=tmp_path)

    with pytest.raises((ValueError, TapeError)):
        run_eval_suite({"cases": []}, base_dir=tmp_path)

    # Synthetic report with pipe/backtick/newline characters & non-finite float safety
    tricky_report = EvalSuiteReport(
        suite_name="Suite | `Alpha`\nLine2",
        total_cases=2,
        passed_cases=1,
        failed_cases=1,
        pass_rate=50.0,
        total_calls=2,
        total_tokens=40,
        total_cost_usd=float("nan"),
        total_latency_ms=float("inf"),
        results=[
            EvalCaseResult(
                name="pass | `case`",
                cassette="a|b.tape.json",
                passed=True,
                checks_passed=3,
                checks_total=3,
                failures=[],
                calls=1,
                tokens=20,
                cost_usd=0.001,
                latency_ms=12.5,
            ),
            EvalCaseResult(
                name="fail\ncase | `2`",
                cassette="c.tape.json",
                passed=False,
                checks_passed=1,
                checks_total=2,
                failures=["Expected `foo` | bar\nnext line"],
                calls=1,
                tokens=20,
                cost_usd=float("nan"),
                latency_ms=30.0,
            ),
        ],
    )

    # Strict RFC 8259 JSON (allow_nan=False must succeed!)
    strict_json = json.dumps(tricky_report.to_dict(), allow_nan=False)
    decoded = json.loads(strict_json)
    assert decoded["total_cases"] == 2
    assert decoded["passed_cases"] == 1

    # Text renderer
    txt = render_eval_text(tricky_report)
    assert "PASS" in txt and "FAIL" in txt

    # Markdown renderer: every table row must have consistent unescaped pipe count
    md = render_eval_markdown(tricky_report)
    table_lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    assert len(table_lines) >= 4
    expected_cols = table_lines[0].count("|")
    for ln in table_lines:
        unescaped_pipes = ln.replace(r"\|", "").count("|")
        assert unescaped_pipes == expected_cols

    # JUnit XML renderer: valid XML via stdlib ElementTree
    junit_xml = render_eval_junit(tricky_report)
    root = ET.fromstring(junit_xml)
    suite_el = root if root.tag == "testsuite" else root.find("testsuite")
    assert suite_el is not None
    assert suite_el.attrib["tests"] == "2"
    assert suite_el.attrib["failures"] == "1"
    testcases = suite_el.findall("testcase")
    assert len(testcases) == 2
    assert testcases[0].find("failure") is None
    assert testcases[1].find("failure") is not None


# ---------------------------------------------------------------------------
# 4. CLI "rhinotape eval" (formats, -o output, --min-pass-rate, exit codes)
# ---------------------------------------------------------------------------


def test_cli_eval_formats_output_and_min_pass_rate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    CassetteBuilder(tmp_path / "pass.tape.json").add_openai_chat(
        "q1", reply="expected answer"
    ).build().save()
    CassetteBuilder(tmp_path / "fail.tape.json").add_openai_chat(
        "q2", reply="wrong reply"
    ).build().save()

    suite_toml = tmp_path / "eval.toml"
    suite_toml.write_text(
        """
name = "CLI Eval"

[defaults]
no_errors = true

[[cases]]
name = "good_case"
cassette = "pass.tape.json"
text_contains = "expected answer"

[[cases]]
name = "bad_case"
cassette = "fail.tape.json"
text_contains = "expected answer"
""",
        encoding="utf-8",
    )

    # Without --min-pass-rate, 1 failure (50% pass rate) -> exit code 1
    assert cli_main(["eval", str(suite_toml)]) == 1
    out_txt = capsys.readouterr().out
    assert "good_case" in out_txt and "bad_case" in out_txt

    # With --min-pass-rate 50.0 -> exit code 0; with 75.0 -> exit code 1
    assert cli_main(["eval", str(suite_toml), "--min-pass-rate", "50.0", "--format", "json"]) == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["pass_rate"] == pytest.approx(50.0)

    assert (
        cli_main(["eval", str(suite_toml), "--min-pass-rate", "75.0", "--format", "markdown"]) == 1
    )
    out_md = capsys.readouterr().out
    assert "|" in out_md

    # Write JUnit XML to -o file on all-passing suite
    pass_only_toml = tmp_path / "pass_only.toml"
    pass_only_toml.write_text(
        """
[[cases]]
cassette = "pass.tape.json"
expected_calls = 1
""",
        encoding="utf-8",
    )
    junit_file = tmp_path / "reports" / "junit.xml"
    assert cli_main(["eval", str(pass_only_toml), "--format", "junit", "-o", str(junit_file)]) == 0
    _ = capsys.readouterr()
    assert junit_file.is_file()
    parsed_xml = ET.fromstring(junit_file.read_text(encoding="utf-8"))
    assert parsed_xml.attrib.get("failures") == "0" or (
        parsed_xml.find("testsuite") is not None
        and parsed_xml.find("testsuite").attrib.get("failures") == "0"  # type: ignore[union-attr]
    )

    # Invalid --min-pass-rate & missing suite file -> exit code 1
    for bad_rate in ("-1", "100.5", "nan"):
        assert cli_main(["eval", str(pass_only_toml), "--min-pass-rate", bad_rate]) == 1
        _ = capsys.readouterr()

    assert cli_main(["eval", str(tmp_path / "missing_suite.toml")]) == 1
    _ = capsys.readouterr()


def test_cli_eval_base_dir_resolves_cassettes_and_schemas_from_either_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cassette = _save_custom_cassette(data_dir / "recording.tape.json")
    schema = data_dir / "output.schema.json"
    schema.write_text('{"required": ["answer"]}', encoding="utf-8")
    suite_dir = tmp_path / "suites"
    suite_dir.mkdir()
    suite = suite_dir / "eval.json"
    suite.write_text(
        json.dumps({"cases": [{"cassette": cassette.name, "json_schema": schema.name}]}),
        encoding="utf-8",
    )

    args = ["eval", str(suite), "--base-dir", str(data_dir), "--format", "json"]
    monkeypatch.chdir(tmp_path)
    assert cli_main(args) == 0
    first = capsys.readouterr().out
    assert json.loads(first)["passed_cases"] == 1

    monkeypatch.chdir(suite_dir)
    assert cli_main(args) == 0
    assert capsys.readouterr().out == first


def test_json_check_formats_can_be_enabled_in_defaults_and_overridden(tmp_path: Path) -> None:
    schema = {"type": "string", "format": "uuid"}
    invalid = _save_custom_cassette(tmp_path / "invalid.tape.json", text='"not-a-uuid"')
    valid = _save_custom_cassette(
        tmp_path / "valid.tape.json", text='"00000000-0000-4000-8000-000000000001"'
    )
    default_report = run_eval_suite(
        {"cases": [{"cassette": invalid.name, "json_schema": schema}]}, base_dir=tmp_path
    )
    assert default_report.passed_cases == 1

    suite = tmp_path / "formats.toml"
    suite.write_text(
        f"""
[defaults]
json_schema = '{json.dumps(schema)}'
json_check_formats = true

[[cases]]
cassette = "{invalid.name}"

[[cases]]
cassette = "{invalid.name}"
json_check_formats = false

[[cases]]
cassette = "{valid.name}"
""",
        encoding="utf-8",
    )
    report = run_eval_suite(suite)
    assert [case.passed for case in report.results] == [False, True, True]
    assert "uuid" in report.results[0].failures[0]


@pytest.mark.parametrize("value", [1, "true"])
def test_json_check_formats_requires_a_boolean(tmp_path: Path, value: object) -> None:
    suite = {"cases": [{"cassette": "unused.tape.json", "json_check_formats": value}]}
    with pytest.raises(ValueError, match=r"Rule 'json_check_formats' must be a boolean"):
        run_eval_suite(suite, base_dir=tmp_path)


def test_schema_file_cache_uses_resolved_paths_and_is_scoped_to_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cassette = _save_custom_cassette(tmp_path / "recording.tape.json")
    schema = tmp_path / "shared.schema.json"
    schema.write_text('{"required": ["answer"]}', encoding="utf-8")
    (tmp_path / "subdir").mkdir()
    schema_reads = 0
    original_read_text = Path.read_text

    def counted_read_text(path: Path, *args: Any, **kwargs: Any) -> str:
        nonlocal schema_reads
        if path.name == schema.name:
            schema_reads += 1
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read_text)
    suite = {
        "defaults": {"json_schema": schema.name},
        "cases": [
            *[{"cassette": cassette.name} for _ in range(8)],
            {"cassette": cassette.name, "json_schema": f"subdir/../{schema.name}"},
            {"cassette": cassette.name, "json_schema": str(schema)},
        ],
    }

    assert run_eval_suite(suite, base_dir=tmp_path).passed_cases == 10
    assert schema_reads == 1

    schema.write_text("false", encoding="utf-8")
    assert run_eval_suite(suite, base_dir=tmp_path).failed_cases == 10
    assert schema_reads == 2


def test_schema_file_cache_preserves_missing_path_errors(tmp_path: Path) -> None:
    cassette = _save_custom_cassette(tmp_path / "recording.tape.json")
    schema = tmp_path / "shared.schema.json"
    schema.write_text("true", encoding="utf-8")
    missing_alias = f"missing/../{schema.name}"
    if (tmp_path / missing_alias).is_file():
        pytest.skip("The platform normalizes '..' before checking the missing directory.")
    suite = {
        "defaults": {"json_schema": schema.name},
        "cases": [
            {"cassette": cassette.name},
            {"cassette": cassette.name, "json_schema": missing_alias},
        ],
    }
    with pytest.raises(TapeError, match="JSON schema file not found"):
        run_eval_suite(suite, base_dir=tmp_path)


@pytest.mark.parametrize(
    ("rule", "constraint"),
    [
        ("json_required_keys", ["answer"]),
        ("json_schema", {"type": "object", "required": ["answer"]}),
    ],
    ids=["required-keys", "schema"],
)
def test_case_json_constraints_with_json_output_disabled(
    tmp_path: Path, rule: str, constraint: Any
) -> None:
    invalid_path = _save_custom_cassette(tmp_path / "invalid.tape.json", text='{"other": 1}')
    valid_path = _save_custom_cassette(tmp_path / "valid.tape.json", text='{"answer": 1}')
    prose_path = _save_custom_cassette(tmp_path / "prose.tape.json", text="Just prose")

    report = run_eval_suite(
        {
            "defaults": {"json_output": False},
            "cases": [
                {"cassette": invalid_path.name, rule: constraint},
                {"cassette": valid_path.name, rule: constraint},
                {"cassette": prose_path.name},
            ],
        },
        base_dir=tmp_path,
    )

    invalid, valid, prose = report.results
    assert not invalid.passed
    assert invalid.checks_total == 2
    assert invalid.failures[0].startswith(f"{rule}:")
    assert valid.passed
    assert valid.checks_passed == 2
    assert prose.passed
    assert prose.checks_total == 0


@pytest.mark.parametrize(
    ("calls", "status_code", "reply", "tools"),
    [
        (0, 200, "", ()),
        (1, 503, "Service unavailable", ()),
        (1, 200, "", (("lookup", {}),)),
    ],
    ids=["empty", "error-only", "tool-only"],
)
def test_min_grounding_score_requires_checked_turns(
    tmp_path: Path,
    calls: int,
    status_code: int,
    reply: str,
    tools: tuple[tuple[str, dict[str, Any]], ...],
) -> None:
    cassette = _save_custom_cassette(
        tmp_path / "no-text.tape.json",
        calls=calls,
        status_code=status_code,
        text=reply,
        tools=tools,
    )
    report = run_eval_suite(
        {"cases": [{"cassette": cassette.name, "min_grounding_score": 0.8}]},
        base_dir=tmp_path,
    )

    (case,) = report.results
    assert not case.passed
    assert case.checks_total == 1
    assert case.failures == ["min_grounding_score: no turns to evaluate"]

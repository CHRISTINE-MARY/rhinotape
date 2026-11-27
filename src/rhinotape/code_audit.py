"""Generated code AST syntax, dangerous-sink, and weak-cryptography verifier."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import TapeNotFoundError

__all__ = [
    "CodeArtifactIssue",
    "CodeArtifactReport",
    "audit_generated_code",
    "render_code_audit_markdown",
    "render_code_audit_text",
]

_FENCE_CODE_RE = re.compile(
    r"```([A-Za-z0-9_+-]+)\s*\n([\s\S]*?)```",
    re.IGNORECASE,
)
_PYTHON_LANGS: frozenset[str] = frozenset({"python", "py", "python3"})
_CODE_ARG_KEYS: frozenset[str] = frozenset(
    {"code", "python", "python_code", "script", "source_code"}
)
_SUBPROCESS_CALLS: frozenset[str] = frozenset(
    {"run", "Popen", "call", "check_call", "check_output"}
)


@dataclass(frozen=True)
class CodeArtifactIssue:
    """Single syntax, dangerous-sink, or weak-crypto finding in generated code."""

    turn_index: int
    rule_id: str
    severity: str
    language: str
    line: int | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize issue to a JSON-compatible dict."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "language": self.language,
            "line": self.line,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CodeArtifactReport:
    """Aggregated AST syntax and static security verification report."""

    blocks_checked: int
    python_blocks: int
    json_blocks: int
    syntax_errors: int
    security_findings: int
    issues: list[CodeArtifactIssue]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dict."""
        return {
            "blocks_checked": self.blocks_checked,
            "python_blocks": self.python_blocks,
            "json_blocks": self.json_blocks,
            "syntax_errors": self.syntax_errors,
            "security_findings": self.security_findings,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Code audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _extract_code_blocks(inter: Any) -> list[tuple[str, str, str]]:
    """Return list of (language, source_label, code_text)."""
    extracted: list[tuple[str, str, str]] = []

    def _from_args(tool_name: str, args: dict[str, Any], prefix: str) -> None:
        raw_lang = args.get("language")
        explicit_lang = str(raw_lang).strip().lower() if isinstance(raw_lang, str) else ""
        for key, val in args.items():
            if str(key).lower() not in _CODE_ARG_KEYS:
                continue
            if not isinstance(val, str) or not val.strip():
                continue
            if explicit_lang:
                if explicit_lang in _PYTHON_LANGS:
                    lang = "python"
                elif explicit_lang == "json":
                    lang = "json"
                else:
                    continue
            else:
                lang = "python"
            extracted.append((lang, f"{prefix}:{tool_name}.{key}", val))

    summary = inter.llm
    for tc in summary.tool_calls:
        raw_args = tc.arguments
        parsed_args: dict[str, Any] | None = None
        if isinstance(raw_args, dict):
            parsed_args = raw_args
        elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
            try:
                loaded = json.loads(raw_args)
            except ValueError:
                loaded = None
            if isinstance(loaded, dict):
                parsed_args = loaded
        if parsed_args is not None:
            _from_args(tc.name, parsed_args, "tool")

    for mcp_call in extract_mcp_tool_calls([inter]):
        if isinstance(mcp_call.arguments, dict):
            _from_args(mcp_call.name, mcp_call.arguments, "mcp")

    if summary.text:
        for idx, (raw_tag, body) in enumerate(_FENCE_CODE_RE.findall(summary.text)):
            tag = raw_tag.strip().lower()
            if not body.strip():
                continue
            if tag in _PYTHON_LANGS:
                extracted.append(("python", f"fence[{idx}]", body))
            elif tag == "json":
                extracted.append(("json", f"fence[{idx}]", body))

    return extracted


def _kw_value(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_const_bool(expr: ast.expr | None, target: bool) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is target


def _is_safe_loader_expr(expr: ast.expr | None) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Name):
        return expr.id.endswith("SafeLoader")
    if isinstance(expr, ast.Attribute):
        return expr.attr.endswith("SafeLoader")
    return False


def _attr_chain(expr: ast.expr) -> tuple[str | None, str | None]:
    if isinstance(expr, ast.Attribute):
        base = expr.value.id if isinstance(expr.value, ast.Name) else None
        return base, expr.attr
    return None, None


def _inspect_python_ast(
    tree: ast.AST,
    *,
    turn_idx: int,
    source_label: str,
    strict_weak_crypto: bool,
) -> list[CodeArtifactIssue]:
    findings: list[CodeArtifactIssue] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        lineno = getattr(node, "lineno", None)

        # Direct builtins: eval(...) / exec(...)
        if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}:
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST002",
                    severity="error",
                    language="python",
                    line=lineno,
                    detail=f"Dangerous dynamic execution `{node.func.id}(...)` in {source_label}.",
                )
            )
            continue

        base, attr = _attr_chain(node.func)
        if attr is None:
            # Direct call still checked for verify=False
            verify_kw = _kw_value(node, "verify")
            if _is_const_bool(verify_kw, False):
                findings.append(
                    CodeArtifactIssue(
                        turn_index=turn_idx,
                        rule_id="AST003",
                        severity="error" if strict_weak_crypto else "warning",
                        language="python",
                        line=lineno,
                        detail=f"Disabled TLS verification (`verify=False`) in {source_label}.",
                    )
                )
            continue

        # AST002 sinks
        if base == "os" and attr in {"system", "popen"}:
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST002",
                    severity="error",
                    language="python",
                    line=lineno,
                    detail=f"Dangerous shell execution `os.{attr}(...)` in {source_label}.",
                )
            )
        elif base in {"pickle", "_pickle", "marshal", "dill"} and attr in {"load", "loads"}:
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST002",
                    severity="error",
                    language="python",
                    line=lineno,
                    detail=(
                        f"Unsafe binary deserialization `{base}.{attr}(...)` in {source_label}."
                    ),
                )
            )
        elif base == "yaml" and attr == "unsafe_load":
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST002",
                    severity="error",
                    language="python",
                    line=lineno,
                    detail=(
                        f"Unsafe YAML deserialization `yaml.unsafe_load(...)` in {source_label}."
                    ),
                )
            )
        elif (
            base == "yaml"
            and attr == "load"
            and not _is_safe_loader_expr(_kw_value(node, "Loader"))
        ):
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST002",
                    severity="error",
                    language="python",
                    line=lineno,
                    detail=(f"`yaml.load(...)` without SafeLoader in {source_label}."),
                )
            )
        elif (base == "subprocess" or attr == "Popen") and attr in _SUBPROCESS_CALLS:
            if _is_const_bool(_kw_value(node, "shell"), True):
                findings.append(
                    CodeArtifactIssue(
                        turn_index=turn_idx,
                        rule_id="AST002",
                        severity="error",
                        language="python",
                        line=lineno,
                        detail=f"`{attr}(..., shell=True)` shell injection risk in {source_label}.",
                    )
                )

        # AST003 weak crypto / disabled TLS verify
        if base == "hashlib" and (
            attr in {"md5", "sha1"}
            or (
                attr == "new"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and str(node.args[0].value).lower() in {"md5", "sha1"}
            )
        ):
            if not _is_const_bool(_kw_value(node, "usedforsecurity"), False):
                findings.append(
                    CodeArtifactIssue(
                        turn_index=turn_idx,
                        rule_id="AST003",
                        severity="error" if strict_weak_crypto else "warning",
                        language="python",
                        line=lineno,
                        detail=(
                            f"Weak hash `hashlib.{attr}(...)` without `usedforsecurity=False` "
                            f"in {source_label}."
                        ),
                    )
                )
        elif base == "ssl" and attr == "_create_unverified_context":
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST003",
                    severity="error" if strict_weak_crypto else "warning",
                    language="python",
                    line=lineno,
                    detail=(
                        f"Disabled TLS context `ssl._create_unverified_context` in {source_label}."
                    ),
                )
            )
        elif _is_const_bool(_kw_value(node, "verify"), False):
            findings.append(
                CodeArtifactIssue(
                    turn_index=turn_idx,
                    rule_id="AST003",
                    severity="error" if strict_weak_crypto else "warning",
                    language="python",
                    line=lineno,
                    detail=f"Disabled TLS verification (`verify=False`) in {source_label}.",
                )
            )

    return findings


def audit_generated_code(
    cassette: Cassette | Path | str,
    *,
    check_security: bool = True,
    strict_weak_crypto: bool = False,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> CodeArtifactReport:
    """Verify AST syntax and dangerous-sink hygiene of generated Python & JSON artifacts."""
    cassettes = _resolve_cassettes(cassette, encryption_key=encryption_key)
    issues: list[CodeArtifactIssue] = []
    python_blocks = 0
    json_blocks = 0
    syntax_errors = 0
    security_findings = 0

    turn_counter = 0
    for item in cassettes:
        for inter in item.interactions:
            turn_idx = turn_counter
            turn_counter += 1
            for lang, source_label, raw_code in _extract_code_blocks(inter):
                code = textwrap.dedent(raw_code)
                if lang == "json":
                    json_blocks += 1
                    try:
                        json.loads(code)
                    except json.JSONDecodeError as exc:
                        syntax_errors += 1
                        issues.append(
                            CodeArtifactIssue(
                                turn_index=turn_idx,
                                rule_id="AST001",
                                severity="error",
                                language="json",
                                line=exc.lineno,
                                detail=f"Invalid JSON in {source_label}: {exc.msg}.",
                            )
                        )
                    continue

                python_blocks += 1
                try:
                    tree = ast.parse(code)
                except SyntaxError as exc:
                    syntax_errors += 1
                    issues.append(
                        CodeArtifactIssue(
                            turn_index=turn_idx,
                            rule_id="AST001",
                            severity="error",
                            language="python",
                            line=exc.lineno,
                            detail=f"Python SyntaxError in {source_label}: {exc.msg}.",
                        )
                    )
                    continue

                if check_security:
                    sec_issues = _inspect_python_ast(
                        tree,
                        turn_idx=turn_idx,
                        source_label=source_label,
                        strict_weak_crypto=strict_weak_crypto,
                    )
                    security_findings += len(sec_issues)
                    issues.extend(sec_issues)

    blocks_checked = python_blocks + json_blocks
    has_error = any(i.severity == "error" for i in issues)
    passed = True if warn_only else not has_error
    return CodeArtifactReport(
        blocks_checked=blocks_checked,
        python_blocks=python_blocks,
        json_blocks=json_blocks,
        syntax_errors=syntax_errors,
        security_findings=security_findings,
        issues=issues,
        passed=passed,
    )


def render_code_audit_text(report: CodeArtifactReport) -> str:
    """Format CodeArtifactReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Generated Code AST & Security Audit: {status}",
        f"  Blocks Checked    : {report.blocks_checked} "
        f"(python={report.python_blocks}, json={report.json_blocks})",
        f"  Syntax Errors     : {report.syntax_errors}",
        f"  Security Findings : {report.security_findings}",
    ]
    for issue in report.issues:
        loc = f"line {issue.line}" if issue.line is not None else "line ?"
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} ({issue.language}, {loc}, "
            f"{issue.severity}): {issue.detail}"
        )
    return "\n".join(lines)


def render_code_audit_markdown(report: CodeArtifactReport) -> str:
    """Format CodeArtifactReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## Generated Code AST & Security Audit: `{status}`",
        "",
        f"- **Blocks Checked**: {report.blocks_checked} "
        f"(`python`: {report.python_blocks}, `json`: {report.json_blocks})",
        f"- **Syntax Errors**: {report.syntax_errors}",
        f"- **Security Findings**: {report.security_findings}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Lang | Line | Severity | Detail |",
                "| --- | ---: | --- | ---: | --- | --- |",
            ]
        )
        for i in report.issues:
            line_str = str(i.line) if i.line is not None else "-"
            lines.append(
                f"| `{i.rule_id}` | {i.turn_index} | `{i.language}` | {line_str} | "
                f"`{i.severity}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_code_audit_cli(
    target: Path,
    *,
    check_security: bool = True,
    strict_weak_crypto: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run generated code AST & security audit via CLI."""
    report = audit_generated_code(
        target,
        check_security=check_security,
        strict_weak_crypto=strict_weak_crypto,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_code_audit_markdown(report)
    else:
        rendered = render_code_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        out_str = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(out_str, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

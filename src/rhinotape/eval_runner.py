"""Declarative LLM eval suite runner (.toml / .json) with text, Markdown, JSON & JUnit output."""

from __future__ import annotations

import fnmatch
import glob
import importlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import CASSETTE_EXTENSIONS, Cassette
from rhinotape.models import CorruptCassetteError, Interaction, TapeError, TapeNotFoundError
from rhinotape.parsers import strip_json_fence as _strip_json_fence
from rhinotape.pricing import get_deprecation_notice

__all__ = [
    "EvalCaseResult",
    "EvalSuiteReport",
    "load_eval_suite",
    "render_eval_junit",
    "render_eval_markdown",
    "render_eval_text",
    "run_eval_suite",
]

_BARE_KEY_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
_TOKEN_STOP_CHARS = frozenset({" ", "\t", "\r", "\n", ",", "]", "}", "#"})
_HEX_INT_RE = re.compile(r"^0x[0-9A-Fa-f](?:_?[0-9A-Fa-f])*$")
_OCT_INT_RE = re.compile(r"^0o[0-7](?:_?[0-7])*$")
_BIN_INT_RE = re.compile(r"^0b[01](?:_?[01])*$")
_DEC_INT_RE = re.compile(r"^[+-]?(?:0|[1-9](?:_?[0-9])*)$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:0|[1-9](?:_?[0-9])*)"
    r"(?:\.[0-9](?:_?[0-9])*(?:[eE][+-]?[0-9](?:_?[0-9])*)?|[eE][+-]?[0-9](?:_?[0-9])*)$"
)
_SPECIAL_FLOAT_RE = re.compile(r"^[+-]?(?:inf|nan)$")
_GLOB_CHARS = frozenset("*?[")
_XML_FORBIDDEN_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")

_ALLOWED_TOP_KEYS = frozenset({"name", "defaults", "cases"})
_ALLOWED_RULE_KEYS = frozenset(
    {
        "expected_calls",
        "min_calls",
        "max_calls",
        "max_cost_usd",
        "max_tokens",
        "max_latency_ms",
        "no_errors",
        "provider",
        "model",
        "text_contains",
        "text_not_contains",
        "text_matches",
        "json_output",
        "json_required_keys",
        "json_schema",
        "json_check_formats",
        "expected_tools",
        "required_tools",
        "forbidden_tools",
        "max_consecutive_tools",
        "streamed",
        "no_deprecated_models",
        "no_phantom_citations",
        "min_grounding_score",
    }
)
_ALLOWED_CASE_KEYS = _ALLOWED_RULE_KEYS | {"name", "cassette"}


def _safe_json_number(value: float, ndigits: int) -> float:
    if not math.isfinite(value):
        return 0.0
    return round(value, ndigits)


def _md_escape(text: str) -> str:
    single = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return single.replace("\\", "\\\\").replace("|", r"\|").replace("`", r"\`")


def _xml_safe(text: str) -> str:
    return _XML_FORBIDDEN_CTRL_RE.sub("\ufffd", text)


def _is_forbidden_toml_ctrl(ch: str, *, allow_newlines: bool) -> bool:
    code = ord(ch)
    if code == 0x7F:
        return True
    if code < 0x20:
        if ch == "\t":
            return False
        if allow_newlines and ch in ("\n", "\r"):
            return False
        return True
    return False


# ---------------------------------------------------------------------------
# Pure-Python TOML Fallback Parser (Python 3.10 zero-dependency parity)
# ---------------------------------------------------------------------------


class _TomlParser:
    def __init__(self, text: str) -> None:
        self._src = text.lstrip("\ufeff")
        self._len = len(self._src)
        self._pos = 0
        self._explicit_tables: set[int] = set()
        self._inline_tables: set[int] = set()
        self._dotted_tables: set[int] = set()
        self._static_arrays: set[int] = set()

    def _skip_inline_ws(self) -> None:
        while self._pos < self._len and self._src[self._pos] in (" ", "\t"):
            self._pos += 1

    def _skip_comment_body(self) -> None:
        # Advance past '#' and validate no forbidden control chars in comment
        self._pos += 1
        while self._pos < self._len and self._src[self._pos] != "\n":
            ch = self._src[self._pos]
            if ch == "\r":
                if self._pos + 1 >= self._len or self._src[self._pos + 1] != "\n":
                    raise ValueError("Bare carriage return in TOML comment.")
                self._pos += 1
                break
            if _is_forbidden_toml_ctrl(ch, allow_newlines=False):
                raise ValueError(f"Invalid control character in TOML comment at {self._pos}.")
            self._pos += 1

    def _skip_inline_ws_and_comment(self) -> None:
        self._skip_inline_ws()
        if self._pos < self._len and self._src[self._pos] == "#":
            self._skip_comment_body()

    def _skip_ws_comments_newlines(self) -> None:
        while self._pos < self._len:
            ch = self._src[self._pos]
            if ch in (" ", "\t", "\n"):
                self._pos += 1
            elif ch == "\r":
                if self._pos + 1 >= self._len or self._src[self._pos + 1] != "\n":
                    raise ValueError(f"Bare carriage return at offset {self._pos}.")
                self._pos += 2
            elif ch == "#":
                self._skip_comment_body()
            else:
                break

    def _expect_line_end(self) -> None:
        self._skip_inline_ws_and_comment()
        if self._pos < self._len:
            if self._src[self._pos] == "\r":
                if self._pos + 1 >= self._len or self._src[self._pos + 1] != "\n":
                    raise ValueError(f"Bare carriage return at offset {self._pos}.")
                self._pos += 2
            elif self._src[self._pos] == "\n":
                self._pos += 1
            else:
                raise ValueError(f"Unexpected trailing characters at offset {self._pos}.")

    def _consume_initial_multiline_newline(self) -> None:
        if self._pos < self._len and self._src[self._pos] == "\n":
            self._pos += 1
        elif self._src.startswith("\r\n", self._pos):
            self._pos += 2

    def _parse_basic_string(self, *, multiline: bool) -> str:
        if multiline:
            self._pos += 3
            self._consume_initial_multiline_newline()
        else:
            self._pos += 1

        chars: list[str] = []
        escapes = {
            "b": "\b",
            "t": "\t",
            "n": "\n",
            "f": "\f",
            "r": "\r",
            '"': '"',
            "\\": "\\",
        }
        while self._pos < self._len:
            if multiline and self._src.startswith('"""', self._pos):
                run = 0
                while self._pos + run < self._len and self._src[self._pos + run] == '"':
                    run += 1
                if run > 5:
                    raise ValueError("Too many consecutive quotes in multiline basic string.")
                extra = run - 3
                if extra > 0:
                    chars.append('"' * extra)
                self._pos += run
                return "".join(chars)

            ch = self._src[self._pos]
            if not multiline and ch == '"':
                self._pos += 1
                return "".join(chars)
            if not multiline and ch in ("\n", "\r"):
                raise ValueError("Unclosed basic string before end of line.")
            if ch == "\r":
                if self._pos + 1 >= self._len or self._src[self._pos + 1] != "\n":
                    raise ValueError("Bare carriage return in multiline basic string.")
                chars.append("\n")
                self._pos += 2
                continue
            if _is_forbidden_toml_ctrl(ch, allow_newlines=multiline):
                raise ValueError(f"Invalid control character in basic string at {self._pos}.")
            if ch == "\\":
                self._pos += 1
                if self._pos >= self._len:
                    raise ValueError("Trailing backslash in basic string.")
                esc = self._src[self._pos]
                if multiline and esc in (" ", "\t", "\r", "\n"):
                    while self._pos < self._len and self._src[self._pos] in (" ", "\t"):
                        self._pos += 1
                    if self._pos < self._len and self._src[self._pos] == "\n":
                        self._pos += 1
                    elif self._src.startswith("\r\n", self._pos):
                        self._pos += 2
                    else:
                        raise ValueError("Line-ending backslash must be followed by a newline.")
                    while self._pos < self._len:
                        if self._src[self._pos] in (" ", "\t", "\n"):
                            self._pos += 1
                        elif self._src.startswith("\r\n", self._pos):
                            self._pos += 2
                        else:
                            break
                    continue
                if esc in escapes:
                    chars.append(escapes[esc])
                    self._pos += 1
                elif esc in ("u", "U"):
                    width = 4 if esc == "u" else 8
                    self._pos += 1
                    hex_str = self._src[self._pos : self._pos + width]
                    if len(hex_str) != width or not all(
                        c in "0123456789ABCDEFabcdef" for c in hex_str
                    ):
                        raise ValueError(f"Incomplete or invalid unicode escape \\{esc}{hex_str}.")
                    code = int(hex_str, 16)
                    if code > 0x10FFFF or (0xD800 <= code <= 0xDFFF):
                        raise ValueError(f"Invalid unicode scalar value \\{esc}{hex_str}.")
                    chars.append(chr(code))
                    self._pos += width
                else:
                    raise ValueError(f"Unsupported string escape \\{esc}.")
            else:
                chars.append(ch)
                self._pos += 1
        raise ValueError("Unclosed basic string in TOML input.")

    def _parse_literal_string(self, *, multiline: bool) -> str:
        if multiline:
            self._pos += 3
            self._consume_initial_multiline_newline()
            chars: list[str] = []
            while self._pos < self._len:
                if self._src.startswith("'''", self._pos):
                    run = 0
                    while self._pos + run < self._len and self._src[self._pos + run] == "'":
                        run += 1
                    if run > 5:
                        raise ValueError("Too many consecutive quotes in multiline literal string.")
                    extra = run - 3
                    if extra > 0:
                        chars.append("'" * extra)
                    self._pos += run
                    return "".join(chars)
                ch = self._src[self._pos]
                if ch == "\r":
                    if self._pos + 1 >= self._len or self._src[self._pos + 1] != "\n":
                        raise ValueError("Bare carriage return in multiline literal string.")
                    chars.append("\n")
                    self._pos += 2
                    continue
                if _is_forbidden_toml_ctrl(ch, allow_newlines=True):
                    raise ValueError(f"Invalid control character in literal string at {self._pos}.")
                chars.append(ch)
                self._pos += 1
            raise ValueError("Unclosed multiline literal string in TOML input.")

        self._pos += 1
        start = self._pos
        while self._pos < self._len:
            ch = self._src[self._pos]
            if ch == "'":
                val = self._src[start : self._pos]
                self._pos += 1
                return val
            if ch in ("\n", "\r"):
                raise ValueError("Unclosed literal string before end of line.")
            if _is_forbidden_toml_ctrl(ch, allow_newlines=False):
                raise ValueError(f"Invalid control character in literal string at {self._pos}.")
            self._pos += 1
        raise ValueError("Unclosed literal string in TOML input.")

    def _parse_key_segment(self) -> str:
        self._skip_inline_ws()
        if self._pos >= self._len:
            raise ValueError("Expected key in TOML input.")
        ch = self._src[self._pos]
        if ch == '"':
            if self._src.startswith('"""', self._pos):
                raise ValueError("Multiline strings cannot be used as TOML keys.")
            return self._parse_basic_string(multiline=False)
        if ch == "'":
            if self._src.startswith("'''", self._pos):
                raise ValueError("Multiline strings cannot be used as TOML keys.")
            return self._parse_literal_string(multiline=False)
        start = self._pos
        while self._pos < self._len and self._src[self._pos] in _BARE_KEY_CHARS:
            self._pos += 1
        if self._pos == start:
            raise ValueError(f"Invalid key character {ch!r} at offset {self._pos}.")
        return self._src[start : self._pos]

    def _parse_key_path(self) -> list[str]:
        parts = [self._parse_key_segment()]
        while True:
            self._skip_inline_ws()
            if self._pos < self._len and self._src[self._pos] == ".":
                self._pos += 1
                parts.append(self._parse_key_segment())
            else:
                break
        return parts

    def _parse_array(self) -> list[Any]:
        self._pos += 1  # consume '['
        items: list[Any] = []
        while True:
            self._skip_ws_comments_newlines()
            if self._pos >= self._len:
                raise ValueError("Unclosed array '[' in TOML input.")
            if self._src[self._pos] == "]":
                self._pos += 1
                self._static_arrays.add(id(items))
                return items
            items.append(self._parse_value())
            self._skip_ws_comments_newlines()
            if self._pos >= self._len:
                raise ValueError("Unclosed array '[' in TOML input.")
            if self._src[self._pos] == ",":
                self._pos += 1
                continue
            if self._src[self._pos] == "]":
                self._pos += 1
                self._static_arrays.add(id(items))
                return items
            raise ValueError(f"Expected ',' or ']' in array at offset {self._pos}.")

    def _mark_inline_recursive(self, table: dict[str, Any]) -> None:
        self._inline_tables.add(id(table))
        for val in table.values():
            if isinstance(val, dict):
                self._mark_inline_recursive(val)

    def _parse_inline_table(self) -> dict[str, Any]:
        self._pos += 1  # consume '{'
        table: dict[str, Any] = {}
        self._skip_inline_ws()
        if self._pos < self._len and self._src[self._pos] == "}":
            self._pos += 1
            self._inline_tables.add(id(table))
            return table
        while True:
            key_parts = self._parse_key_path()
            self._skip_inline_ws()
            if self._pos >= self._len or self._src[self._pos] != "=":
                raise ValueError(f"Expected '=' in inline table at offset {self._pos}.")
            self._pos += 1
            self._skip_inline_ws()
            val = self._parse_value()
            self._assign_key_path(table, key_parts, val, inside_inline=True)
            self._skip_inline_ws()
            if self._pos >= self._len:
                raise ValueError("Unclosed inline table '{' in TOML input.")
            if self._src[self._pos] == ",":
                self._pos += 1
                self._skip_inline_ws()
                if self._pos < self._len and self._src[self._pos] == "}":
                    raise ValueError("Trailing comma is not permitted in TOML inline table.")
                continue
            if self._src[self._pos] == "}":
                self._pos += 1
                self._mark_inline_recursive(table)
                return table
            raise ValueError(f"Expected ',' or '}}' in inline table at offset {self._pos}.")

    def _parse_scalar_token(self) -> bool | int | float:
        start = self._pos
        while self._pos < self._len and self._src[self._pos] not in _TOKEN_STOP_CHARS:
            self._pos += 1
        token = self._src[start : self._pos]
        if not token:
            raise ValueError(f"Expected value at offset {self._pos}.")
        if token == "true":
            return True
        if token == "false":
            return False
        if _HEX_INT_RE.match(token):
            return int(token.replace("_", ""), 16)
        if _OCT_INT_RE.match(token):
            return int(token.replace("_", ""), 8)
        if _BIN_INT_RE.match(token):
            return int(token.replace("_", ""), 2)
        if _DEC_INT_RE.match(token):
            return int(token.replace("_", ""), 10)
        if _SPECIAL_FLOAT_RE.match(token):
            return float(token)
        if _FLOAT_RE.match(token):
            return float(token.replace("_", ""))
        raise ValueError(f"Invalid TOML literal {token!r}.")

    def _parse_value(self) -> Any:
        self._skip_inline_ws()
        if self._pos >= self._len:
            raise ValueError("Expected value before end of TOML input.")
        if self._src.startswith('"""', self._pos):
            return self._parse_basic_string(multiline=True)
        if self._src.startswith("'''", self._pos):
            return self._parse_literal_string(multiline=True)
        ch = self._src[self._pos]
        if ch == '"':
            return self._parse_basic_string(multiline=False)
        if ch == "'":
            return self._parse_literal_string(multiline=False)
        if ch == "[":
            return self._parse_array()
        if ch == "{":
            return self._parse_inline_table()
        return self._parse_scalar_token()

    def _resolve_table_header(self, root: dict[str, Any], parts: list[str]) -> dict[str, Any]:
        cur = root
        for seg in parts[:-1]:
            nxt = cur.get(seg)
            if nxt is None:
                created: dict[str, Any] = {}
                cur[seg] = created
                cur = created
            elif isinstance(nxt, dict):
                if id(nxt) in self._inline_tables:
                    raise ValueError(f"Cannot extend inline table {seg!r}.")
                cur = nxt
            elif (
                isinstance(nxt, list)
                and id(nxt) not in self._static_arrays
                and nxt
                and isinstance(nxt[-1], dict)
            ):
                cur = nxt[-1]
            else:
                raise ValueError(f"Conflicting TOML table definition at {seg!r}.")

        last = parts[-1]
        target = cur.get(last)
        if target is None:
            new_tbl: dict[str, Any] = {}
            cur[last] = new_tbl
            self._explicit_tables.add(id(new_tbl))
            return new_tbl
        if isinstance(target, dict):
            tid = id(target)
            if (
                tid in self._explicit_tables
                or tid in self._inline_tables
                or tid in self._dotted_tables
            ):
                raise ValueError(f"Duplicate or conflicting TOML table header [{'.'.join(parts)}].")
            self._explicit_tables.add(tid)
            return target
        raise ValueError(f"Conflicting TOML table definition at {last!r}.")

    def _resolve_array_of_tables_parent(
        self, root: dict[str, Any], parts: list[str]
    ) -> dict[str, Any]:
        cur = root
        for seg in parts:
            nxt = cur.get(seg)
            if nxt is None:
                created: dict[str, Any] = {}
                cur[seg] = created
                cur = created
            elif isinstance(nxt, dict):
                if id(nxt) in self._inline_tables or id(nxt) in self._dotted_tables:
                    raise ValueError(f"Cannot extend closed table {seg!r}.")
                cur = nxt
            elif (
                isinstance(nxt, list)
                and id(nxt) not in self._static_arrays
                and nxt
                and isinstance(nxt[-1], dict)
            ):
                cur = nxt[-1]
            else:
                raise ValueError(f"Conflicting TOML table definition at {seg!r}.")
        return cur

    def _assign_key_path(
        self,
        target: dict[str, Any],
        parts: list[str],
        value: Any,
        *,
        inside_inline: bool = False,
    ) -> None:
        cur = target
        for seg in parts[:-1]:
            nxt = cur.get(seg)
            if nxt is None:
                sub: dict[str, Any] = {}
                cur[seg] = sub
                if not inside_inline:
                    self._dotted_tables.add(id(sub))
                cur = sub
            elif isinstance(nxt, dict):
                if id(nxt) in self._inline_tables or (
                    not inside_inline and id(nxt) in self._explicit_tables
                ):
                    raise ValueError(f"Cannot modify closed or explicit table {seg!r} via dot key.")
                if not inside_inline:
                    self._dotted_tables.add(id(nxt))
                cur = nxt
            else:
                raise ValueError(f"Cannot assign dotted key through non-table {seg!r}.")
        last = parts[-1]
        if last in cur:
            raise ValueError(f"Duplicate TOML key {last!r}.")
        cur[last] = value

    def parse(self) -> dict[str, Any]:
        root: dict[str, Any] = {}
        current: dict[str, Any] = root

        while True:
            self._skip_ws_comments_newlines()
            if self._pos >= self._len:
                break

            if self._src.startswith("[[", self._pos):
                self._pos += 2
                path = self._parse_key_path()
                self._skip_inline_ws()
                if not self._src.startswith("]]", self._pos):
                    raise ValueError(f"Expected ']]' for array-of-tables at offset {self._pos}.")
                self._pos += 2
                self._expect_line_end()
                parent = self._resolve_array_of_tables_parent(root, path[:-1])
                last = path[-1]
                existing = parent.get(last)
                if existing is None:
                    arr: list[dict[str, Any]] = []
                    parent[last] = arr
                elif isinstance(existing, list) and id(existing) not in self._static_arrays:
                    arr = existing
                else:
                    raise ValueError(f"Cannot redefine {last!r} as array of tables.")
                new_item: dict[str, Any] = {}
                self._explicit_tables.add(id(new_item))
                arr.append(new_item)
                current = new_item
                continue

            if self._src[self._pos] == "[":
                self._pos += 1
                path = self._parse_key_path()
                self._skip_inline_ws()
                if self._pos >= self._len or self._src[self._pos] != "]":
                    raise ValueError(f"Expected ']' for table header at offset {self._pos}.")
                self._pos += 1
                self._expect_line_end()
                current = self._resolve_table_header(root, path)
                continue

            key_parts = self._parse_key_path()
            self._skip_inline_ws()
            if self._pos >= self._len or self._src[self._pos] != "=":
                raise ValueError(f"Expected '=' after key {'.'.join(key_parts)!r}.")
            self._pos += 1
            val = self._parse_value()
            self._assign_key_path(current, key_parts, val)
            self._expect_line_end()

        return root


def _parse_toml_fallback(raw: str) -> dict[str, Any]:
    """Pure-Python TOML parser fallback for sections, [[cases]], strings, arrays, and scalars."""
    return _TomlParser(raw).parse()


if sys.version_info >= (3, 11):
    import tomllib

    def _parse_toml(raw: str) -> dict[str, Any]:
        try:
            loaded = tomllib.loads(raw)
        except Exception as exc:
            raise ValueError(f"Invalid TOML syntax: {exc}") from exc
        return dict(loaded)
else:  # pragma: no cover

    def _parse_toml(raw: str) -> dict[str, Any]:
        try:
            tomli_mod = importlib.import_module("tomli")
        except ModuleNotFoundError:
            return _parse_toml_fallback(raw)
        try:
            loaded = tomli_mod.loads(raw)
        except Exception as exc:
            raise ValueError(f"Invalid TOML syntax: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("TOML root must be a table.")
        return dict(loaded)


# ---------------------------------------------------------------------------
# Dataclasses & Suite Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalCaseResult:
    """Evaluation outcome and resource telemetry for a single cassette test case."""

    name: str
    cassette: str
    passed: bool
    checks_passed: int
    checks_total: int
    failures: list[str]
    calls: int
    tokens: int
    cost_usd: float
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cassette": self.cassette,
            "passed": self.passed,
            "checks_passed": self.checks_passed,
            "checks_total": self.checks_total,
            "failures": list(self.failures),
            "calls": self.calls,
            "tokens": self.tokens,
            "cost_usd": _safe_json_number(self.cost_usd, 8),
            "latency_ms": _safe_json_number(self.latency_ms, 2),
        }


@dataclass(frozen=True)
class EvalSuiteReport:
    """Aggregate pass/fail summary, totals, and case outcomes for a declarative eval suite."""

    suite_name: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    total_calls: int
    total_tokens: int
    total_cost_usd: float
    total_latency_ms: float
    results: list[EvalCaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "pass_rate": _safe_json_number(self.pass_rate, 2),
            "total_calls": self.total_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": _safe_json_number(self.total_cost_usd, 8),
            "total_latency_ms": _safe_json_number(self.total_latency_ms, 2),
            "results": [r.to_dict() for r in self.results],
        }


def load_eval_suite(path: str | Path) -> dict[str, Any]:
    """Load a declarative eval suite definition from a .toml or .json file."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise TapeNotFoundError(f"Eval suite file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in {".toml", ".json"}:
        raise ValueError(
            f"Unsupported eval suite extension {file_path.suffix!r}; expected .toml or .json."
        )

    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TapeError(f"Failed to read eval suite {file_path}: {exc}") from exc

    if suffix == ".json":

        def _reject_nonfinite(constant: str) -> Any:
            raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed in eval suite")

        try:
            data = json.loads(raw_text, parse_constant=_reject_nonfinite)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"Malformed JSON in eval suite {file_path}: {exc}") from exc
    else:
        data = _parse_toml(raw_text)

    if not isinstance(data, dict):
        raise ValueError(f"Eval suite {file_path} must contain a top-level mapping/table.")
    return data


# ---------------------------------------------------------------------------
# Rule Validation & Case Evaluation
# ---------------------------------------------------------------------------


def _req_non_neg_int(name: str, value: object, *, min_val: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"Rule {name!r} must be an integer >= {min_val}, got {value!r}.")
    return value


def _req_non_neg_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Rule {name!r} must be a finite number >= 0, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"Rule {name!r} must be a finite number >= 0, got {value!r}.")
    return fval


def _req_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Rule {name!r} must be a boolean, got {value!r}.")
    return value


def _req_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Rule {name!r} must be a non-empty string, got {value!r}.")
    return value


def _req_str_list(
    name: str,
    value: object,
    *,
    allow_scalar: bool = False,
    forbid_blank_items: bool = False,
) -> list[str]:
    if allow_scalar and isinstance(value, str):
        items = [value]
    elif isinstance(value, list) and all(isinstance(x, str) for x in value):
        items = list(value)
    else:
        expected = "string or list of strings" if allow_scalar else "list of strings"
        raise ValueError(f"Rule {name!r} must be a {expected}, got {value!r}.")
    if forbid_blank_items and any(not x.strip() for x in items):
        raise ValueError(f"Rule {name!r} must not contain empty/whitespace strings.")
    return items


def _validate_case_rules(rules: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(rules) - _ALLOWED_RULE_KEYS)
    if unknown:
        raise ValueError(f"Unknown eval assertion rule(s): {', '.join(unknown)}.")

    validated: dict[str, Any] = {}
    for key, val in rules.items():
        if key in {"expected_calls", "min_calls", "max_calls", "max_tokens"}:
            validated[key] = _req_non_neg_int(key, val, min_val=0)
        elif key == "max_consecutive_tools":
            validated[key] = _req_non_neg_int(key, val, min_val=1)
        elif key in {"max_cost_usd", "max_latency_ms"}:
            validated[key] = _req_non_neg_float(key, val)
        elif key in {
            "no_errors",
            "json_output",
            "json_check_formats",
            "streamed",
            "no_deprecated_models",
            "no_phantom_citations",
        }:
            validated[key] = _req_bool(key, val)
        elif key == "min_grounding_score":
            gscore = _req_non_neg_float(key, val)
            if gscore > 1.0:
                raise ValueError(f"Rule 'min_grounding_score' must be in [0.0, 1.0], got {val!r}.")
            validated[key] = gscore
        elif key in {"provider", "model"}:
            validated[key] = _req_non_empty_str(key, val)
        elif key in {"text_contains", "text_not_contains"}:
            validated[key] = _req_str_list(key, val, allow_scalar=True)
        elif key == "text_matches":
            raw_pats = _req_str_list(key, val, allow_scalar=True)
            compiled: list[re.Pattern[str]] = []
            for p_str in raw_pats:
                if not p_str:
                    raise ValueError("Rule 'text_matches' must not contain empty regex strings.")
                try:
                    compiled.append(re.compile(p_str))
                except re.error as exc:
                    raise ValueError(f"Invalid regex in text_matches {p_str!r}: {exc}") from exc
            validated[key] = compiled
        elif key == "json_required_keys":
            validated[key] = _req_str_list(key, val, allow_scalar=False)
        elif key == "json_schema":
            if isinstance(val, (dict, bool)):
                validated[key] = val
            elif isinstance(val, str) and val.strip():
                validated[key] = val.strip()
            else:
                raise ValueError(
                    "Rule 'json_schema' must be a JSON schema object, bool, or non-empty file path."
                )
        elif key in {"expected_tools", "required_tools", "forbidden_tools"}:
            validated[key] = _req_str_list(key, val, allow_scalar=False, forbid_blank_items=True)

    if "min_calls" in validated and "max_calls" in validated:
        if validated["min_calls"] > validated["max_calls"]:
            raise ValueError(
                f"min_calls ({validated['min_calls']}) cannot exceed "
                f"max_calls ({validated['max_calls']})."
            )
    return validated


def _max_consecutive_tool_run(interactions: list[Interaction]) -> tuple[int, str]:
    prev_key: tuple[str, str] | None = None
    cur_run = 0
    worst_run = 0
    worst_name = ""
    for inter in interactions:
        for tc in inter.llm.tool_calls:
            key = (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
            if cur_run > 0 and key == prev_key:
                cur_run += 1
            else:
                cur_run = 1
                prev_key = key
            if cur_run > worst_run:
                worst_run = cur_run
                worst_name = tc.name
    return worst_run, worst_name


def _is_cassette_candidate(path: Path, glob_spec: str) -> bool:
    low_name = path.name.lower()
    if any(low_name.endswith(ext) for ext in CASSETTE_EXTENSIONS):
        return True
    low_spec = glob_spec.lower()
    if low_spec.endswith((".json", ".json.gz")) and not low_spec.endswith(
        (".tape.json", ".tape.json.gz")
    ):
        return low_name.endswith((".json", ".json.gz"))
    return False


def _evaluate_cassette_case(
    case_name: str,
    cassette_label: str,
    cassette_path: Path,
    rules: dict[str, Any],
    *,
    _cassette_cache: dict[Path, Cassette] | None = None,
) -> EvalCaseResult:
    resolved_path = cassette_path.resolve()
    cassette = _cassette_cache.get(resolved_path) if _cassette_cache is not None else None
    if cassette is None:
        try:
            cassette = Cassette.load(cassette_path)
        except (TapeNotFoundError, CorruptCassetteError, TapeError, OSError, ValueError) as exc:
            return EvalCaseResult(
                name=case_name,
                cassette=cassette_label,
                passed=False,
                checks_passed=0,
                checks_total=1,
                failures=[f"Failed to load cassette {cassette_label!r}: {exc}"],
                calls=0,
                tokens=0,
                cost_usd=0.0,
                latency_ms=0.0,
            )
        if _cassette_cache is not None:
            _cassette_cache[resolved_path] = cassette

    interactions = cassette.interactions
    calls = len(interactions)
    tokens = sum(i.llm.usage.total_tokens for i in interactions)
    cost_usd = round(
        sum(
            i.llm.estimated_cost_usd
            for i in interactions
            if math.isfinite(i.llm.estimated_cost_usd)
        ),
        8,
    )
    latency_ms = round(
        sum(i.latency_ms for i in interactions if math.isfinite(i.latency_ms)),
        2,
    )

    checks_total = 0
    checks_passed = 0
    failures: list[str] = []

    def _record_check(ok: bool, fail_msg: str) -> None:
        nonlocal checks_total, checks_passed
        checks_total += 1
        if ok:
            checks_passed += 1
        else:
            failures.append(fail_msg)

    if "expected_calls" in rules:
        exp = int(rules["expected_calls"])
        _record_check(calls == exp, f"expected_calls: expected {exp}, got {calls}")
    if "min_calls" in rules:
        mn = int(rules["min_calls"])
        _record_check(calls >= mn, f"min_calls: expected >= {mn}, got {calls}")
    if "max_calls" in rules:
        mx = int(rules["max_calls"])
        _record_check(calls <= mx, f"max_calls: expected <= {mx}, got {calls}")
    if "max_cost_usd" in rules:
        mx_cost = float(rules["max_cost_usd"])
        _record_check(
            cost_usd <= mx_cost,
            f"max_cost_usd: ${cost_usd:.6f} exceeded limit ${mx_cost:.6f}",
        )
    if "max_tokens" in rules:
        mx_tok = int(rules["max_tokens"])
        _record_check(tokens <= mx_tok, f"max_tokens: {tokens} exceeded limit {mx_tok}")
    if "max_latency_ms" in rules:
        mx_lat = float(rules["max_latency_ms"])
        _record_check(
            latency_ms <= mx_lat,
            f"max_latency_ms: {latency_ms:.1f}ms exceeded limit {mx_lat:.1f}ms",
        )
    if rules.get("no_errors") is True:
        bad_statuses = [
            f"call[{idx}]={i.response.status_code}"
            for idx, i in enumerate(interactions)
            if i.response.status_code >= 400
        ]
        _record_check(not bad_statuses, f"no_errors: HTTP error(s) {', '.join(bad_statuses)}")
    if "provider" in rules:
        exp_prov = str(rules["provider"]).lower()
        actual_provs = sorted({i.llm.provider for i in interactions})
        ok_prov = bool(interactions) and all(
            i.llm.provider.lower() == exp_prov for i in interactions
        )
        _record_check(
            ok_prov,
            f"provider: expected {rules['provider']!r}, observed {actual_provs}",
        )
    if "model" in rules:
        exp_model = str(rules["model"]).lower()
        has_model_glob = any(ch in exp_model for ch in _GLOB_CHARS)
        actual_models = sorted({i.llm.model or "<none>" for i in interactions})
        ok_model = bool(interactions) and all(
            (
                fnmatch.fnmatchcase((i.llm.model or "").lower(), exp_model)
                if has_model_glob
                else (i.llm.model or "").lower() == exp_model
            )
            for i in interactions
        )
        _record_check(
            ok_model,
            f"model: expected {rules['model']!r}, observed {actual_models}",
        )

    combined_text = "\n".join(i.llm.text for i in interactions if i.llm.text)
    if "text_contains" in rules:
        for needle in rules["text_contains"]:
            _record_check(
                needle in combined_text,
                f"text_contains: missing substring {needle!r}",
            )
    if "text_not_contains" in rules:
        for forbidden_sub in rules["text_not_contains"]:
            _record_check(
                forbidden_sub not in combined_text,
                f"text_not_contains: found forbidden substring {forbidden_sub!r}",
            )
    if "text_matches" in rules:
        for pat in rules["text_matches"]:
            _record_check(
                bool(pat.search(combined_text)),
                f"text_matches: pattern {pat.pattern!r} did not match response text",
            )

    req_json_keys: list[str] = rules.get("json_required_keys", [])
    has_schema = "json_schema" in rules
    # Explicit JSON assertions require parsing even when json_output defaults to false.
    check_json = rules.get("json_output") is True or bool(req_json_keys) or has_schema
    if check_json:
        if not interactions:
            _record_check(False, "json_output: cassette has no interactions")
            if req_json_keys:
                _record_check(
                    False,
                    f"json_required_keys: cannot verify keys {req_json_keys} on empty cassette",
                )
            if has_schema:
                _record_check(False, "json_schema: cannot validate schema on empty cassette")
        else:
            raw_last_text = interactions[-1].llm.text or ""
            if not raw_last_text.strip():
                _record_check(False, "json_output: final interaction response text is empty")
                if req_json_keys:
                    _record_check(
                        False,
                        f"json_required_keys: cannot verify keys {req_json_keys} on empty text",
                    )
                if has_schema:
                    _record_check(False, "json_schema: cannot validate schema on empty text")
            else:
                candidate_txt = _strip_json_fence(raw_last_text)
                try:
                    parsed_json = json.loads(candidate_txt)
                except json.JSONDecodeError as exc:
                    _record_check(False, f"json_output: invalid JSON ({exc.msg})")
                    if req_json_keys:
                        _record_check(
                            False,
                            f"json_required_keys: cannot verify keys {req_json_keys} "
                            "on invalid JSON",
                        )
                    if has_schema:
                        _record_check(False, "json_schema: cannot validate schema on invalid JSON")
                else:
                    _record_check(True, "")
                    if req_json_keys:
                        if not isinstance(parsed_json, dict):
                            got_t = type(parsed_json).__name__
                            _record_check(
                                False,
                                f"json_required_keys: expected JSON object, got {got_t}",
                            )
                        else:
                            missing_k = [k for k in req_json_keys if k not in parsed_json]
                            _record_check(
                                not missing_k,
                                f"json_required_keys: missing key(s) {missing_k}",
                            )
                    if has_schema:
                        from rhinotape.jsonschema_validator import validate_json_schema

                        schema_obj = rules["json_schema"]
                        try:
                            schema_issues = validate_json_schema(
                                parsed_json,
                                schema_obj,
                                check_formats=rules.get("json_check_formats", False),
                            )
                        except (ValueError, TypeError, TapeError) as exc:
                            _record_check(False, f"json_schema: invalid schema ({exc})")
                        else:
                            if schema_issues:
                                preview = "; ".join(
                                    f"{iss.path}: {iss.message}" for iss in schema_issues[:3]
                                )
                                _record_check(False, f"json_schema: {preview}")
                            else:
                                _record_check(True, "")

    actual_tools = [tc.name for i in interactions for tc in i.llm.tool_calls]
    if "expected_tools" in rules:
        exp_tools: list[str] = rules["expected_tools"]
        _record_check(
            actual_tools == exp_tools,
            f"expected_tools: expected {exp_tools}, got {actual_tools}",
        )
    if "required_tools" in rules:
        req_tools: list[str] = rules["required_tools"]
        missing_t = [t for t in req_tools if t not in actual_tools]
        _record_check(
            not missing_t,
            f"required_tools: missing required tool call(s) {missing_t}",
        )
    if "forbidden_tools" in rules:
        forb_pats: list[str] = rules["forbidden_tools"]
        violated = [
            t
            for t in actual_tools
            if any(fnmatch.fnmatchcase(t.lower(), fp.lower()) for fp in forb_pats)
        ]
        _record_check(
            not violated,
            f"forbidden_tools: matched forbidden tool call(s) {violated}",
        )
    if "max_consecutive_tools" in rules:
        limit_consec = int(rules["max_consecutive_tools"])
        worst_run, worst_tool = _max_consecutive_tool_run(interactions)
        _record_check(
            worst_run <= limit_consec,
            f"max_consecutive_tools: tool {worst_tool!r} repeated {worst_run}x "
            f"(limit {limit_consec})",
        )
    if "streamed" in rules:
        want_stream = bool(rules["streamed"])
        if want_stream:
            ok_s = bool(interactions) and all(i.llm.is_stream for i in interactions)
            _record_check(ok_s, "streamed: expected all interactions to use SSE streaming")
        else:
            ok_ns = all(not i.llm.is_stream for i in interactions)
            _record_check(ok_ns, "streamed: expected no interactions to use SSE streaming")
    if rules.get("no_deprecated_models") is True:
        dep_hits: list[str] = []
        for i in interactions:
            notice = get_deprecation_notice(i.llm.model)
            if notice is not None and i.llm.model:
                dep_hits.append(f"{i.llm.model} ({notice})")
        _record_check(
            not dep_hits,
            f"no_deprecated_models: deprecated model(s) used: {'; '.join(dep_hits)}",
        )
    want_no_phantom = rules.get("no_phantom_citations") is True
    has_min_grounding = "min_grounding_score" in rules
    if want_no_phantom or has_min_grounding:
        from rhinotape.grounding import verify_grounding

        min_gs = float(rules.get("min_grounding_score", 0.0))
        g_report = verify_grounding(
            Cassette(path=Path(cassette_label), interactions=interactions),
            min_lexical_score=min_gs,
        )
        if want_no_phantom:
            phantom = [iss.detail for iss in g_report.issues if iss.kind == "phantom_citation"]
            _record_check(not phantom, f"no_phantom_citations: {'; '.join(phantom[:3])}")
        if has_min_grounding:
            if g_report.turns_checked == 0:
                _record_check(False, "min_grounding_score: no turns to evaluate")
            else:
                _record_check(
                    g_report.lexical_grounding_score >= min_gs,
                    f"min_grounding_score: {g_report.lexical_grounding_score:.3f} < {min_gs:.3f}",
                )

    return EvalCaseResult(
        name=case_name,
        cassette=cassette_label,
        passed=(len(failures) == 0),
        checks_passed=checks_passed,
        checks_total=checks_total,
        failures=failures,
        calls=calls,
        tokens=tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
    )


def run_eval_suite(
    suite: str | Path | dict[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> EvalSuiteReport:
    """Execute a declarative eval suite (.toml/.json path or dict) across recorded cassettes."""
    if isinstance(suite, (str, Path)):
        suite_path = Path(suite)
        suite_data = load_eval_suite(suite_path)
        effective_base = Path(base_dir) if base_dir is not None else suite_path.parent
        default_name = suite_path.stem
    elif isinstance(suite, dict):
        suite_data = suite
        effective_base = Path(base_dir) if base_dir is not None else Path(".")
        default_name = "eval_suite"
    else:
        raise ValueError("suite must be a file path or dict.")

    unknown_top = sorted(set(suite_data) - _ALLOWED_TOP_KEYS)
    if unknown_top:
        raise ValueError(f"Unknown top-level eval suite key(s): {', '.join(unknown_top)}.")

    raw_suite_name = suite_data.get("name")
    if raw_suite_name is None:
        suite_name = default_name
    elif isinstance(raw_suite_name, str) and raw_suite_name.strip():
        suite_name = raw_suite_name.strip()
    else:
        raise ValueError("Suite 'name' must be a non-empty string when provided.")

    raw_defaults = suite_data.get("defaults", {})
    if not isinstance(raw_defaults, dict):
        raise ValueError("Suite 'defaults' must be a dictionary/table.")
    _validate_case_rules(raw_defaults)

    raw_cases = suite_data.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Eval suite must define a non-empty 'cases' list.")

    prepared_entries: list[tuple[str | None, str, dict[str, Any]]] = []
    schema_file_cache: dict[Path, dict[str, Any] | bool] = {}
    for idx, entry in enumerate(raw_cases):
        if not isinstance(entry, dict):
            raise ValueError(f"Case at index {idx} must be a dictionary/table.")
        unknown_case = sorted(set(entry) - _ALLOWED_CASE_KEYS)
        if unknown_case:
            raise ValueError(f"Case at index {idx} has unknown key(s): {', '.join(unknown_case)}.")
        raw_cassette = entry.get("cassette")
        if not isinstance(raw_cassette, str) or not raw_cassette.strip():
            raise ValueError(f"Case at index {idx} must specify a non-empty 'cassette' path/glob.")
        raw_name = entry.get("name")
        if raw_name is not None and (not isinstance(raw_name, str) or not raw_name.strip()):
            raise ValueError(f"Case at index {idx} 'name' must be a non-empty string.")

        merged_rules = {
            k: v for k, v in {**raw_defaults, **entry}.items() if k not in {"name", "cassette"}
        }
        validated_rules = _validate_case_rules(merged_rules)
        schema = validated_rules.get("json_schema")
        if isinstance(schema, str):
            from rhinotape.jsonschema_validator import _load_json_schema

            validated_rules["json_schema"] = _load_json_schema(
                schema, base_dir=effective_base, file_cache=schema_file_cache
            )
        prepared_entries.append((raw_name, raw_cassette.strip(), validated_rules))

    results: list[EvalCaseResult] = []
    resolved_base = effective_base.resolve()
    cassette_cache: dict[Path, Cassette] = {}

    for explicit_name, cassette_spec, rules in prepared_entries:
        spec_path = Path(cassette_spec)
        is_glob = any(ch in cassette_spec for ch in _GLOB_CHARS)
        if is_glob:
            pattern = (
                cassette_spec if spec_path.is_absolute() else str(effective_base / cassette_spec)
            )
            matched = sorted(
                (
                    Path(p)
                    for p in glob.glob(pattern, recursive=True)
                    if Path(p).is_file() and _is_cassette_candidate(Path(p), cassette_spec)
                ),
                key=lambda p: p.as_posix(),
            )
            if not matched:
                results.append(
                    EvalCaseResult(
                        name=explicit_name or cassette_spec,
                        cassette=cassette_spec,
                        passed=False,
                        checks_passed=0,
                        checks_total=1,
                        failures=[f"No cassette files matched glob pattern {cassette_spec!r}"],
                        calls=0,
                        tokens=0,
                        cost_usd=0.0,
                        latency_ms=0.0,
                    )
                )
                continue
            for m_path in matched:
                try:
                    rel_label = m_path.resolve().relative_to(resolved_base).as_posix()
                except ValueError:
                    rel_label = m_path.as_posix()
                c_name = (
                    f"{explicit_name} [{rel_label}]"
                    if (explicit_name and len(matched) > 1)
                    else (explicit_name or rel_label)
                )
                results.append(
                    _evaluate_cassette_case(
                        c_name, rel_label, m_path, rules, _cassette_cache=cassette_cache
                    )
                )
        else:
            target_path = spec_path if spec_path.is_absolute() else (effective_base / spec_path)
            label = cassette_spec
            c_name = explicit_name or spec_path.name
            if not target_path.exists() or not target_path.is_file():
                results.append(
                    EvalCaseResult(
                        name=c_name,
                        cassette=label,
                        passed=False,
                        checks_passed=0,
                        checks_total=1,
                        failures=[f"Cassette file not found: {cassette_spec!r}"],
                        calls=0,
                        tokens=0,
                        cost_usd=0.0,
                        latency_ms=0.0,
                    )
                )
                continue
            results.append(
                _evaluate_cassette_case(
                    c_name, label, target_path, rules, _cassette_cache=cassette_cache
                )
            )

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r.passed)
    failed_cases = total_cases - passed_cases
    pass_rate = round((passed_cases / total_cases) * 100.0, 2) if total_cases > 0 else 0.0
    total_calls = sum(r.calls for r in results)
    total_tokens = sum(r.tokens for r in results)
    total_cost = round(sum(r.cost_usd for r in results if math.isfinite(r.cost_usd)), 8)
    total_lat = round(sum(r.latency_ms for r in results if math.isfinite(r.latency_ms)), 2)

    return EvalSuiteReport(
        suite_name=suite_name,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        pass_rate=pass_rate,
        total_calls=total_calls,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        total_latency_ms=total_lat,
        results=results,
    )


# ---------------------------------------------------------------------------
# Report Renderers (Text, GFM Markdown, JUnit XML)
# ---------------------------------------------------------------------------


def render_eval_text(report: EvalSuiteReport) -> str:
    """Render a human-readable terminal summary of an EvalSuiteReport."""
    safe_rate = _safe_json_number(report.pass_rate, 2)
    safe_cost = _safe_json_number(report.total_cost_usd, 8)
    safe_lat = _safe_json_number(report.total_latency_ms, 2)
    lines: list[str] = [
        f"Eval Suite: {report.suite_name}",
        (
            f"Summary   : {report.passed_cases}/{report.total_cases} passed "
            f"({safe_rate:.1f}%) | calls={report.total_calls} "
            f"tokens={report.total_tokens} cost=${safe_cost:.6f} "
            f"latency={safe_lat:.1f}ms"
        ),
        "",
    ]
    for res in report.results:
        badge = "PASS" if res.passed else "FAIL"
        r_cost = _safe_json_number(res.cost_usd, 8)
        r_lat = _safe_json_number(res.latency_ms, 2)
        lines.append(
            f"  [{badge}] {res.name} ({res.cassette}) — "
            f"{res.checks_passed}/{res.checks_total} checks | "
            f"calls={res.calls} tokens={res.tokens} cost=${r_cost:.6f} latency={r_lat:.1f}ms"
        )
        for fail in res.failures:
            lines.append(f"         - {fail}")
    return "\n".join(lines) + "\n"


def render_eval_markdown(report: EvalSuiteReport) -> str:
    """Render a GFM Markdown table summary safe against pipe, backtick, and newline injection."""
    safe_rate = _safe_json_number(report.pass_rate, 2)
    safe_cost = _safe_json_number(report.total_cost_usd, 8)
    safe_lat = _safe_json_number(report.total_latency_ms, 2)
    lines: list[str] = [
        f"### rhinotape Eval Suite: {_md_escape(report.suite_name)}",
        "",
        (
            f"**Result:** {report.passed_cases}/{report.total_cases} passed ({safe_rate:.1f}%) | "
            f"**Calls:** {report.total_calls} | **Tokens:** {report.total_tokens} | "
            f"**Cost:** ${safe_cost:.6f} | **Latency:** {safe_lat:.1f}ms"
        ),
        "",
        "| Status | Case | Cassette | Checks | Calls | Tokens | Cost | Latency | Details |",
        "| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for res in report.results:
        status = "PASS" if res.passed else "FAIL"
        r_cost = _safe_json_number(res.cost_usd, 8)
        r_lat = _safe_json_number(res.latency_ms, 2)
        details = _md_escape("; ".join(res.failures)) if res.failures else "—"
        lines.append(
            f"| {status} | {_md_escape(res.name)} | {_md_escape(res.cassette)} | "
            f"{res.checks_passed}/{res.checks_total} | {res.calls} | {res.tokens} | "
            f"${r_cost:.6f} | {r_lat:.1f}ms | {details} |"
        )
    return "\n".join(lines) + "\n"


def render_eval_junit(report: EvalSuiteReport) -> str:
    """Render a valid JUnit XML report using stdlib xml.etree.ElementTree."""
    total_time_s = _safe_json_number(report.total_latency_ms, 2) / 1000.0
    safe_suite = _xml_safe(report.suite_name)
    suites = ET.Element("testsuites")
    suite = ET.SubElement(
        suites,
        "testsuite",
        name=safe_suite,
        tests=str(report.total_cases),
        failures=str(report.failed_cases),
        errors="0",
        time=f"{total_time_s:.6f}",
    )
    for res in report.results:
        t_sec = _safe_json_number(res.latency_ms, 2) / 1000.0
        tc = ET.SubElement(
            suite,
            "testcase",
            classname=safe_suite,
            name=_xml_safe(res.name),
            time=f"{t_sec:.6f}",
        )
        if not res.passed:
            summary_msg = _xml_safe(res.failures[0] if res.failures else "Eval case failed")
            fail_el = ET.SubElement(tc, "failure", message=summary_msg)
            fail_el.text = _xml_safe("\n".join(res.failures))
        sys_out = ET.SubElement(tc, "system-out")
        r_cost = _safe_json_number(res.cost_usd, 8)
        sys_out.text = _xml_safe(
            f"cassette={res.cassette} checks={res.checks_passed}/{res.checks_total} "
            f"calls={res.calls} tokens={res.tokens} cost_usd={r_cost:.6f}"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(suites, encoding="unicode") + "\n"
    )

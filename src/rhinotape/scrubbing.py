"""Secret scrubbing, body encoding, field stripping, fingerprinting, and request diffs."""

from __future__ import annotations

import base64
import copy
import difflib
import fnmatch
import functools
import hashlib
import heapq
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from rhinotape.models import RecordedRequest

REDACTED = "[REDACTED]"
URL_USERINFO_REDACTED = "REDACTED"
VALID_MATCH_ON: frozenset[str] = frozenset(
    {"method", "url", "host", "path", "query", "body", "headers"}
)
DEFAULT_MATCH_ON: tuple[str, ...] = ("method", "url", "body")
MATCH_STRICT: tuple[str, ...] = ("method", "url", "body", "headers")
MATCH_RELAXED: tuple[str, ...] = ("method", "path")
MATCH_PATH_AND_BODY: tuple[str, ...] = ("method", "path", "body")

DEFAULT_SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "x-goog-api-key",
        "x-auth-token",
        "api-key",
        "ocp-apim-subscription-key",
        "x-amz-security-token",
        "proxy-api-key",
        "anthropic-api-key",
        "openai-api-key",
        "cookie",
        "set-cookie",
    }
)

DEFAULT_SENSITIVE_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "secret",
        "client_secret",
        "sig",
        "signature",
        "x-amz-signature",
        "x-amz-credential",
        "x-amz-security-token",
    }
)

PII_EMAIL: re.Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+-]{1,128}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b"
)
PII_PHONE: re.Pattern[str] = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
)
PII_SSN: re.Pattern[str] = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
PII_CREDIT_CARD: re.Pattern[str] = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
PII_IPV4: re.Pattern[str] = re.compile(
    r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\d)"
)
PII_JWT: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"
)

PII_PRESETS: dict[str, re.Pattern[str]] = {
    "email": PII_EMAIL,
    "phone": PII_PHONE,
    "ssn": PII_SSN,
    "credit_card": PII_CREDIT_CARD,
    "ipv4": PII_IPV4,
    "jwt": PII_JWT,
}

BUILTIN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"(?<![A-Za-z0-9_-])sk-ant-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    (
        "openai_key",
        re.compile(
            r"(?<![A-Za-z0-9_-])sk-(?!ant-)(?:proj-|svcacct-|admin-)?"
            r"[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
        ),
    ),
    ("google_api_key", re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])")),
    ("aws_access_key", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9])")),
    (
        "github_token",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}(?![A-Za-z0-9_])"
            r"|(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{22,}(?![A-Za-z0-9_])"
        ),
    ),
    ("slack_token", re.compile(r"(?<![A-Za-z0-9_-])xox[baprs]-[0-9A-Za-z-]{10,}(?![A-Za-z0-9_-])")),
    (
        "huggingface_token",
        re.compile(r"(?<![A-Za-z0-9_-])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])"),
    ),
    ("groq_key", re.compile(r"(?<![A-Za-z0-9_-])gsk_[A-Za-z0-9]{20,}(?![A-Za-z0-9_-])")),
    ("perplexity_key", re.compile(r"(?<![A-Za-z0-9_-])pplx-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    ("xai_key", re.compile(r"(?<![A-Za-z0-9_-])xai-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])")),
    (
        "pem_private_key",
        re.compile(r"-----BEGIN (?:[A-Z0-9]{1,32}(?: [A-Z0-9]{1,32}){0,5} )?PRIVATE KEY-----"),
    ),
    (
        "bearer_token",
        re.compile(r"(?i:\bBearer\s+(?!\[REDACTED\]|REDACTED|<REDACTED>))[A-Za-z0-9._~+/=-]{16,}"),
    ),
)


def resolve_pii_patterns(redact_pii: bool | str | Iterable[str]) -> tuple[re.Pattern[str], ...]:
    """Resolve `redact_pii` flag or preset names into compiled regex patterns."""
    if redact_pii is False or redact_pii is None:
        return ()
    if redact_pii is True:
        return tuple(PII_PRESETS.values())
    names = [redact_pii] if isinstance(redact_pii, str) else list(redact_pii)
    resolved: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for raw in names:
        key = raw.strip().lower()
        if not key:
            continue
        if key == "all":
            return tuple(PII_PRESETS.values())
        if key not in PII_PRESETS:
            valid = ", ".join(sorted(PII_PRESETS))
            raise ValueError(f"Unknown PII preset {raw!r}. Expected one of: {valid}, all")
        if key not in seen:
            seen.add(key)
            resolved.append(PII_PRESETS[key])
    return tuple(resolved)


_GLOB_CHARS = frozenset("*?[")


def compile_sensitive_headers(
    extra_sensitive: Iterable[str] = (),
) -> tuple[frozenset[str], tuple[str, ...]]:
    """Pre-split extra sensitive header rules into (exact_frozenset, glob_patterns_tuple)."""
    if not extra_sensitive:
        return DEFAULT_SENSITIVE_HEADERS, ()
    exact_extra: set[str] = set()
    glob_patterns: list[str] = []
    for h in extra_sensitive:
        low = h.lower()
        if any(ch in low for ch in _GLOB_CHARS):
            glob_patterns.append(low)
        else:
            exact_extra.add(low)
    sensitive = (
        DEFAULT_SENSITIVE_HEADERS | exact_extra if exact_extra else DEFAULT_SENSITIVE_HEADERS
    )
    return sensitive, tuple(glob_patterns)


def scrub_headers(
    headers: Mapping[str, str] | Iterable[tuple[str, str]],
    extra_sensitive: Iterable[str] = (),
    *,
    compiled: tuple[frozenset[str], tuple[str, ...]] | None = None,
) -> dict[str, str]:
    """Return a copy of headers with sensitive values redacted (supports '*' wildcards)."""
    if compiled is not None:
        sensitive, glob_patterns = compiled
    else:
        sensitive, glob_patterns = compile_sensitive_headers(extra_sensitive)
    items = headers.items() if isinstance(headers, Mapping) else headers
    cleaned: dict[str, str] = {}
    for key, value in items:
        low_key = key.lower()
        if low_key in sensitive or (
            glob_patterns and any(fnmatch.fnmatchcase(low_key, pat) for pat in glob_patterns)
        ):
            cleaned[key] = REDACTED
        else:
            cleaned[key] = value
    return cleaned


def scrub_url(
    url: str,
    extra_sensitive: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
    redact_url_patterns: Iterable[str | re.Pattern[str]] = (),
) -> str:
    """Return URL with basic-auth userinfo, sensitive query params, and path patterns redacted."""
    parts = urlsplit(url)
    has_userinfo = "@" in parts.netloc
    compiled_path = compile_patterns(redact_url_patterns) if redact_url_patterns else ()
    if not parts.query and not has_userinfo and not compiled_path:
        return url

    extra_set = {p.lower() for p in extra_sensitive} if extra_sensitive else None
    sensitive = (
        DEFAULT_SENSITIVE_QUERY_PARAMS | extra_set if extra_set else DEFAULT_SENSITIVE_QUERY_PARAMS
    )
    ignored = {p.lower() for p in ignore_query_params} if ignore_query_params else frozenset()

    netloc = parts.netloc
    if has_userinfo:
        _, hostport = netloc.rsplit("@", 1)
        netloc = f"{URL_USERINFO_REDACTED}@{hostport}"

    path = parts.path
    if compiled_path and path:
        for pat in compiled_path:
            path = pat.sub(URL_USERINFO_REDACTED, path)

    new_query = ""
    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        cleaned_pairs = [
            (k, REDACTED if k.lower() in sensitive else v)
            for k, v in sorted(pairs)
            if k.lower() not in ignored
        ]
        new_query = urlencode(cleaned_pairs)

    return urlunsplit((parts.scheme, netloc, path, new_query, parts.fragment))


def decode_body_with_encoding(raw_bytes: bytes) -> tuple[Any, str]:
    """Decode bytes into (value, encoding) preserving JSON primitives and binary payloads."""
    if not raw_bytes:
        return None, "empty"
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return base64.b64encode(raw_bytes).decode("ascii"), "base64"

    try:
        parsed = json.loads(text, parse_constant=_reject_nonfinite, parse_float=_finite_float)
    except ValueError:  # includes json.JSONDecodeError
        # Not strict JSON (RFC 8259 has no NaN/Infinity, and a float such
        # as 1e999 overflows to inf): keep the body as text, so the
        # cassette stays loadable and replays the original bytes.
        return text, "text"
    return parsed, "json"


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r}")


def _finite_float(literal: str) -> float:
    value = float(literal)
    if not math.isfinite(value):
        raise ValueError(f"JSON number {literal!r} overflows to a non-finite float")
    return value


def encode_body_with_encoding(body: Any, encoding: str) -> bytes:
    """Encode stored body back into bytes faithfully according to its recorded encoding."""
    if encoding == "empty":
        return b""
    if encoding == "base64":
        return base64.b64decode(str(body).encode("ascii"))
    if encoding == "json":
        return json.dumps(body, ensure_ascii=False).encode("utf-8")
    return b"" if body is None else str(body).encode("utf-8")


def decode_body(raw_bytes: bytes) -> Any:
    """Backwards-compatible helper returning only the decoded body value."""
    body, _ = decode_body_with_encoding(raw_bytes)
    return body


def encode_body(body: Any) -> bytes:
    """Backwards-compatible helper encoding a body value."""
    if body is None:
        return b""
    if isinstance(body, (dict, list, int, float, bool)):
        return json.dumps(body, ensure_ascii=False).encode("utf-8")
    return str(body).encode("utf-8")


def _redact_path(node: Any, parts: list[str]) -> None:
    if not parts:
        return
    head, *rest = parts
    if isinstance(node, dict):
        if head == "*":
            if not rest:
                for key in list(node.keys()):
                    node[key] = REDACTED
            else:
                for val in node.values():
                    _redact_path(val, rest)
        elif head in node:
            if not rest:
                node[head] = REDACTED
            else:
                _redact_path(node[head], rest)
    elif isinstance(node, list):
        if head == "*":
            if not rest:
                for idx in range(len(node)):
                    node[idx] = REDACTED
            else:
                for item in node:
                    _redact_path(item, rest)
        elif head.isdigit():
            idx = int(head)
            if 0 <= idx < len(node):
                if not rest:
                    node[idx] = REDACTED
                else:
                    _redact_path(node[idx], rest)


def compile_patterns(patterns: Iterable[str | re.Pattern[str]]) -> tuple[re.Pattern[str], ...]:
    """Compile an iterable of regex strings or pre-compiled Patterns into a tuple."""
    if isinstance(patterns, tuple) and all(isinstance(p, re.Pattern) for p in patterns):
        return patterns
    compiled: list[re.Pattern[str]] = []
    for pat in patterns:
        if isinstance(pat, re.Pattern):
            compiled.append(pat)
        elif isinstance(pat, str) and pat:
            compiled.append(re.compile(pat))
    return tuple(compiled)


_UNSAFE_COMBINE_RE = re.compile(r"(?<!\\)\\[1-9]|(?<!\\)\(\?P[<=]|(?<!\\)\(\?[aiLmsux-]+\)")

# C-level charset/prefix prefilters without leading lookbehinds so CPython's sre engine uses
# fast memchr/charset skipping instead of stepping lookbehind bytecode at every character.
_BEARER_GUARD_RE = re.compile(r"[Bb][Ee][Aa][Rr][Ee][Rr]\s")
_DIGITS3_GUARD_RE = re.compile(r"[0-9]{3}")
_IPV4_GUARD_RE = re.compile(r"[0-9]\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]")

_BUILTIN_BY_NAME: dict[str, re.Pattern[str]] = dict(BUILTIN_SECRET_PATTERNS)
_SINGLE_SUBSTR_GUARDS: dict[re.Pattern[str], str] = {
    _BUILTIN_BY_NAME["anthropic_key"]: "sk-ant-",
    _BUILTIN_BY_NAME["openai_key"]: "sk-",
    _BUILTIN_BY_NAME["google_api_key"]: "AIza",
    _BUILTIN_BY_NAME["huggingface_token"]: "hf_",
    _BUILTIN_BY_NAME["groq_key"]: "gsk_",
    _BUILTIN_BY_NAME["perplexity_key"]: "pplx-",
    _BUILTIN_BY_NAME["xai_key"]: "xai-",
    _BUILTIN_BY_NAME["pem_private_key"]: "PRIVATE KEY-----",
    PII_EMAIL: "@",
    PII_JWT: "eyJ",
}
_MULTI_SUBSTR_GUARDS: dict[re.Pattern[str], tuple[str, ...]] = {
    _BUILTIN_BY_NAME["aws_access_key"]: ("AKIA", "ASIA"),
    _BUILTIN_BY_NAME["github_token"]: ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
    _BUILTIN_BY_NAME["slack_token"]: ("xoxb-", "xoxa-", "xoxp-", "xoxr-", "xoxs-"),
}
_BEARER_PATTERN = _BUILTIN_BY_NAME["bearer_token"]
_DIGIT3_PII_PATTERNS: frozenset[re.Pattern[str]] = frozenset({PII_PHONE, PII_SSN, PII_CREDIT_CARD})

# Plan opcodes:
# 0 = single substring guard, 1 = multi substring guard, 2 = bearer guard,
# 3 = digit3 PII guard (arg is "-" for SSN else ""), 4 = ipv4 guard, 5 = unguarded pattern
_RedactionStep = tuple[int, Any, re.Pattern[str]]


@functools.lru_cache(maxsize=64)
def _combine_patterns(
    compiled: tuple[re.Pattern[str], ...],
) -> re.Pattern[str] | None:
    """Combine compatible regexes into a single-pass alternation when safe."""
    if len(compiled) < 2:
        return compiled[0] if compiled else None
    flags = compiled[0].flags
    for pat in compiled:
        if pat.flags != flags or _UNSAFE_COMBINE_RE.search(pat.pattern):
            return None
    try:
        return re.compile("|".join(f"(?:{p.pattern})" for p in compiled), flags)
    except re.error:
        return None


@functools.lru_cache(maxsize=64)
def _compile_redaction_plan(
    compiled: tuple[re.Pattern[str], ...],
) -> tuple[_RedactionStep, ...]:
    """Compile an ordered tuple of regexes into guarded fast-skip execution steps."""
    steps: list[_RedactionStep] = []
    custom_run: list[re.Pattern[str]] = []

    def _flush_custom() -> None:
        if not custom_run:
            return
        combined = _combine_patterns(tuple(custom_run))
        if combined is not None:
            steps.append((5, None, combined))
        else:
            for cpat in custom_run:
                steps.append((5, None, cpat))
        custom_run.clear()

    for pat in compiled:
        single_tok = _SINGLE_SUBSTR_GUARDS.get(pat)
        if single_tok is not None:
            _flush_custom()
            steps.append((0, single_tok, pat))
            continue
        multi_toks = _MULTI_SUBSTR_GUARDS.get(pat)
        if multi_toks is not None:
            _flush_custom()
            steps.append((1, multi_toks, pat))
            continue
        if pat is _BEARER_PATTERN:
            _flush_custom()
            steps.append((2, None, pat))
            continue
        if pat in _DIGIT3_PII_PATTERNS:
            _flush_custom()
            steps.append((3, "-" if pat is PII_SSN else "", pat))
            continue
        if pat is PII_IPV4:
            _flush_custom()
            steps.append((4, None, pat))
            continue
        custom_run.append(pat)

    _flush_custom()
    return tuple(steps)


def _execute_redaction_plan(text: str, plan: tuple[_RedactionStep, ...]) -> str:
    if not text:
        return text
    res = text
    has_d3 = -1  # -1 = unchecked, 0 = False, 1 = True
    for op, guard, pat in plan:
        if op == 0:
            if guard not in res:
                continue
        elif op == 1:
            if not any(tok in res for tok in guard):
                continue
        elif op == 2:
            if _BEARER_GUARD_RE.search(res) is None:
                continue
        elif op == 3:
            if guard and guard not in res:
                continue
            if has_d3 < 0:
                has_d3 = 1 if _DIGITS3_GUARD_RE.search(res) is not None else 0
            if not has_d3:
                continue
        elif op == 4:
            if "." not in res or _IPV4_GUARD_RE.search(res) is None:
                continue
        new_res = pat.sub(REDACTED, res)
        if new_res != res:
            res = new_res
            has_d3 = -1
    return res


def _apply_compiled_patterns(text: str, compiled: tuple[re.Pattern[str], ...]) -> str:
    return _execute_redaction_plan(text, _compile_redaction_plan(compiled))


def redact_text(text: str, redact_patterns: Iterable[str | re.Pattern[str]]) -> str:
    """Apply regex redaction patterns to a string."""
    if not text or not redact_patterns:
        return text
    compiled = compile_patterns(redact_patterns)
    if not compiled:
        return text
    return _execute_redaction_plan(text, _compile_redaction_plan(compiled))


def _redact_plan_in_node(node: Any, plan: tuple[_RedactionStep, ...]) -> Any:
    if isinstance(node, str):
        return _execute_redaction_plan(node, plan)
    if isinstance(node, list):
        return [_redact_plan_in_node(item, plan) for item in node]
    if isinstance(node, dict):
        return {k: _redact_plan_in_node(v, plan) for k, v in node.items()}
    return node


def _redact_patterns_in_node(node: Any, compiled: tuple[re.Pattern[str], ...]) -> Any:
    return _redact_plan_in_node(node, _compile_redaction_plan(compiled))


def redact_body(
    body: Any,
    *,
    redact_fields: Iterable[str] = (),
    redact_patterns: Iterable[str | re.Pattern[str]] = (),
    scrub_body: Callable[[Any], Any] | None = None,
) -> Any:
    """Return a copy of body with dot-path fields, regex patterns, and custom scrubber applied."""
    fields = [f.strip() for f in redact_fields if f.strip()] if redact_fields else []
    compiled = compile_patterns(redact_patterns) if redact_patterns else ()
    if not fields and not compiled and scrub_body is None:
        return body

    # _redact_patterns_in_node already constructs fresh dicts/lists, so skip deepcopy when only
    # regex patterns are active (cuts allocations and tree traversal in half).
    if not fields and scrub_body is None:
        return _redact_patterns_in_node(body, compiled)

    result = copy.deepcopy(body)
    if fields and isinstance(result, (dict, list)):
        for field_path in fields:
            _redact_path(result, field_path.split("."))
    if compiled:
        result = _redact_patterns_in_node(result, compiled)
    if scrub_body is not None:
        result = scrub_body(result)
    return result


def _sort_array_path_cow(node: Any, parts: list[str]) -> Any:
    if not parts:
        if isinstance(node, list):
            return sorted(
                node,
                key=lambda item: json.dumps(
                    item, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                ),
            )
        return node
    head, *rest = parts
    if isinstance(node, dict):
        if head == "*":
            return {k: _sort_array_path_cow(v, rest) for k, v in node.items()}
        if head in node:
            new_val = _sort_array_path_cow(node[head], rest)
            if new_val is node[head]:
                return node
            out = dict(node)
            out[head] = new_val
            return out
        return node
    if isinstance(node, list):
        if head == "*":
            return [_sort_array_path_cow(item, rest) for item in node]
        if head.isdigit():
            idx = int(head)
            if 0 <= idx < len(node):
                new_val = _sort_array_path_cow(node[idx], rest)
                if new_val is node[idx]:
                    return node
                out_list = list(node)
                out_list[idx] = new_val
                return out_list
        return node
    return node


_SENTINEL = object()


def _strip_path_cow(node: Any, parts: list[str], mark_list: list[bool]) -> Any:
    if not parts:
        return node
    head, *rest = parts
    if isinstance(node, dict):
        if head == "*":
            if not rest:
                return {}
            return {k: _strip_path_cow(v, rest, mark_list) for k, v in node.items()}
        if head in node:
            if not rest:
                return {k: v for k, v in node.items() if k != head}
            new_val = _strip_path_cow(node[head], rest, mark_list)
            if new_val is node[head]:
                return node
            out = dict(node)
            out[head] = new_val
            return out
        return node
    if isinstance(node, list):
        if head == "*":
            if not rest:
                return []
            return [_strip_path_cow(item, rest, mark_list) for item in node]
        if head.isdigit():
            idx = int(head)
            if 0 <= idx < len(node):
                if not rest:
                    mark_list[0] = True
                    out_list = list(node)
                    out_list[idx] = _SENTINEL
                    return out_list
                new_val = _strip_path_cow(node[idx], rest, mark_list)
                if new_val is node[idx]:
                    return node
                out_list = list(node)
                out_list[idx] = new_val
                return out_list
        return node
    return node


def _prune_sentinels_cow(node: Any) -> Any:
    if isinstance(node, list):
        changed = False
        out_list: list[Any] = []
        for item in node:
            if item is _SENTINEL:
                changed = True
                continue
            pruned = _prune_sentinels_cow(item)
            if pruned is not item:
                changed = True
            out_list.append(pruned)
        return out_list if changed else node
    if isinstance(node, dict):
        changed = False
        out_dict: dict[str, Any] = {}
        for k, v in node.items():
            pruned = _prune_sentinels_cow(v)
            if pruned is not v:
                changed = True
            out_dict[k] = pruned
        return out_dict if changed else node
    return node


def normalize_json_array_order(body: Any, array_paths: Iterable[str]) -> Any:
    """Return a copy-on-write view of body with JSON arrays at dot-paths sorted canonically."""
    if not array_paths or not isinstance(body, (dict, list)):
        return body
    paths = [p.strip() for p in array_paths if p.strip()]
    if not paths:
        return body
    result = body
    for field_path in paths:
        result = _sort_array_path_cow(result, field_path.split("."))
    return result


def strip_ignored_fields(body: Any, ignore_fields: Iterable[str]) -> Any:
    """Return a copy-on-write view of body with ignored dot-path fields ('*' wildcards) removed."""
    if not ignore_fields or not isinstance(body, (dict, list)):
        return body
    fields = [f.strip() for f in ignore_fields if f.strip()]
    if not fields:
        return body
    has_sentinel = [False]
    result = body
    for field_path in fields:
        result = _strip_path_cow(result, field_path.split("."), has_sentinel)
    return _prune_sentinels_cow(result) if has_sentinel[0] else result


def validate_match_on(match_on: Iterable[str]) -> tuple[str, ...]:
    """Validate and normalize a sequence of match_on keys."""
    normalized = tuple(k.lower().strip() for k in match_on if k.strip())
    if not normalized:
        raise ValueError(f"match_on must be non-empty. Valid keys: {sorted(VALID_MATCH_ON)}")
    invalid = [k for k in normalized if k not in VALID_MATCH_ON]
    if invalid:
        raise ValueError(
            f"Invalid match_on key(s): {invalid}. Expected subset of: {sorted(VALID_MATCH_ON)}"
        )
    return normalized


def fingerprint_request(
    method: str,
    scrubbed_url: str,
    body: Any,
    *,
    headers: Mapping[str, str] | None = None,
    ignore_fields: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
    ignore_json_array_order: Iterable[str] = (),
    match_on: Sequence[str] = DEFAULT_MATCH_ON,
    match_headers: Iterable[str] = (),
) -> str:
    """Compute a deterministic SHA-256 fingerprint for matching HTTP requests."""
    normalized_url = (
        scrub_url(scrubbed_url, ignore_query_params=ignore_query_params)
        if ignore_query_params
        else scrubbed_url
    )

    def _canonicalize_body() -> str:
        filtered_body = strip_ignored_fields(body, ignore_fields)
        if ignore_json_array_order:
            filtered_body = normalize_json_array_order(filtered_body, ignore_json_array_order)
        if isinstance(filtered_body, (dict, list)):
            return json.dumps(
                filtered_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )
        return "" if filtered_body is None else str(filtered_body)

    if match_on is DEFAULT_MATCH_ON and not match_headers:
        # Fast path: preserve exact v0.1/v0.2 fingerprint hash format without re-validating
        payload = f"{method.upper()}\n{normalized_url}\n{_canonicalize_body()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    keys = validate_match_on(match_on)
    header_filter = frozenset(h.lower().strip() for h in match_headers if h.strip())
    if keys == DEFAULT_MATCH_ON and not header_filter:
        # Preserve exact v0.1/v0.2 fingerprint hash format for full backwards compatibility
        payload = f"{method.upper()}\n{normalized_url}\n{_canonicalize_body()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    effective_keys = keys if ("headers" in keys or not header_filter) else (*keys, "headers")
    canonical_body = _canonicalize_body() if "body" in effective_keys else ""
    url_parts = urlsplit(normalized_url)
    pieces: list[str] = []
    for key in effective_keys:
        if key == "method":
            pieces.append(f"method:{method.upper()}")
        elif key == "url":
            pieces.append(f"url:{normalized_url}")
        elif key == "host":
            pieces.append(f"host:{(url_parts.netloc or '').lower()}")
        elif key == "path":
            pieces.append(f"path:{url_parts.path}")
        elif key == "query":
            pieces.append(f"query:{url_parts.query}")
        elif key == "body":
            pieces.append(f"body:{canonical_body}")
        elif key == "headers":
            norm_headers = {
                k.lower(): v
                for k, v in (headers or {}).items()
                if not header_filter or k.lower() in header_filter
            }
            pieces.append(
                "headers:"
                + json.dumps(
                    norm_headers, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
            )
    payload = "\n".join(pieces)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _render_request_for_diff(
    req: RecordedRequest,
    *,
    ignore_fields: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
) -> list[str]:
    url = (
        scrub_url(req.url, ignore_query_params=ignore_query_params)
        if ignore_query_params
        else req.url
    )
    body = strip_ignored_fields(req.body, ignore_fields)
    body_str = (
        json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False)
        if isinstance(body, (dict, list))
        else str(body)
    )
    return [f"{req.method} {url}", *body_str.splitlines()]


def _collect_json_diffs(
    recorded: Any,
    incoming: Any,
    prefix: str,
    out: list[str],
    max_paths: int,
) -> None:
    if len(out) >= max_paths:
        return
    if isinstance(recorded, dict) and isinstance(incoming, dict):
        for key in sorted(set(recorded) | set(incoming)):
            if len(out) >= max_paths:
                return
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in recorded:
                out.append(f"+ {path}")
            elif key not in incoming:
                out.append(f"- {path}")
            else:
                _collect_json_diffs(recorded[key], incoming[key], path, out, max_paths)
    elif isinstance(recorded, list) and isinstance(incoming, list):
        if len(recorded) != len(incoming):
            out.append(f"~ {prefix or '$'} (len {len(recorded)} -> {len(incoming)})")
            return
        for idx, (a, b) in enumerate(zip(recorded, incoming, strict=True)):
            if len(out) >= max_paths:
                return
            path = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            _collect_json_diffs(a, b, path, out, max_paths)
    elif recorded != incoming or isinstance(recorded, bool) != isinstance(incoming, bool):
        out.append(f"~ {prefix or '$'}")


def summarize_json_diff(recorded_body: Any, incoming_body: Any, *, max_paths: int = 8) -> list[str]:
    """Return a concise list of semantic JSON key-path differences between two bodies."""
    if not isinstance(recorded_body, (dict, list)) or not isinstance(incoming_body, (dict, list)):
        return []
    out: list[str] = []
    _collect_json_diffs(recorded_body, incoming_body, "", out, max_paths)
    return out


_CANDIDATE_NARROW_THRESHOLD = 24
_CANDIDATE_PRERANK_THRESHOLD = 24
_CANDIDATE_PRERANK_TOP_K = 8
_DIFF_PREVIEW_SAMPLE_CHARS = 1024
_DIFF_TOKEN_TRANS = str.maketrans({ch: " " for ch in "{}[](),:\"'?!#;/\\=_-*"})


def _fast_preview_str(
    req: RecordedRequest,
    fields_tuple: tuple[str, ...],
    qparams_tuple: tuple[str, ...],
    *,
    body_only: bool = False,
) -> str:
    body = strip_ignored_fields(req.body, fields_tuple) if fields_tuple else req.body
    body_repr = "" if body is None else (body if isinstance(body, str) else str(body))
    if body_only and not qparams_tuple:
        return body_repr
    url = scrub_url(req.url, ignore_query_params=qparams_tuple) if qparams_tuple else req.url
    return f"{req.method.upper()} {url}\n{body_repr}"


def _preview_tokens(text: str) -> set[str]:
    if len(text) > _DIFF_PREVIEW_SAMPLE_CHARS * 2:
        sampled = f"{text[:_DIFF_PREVIEW_SAMPLE_CHARS]} {text[-_DIFF_PREVIEW_SAMPLE_CHARS:]}"
    else:
        sampled = text
    tokens = set(sampled.translate(_DIFF_TOKEN_TRANS).split())
    for tok in tuple(tokens):
        if len(tok) > 12:
            tokens.add(tok[:6])
            tokens.add(tok[-6:])
    return tokens


def _narrow_and_prerank_candidates(
    incoming: RecordedRequest,
    candidates: Sequence[RecordedRequest],
    *,
    fields_tuple: tuple[str, ...],
    qparams_tuple: tuple[str, ...],
) -> Sequence[RecordedRequest]:
    if len(candidates) <= _CANDIDATE_NARROW_THRESHOLD:
        return candidates

    inc_url = incoming.url
    inc_method = incoming.method.upper()
    inc_path = urlsplit(inc_url).path
    same_endpoint = [
        c
        for c in candidates
        if (c.method == incoming.method or c.method.upper() == inc_method)
        and (c.url == inc_url or urlsplit(c.url).path == inc_path)
    ]
    if same_endpoint:
        pool: Sequence[RecordedRequest] = same_endpoint
    else:
        same_method = [c for c in candidates if c.method.upper() == inc_method]
        pool = same_method if same_method else candidates

    if len(pool) <= _CANDIDATE_PRERANK_THRESHOLD:
        return pool

    use_body_only = bool(same_endpoint) and not qparams_tuple
    inc_preview = _fast_preview_str(incoming, fields_tuple, qparams_tuple, body_only=use_body_only)
    inc_len = len(inc_preview)
    inc_tokens = _preview_tokens(inc_preview)

    def _rank_key(idx: int) -> tuple[float, int]:
        cand_preview = _fast_preview_str(
            pool[idx], fields_tuple, qparams_tuple, body_only=use_body_only
        )
        cand_len = len(cand_preview)
        total_len = cand_len + inc_len
        len_sim = (2.0 * min(cand_len, inc_len) / total_len) if total_len else 1.0
        if not inc_tokens:
            score = len_sim
        else:
            cand_tokens = _preview_tokens(cand_preview)
            if not cand_tokens:
                score = len_sim * 0.25
            else:
                inter = len(inc_tokens & cand_tokens)
                union = len(inc_tokens) + len(cand_tokens) - inter
                tok_sim = inter / union if union else 1.0
                score = 0.75 * tok_sim + 0.25 * len_sim
        # Negative idx preserves earlier-candidate tie-breaking matching max() semantics.
        return (score, -idx)

    top_indices = heapq.nlargest(_CANDIDATE_PRERANK_TOP_K, range(len(pool)), key=_rank_key)
    return [pool[i] for i in top_indices]


def _select_closest_with_lines(
    incoming: RecordedRequest,
    incoming_lines: list[str],
    candidates: Sequence[RecordedRequest],
    *,
    fields_tuple: tuple[str, ...],
    qparams_tuple: tuple[str, ...],
) -> tuple[RecordedRequest, list[str]]:
    pool = _narrow_and_prerank_candidates(
        incoming,
        candidates,
        fields_tuple=fields_tuple,
        qparams_tuple=qparams_tuple,
    )
    incoming_text = "\n".join(incoming_lines)
    sm = difflib.SequenceMatcher(None, "", incoming_text)
    best_ratio = -1.0
    best_candidate = pool[0]
    best_lines: list[str] | None = None

    for cand in pool:
        cand_lines = _render_request_for_diff(
            cand, ignore_fields=fields_tuple, ignore_query_params=qparams_tuple
        )
        cand_text = "\n".join(cand_lines)
        if cand_text == incoming_text:
            return cand, cand_lines
        sm.set_seq1(cand_text)
        if best_ratio >= 0.0:
            if sm.real_quick_ratio() <= best_ratio:
                continue
            if sm.quick_ratio() <= best_ratio:
                continue
        ratio = sm.ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_candidate = cand
            best_lines = cand_lines
            if best_ratio >= 1.0:
                break

    if best_lines is None:
        best_lines = _render_request_for_diff(
            best_candidate, ignore_fields=fields_tuple, ignore_query_params=qparams_tuple
        )
    return best_candidate, best_lines


def find_closest_request(
    incoming: RecordedRequest,
    candidates: Sequence[RecordedRequest],
    *,
    ignore_fields: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
) -> RecordedRequest | None:
    """Return the recorded candidate request most similar to `incoming`."""
    if not candidates:
        return None
    fields_tuple = tuple(f.strip() for f in ignore_fields if f.strip())
    qparams_tuple = tuple(ignore_query_params)
    incoming_lines = _render_request_for_diff(
        incoming, ignore_fields=fields_tuple, ignore_query_params=qparams_tuple
    )
    best_candidate, _ = _select_closest_with_lines(
        incoming,
        incoming_lines,
        candidates,
        fields_tuple=fields_tuple,
        qparams_tuple=qparams_tuple,
    )
    return best_candidate


def format_request_diff(
    incoming: RecordedRequest,
    candidates: Sequence[RecordedRequest],
    *,
    ignore_fields: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
    max_lines: int = 40,
    closest: RecordedRequest | None = None,
) -> str:
    """Format a compact semantic summary + unified diff against the closest recorded request."""
    if closest is None and not candidates:
        return "(cassette contains no recorded requests)"

    fields_tuple = tuple(f.strip() for f in ignore_fields if f.strip())
    qparams_tuple = tuple(ignore_query_params)
    incoming_lines = _render_request_for_diff(
        incoming, ignore_fields=fields_tuple, ignore_query_params=qparams_tuple
    )

    if closest is not None:
        best_candidate = closest
        recorded_lines = _render_request_for_diff(
            closest, ignore_fields=fields_tuple, ignore_query_params=qparams_tuple
        )
    else:
        best_candidate, recorded_lines = _select_closest_with_lines(
            incoming,
            incoming_lines,
            candidates,
            fields_tuple=fields_tuple,
            qparams_tuple=qparams_tuple,
        )
    rec_body = strip_ignored_fields(best_candidate.body, fields_tuple)
    inc_body = strip_ignored_fields(incoming.body, fields_tuple)
    changed_paths = summarize_json_diff(rec_body, inc_body)

    diff_lines = list(
        difflib.unified_diff(
            recorded_lines,
            incoming_lines,
            fromfile="recorded",
            tofile="incoming",
            lineterm="",
        )
    )
    if changed_paths:
        diff_lines = [f"Changed JSON fields: {', '.join(changed_paths)}", *diff_lines]
    if len(diff_lines) > max_lines:
        diff_lines = diff_lines[:max_lines] + ["... (diff truncated)"]
    return "\n".join(diff_lines)

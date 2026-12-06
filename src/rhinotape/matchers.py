"""Composable custom_matcher builders for TapeSession request matching."""

from __future__ import annotations

import difflib
import math
import re
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import unquote, urlsplit

from rhinotape.models import RecordedRequest

RequestMatcher = Callable[[RecordedRequest, RecordedRequest], bool]
_MISSING: Any = object()
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_GEMINI_MODEL_PATH_RE = re.compile(r"/models/([^/:]+):(?:streamGenerateContent|generateContent)$")
_BEDROCK_MODEL_PATH_RE = re.compile(
    r"/model/([^/]+)/(?:converse(?:-stream)?|invoke(?:-with-response-stream)?)$"
)
_TOKEN_RE = re.compile(r"\w+")
_SYSTEM_FIELDS = frozenset({"system", "instructions", "systemInstruction", "system_prompt"})
_TOOL_FIELDS = frozenset(
    {"tools", "functions", "function_call", "tool_choice", "toolConfig", "parallel_tool_calls"}
)
_SAMPLING_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "max_output_tokens",
        "max_completion_tokens",
        "seed",
        "metadata",
        "user",
        "stream",
        "stream_options",
        "inferenceConfig",
        "generationConfig",
    }
)


def _get_dot_path(node: Any, path: str) -> Any:
    cur = node
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return _MISSING
        else:
            return _MISSING
    return cur


def _is_subset(subset: Any, superset: Any) -> bool:
    if isinstance(subset, dict):
        if not isinstance(superset, dict):
            return False
        return all(k in superset and _is_subset(v, superset[k]) for k, v in subset.items())
    if isinstance(subset, list):
        if not isinstance(superset, list) or len(subset) != len(superset):
            return False
        return all(_is_subset(a, b) for a, b in zip(subset, superset, strict=False))
    return bool(subset == superset)


def match_method() -> RequestMatcher:
    """Match when recorded and incoming HTTP methods are equal (case-insensitive)."""

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        return recorded.method.upper() == incoming.method.upper()

    return _matcher


def match_path() -> RequestMatcher:
    """Match when recorded and incoming URL paths are equal."""

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        return urlsplit(recorded.url).path == urlsplit(incoming.url).path

    return _matcher


def match_json_subset(keys: Iterable[str] | None = None) -> RequestMatcher:
    """Match JSON bodies on present dot-path `keys` or a recursive recorded subset.

    Selected paths must exist in both bodies and have equal values. When `keys` is None,
    dicts allow extra incoming keys; lists compare recursively in order with equal lengths.
    """
    key_tuple = tuple(k.strip() for k in keys if k.strip()) if keys is not None else None

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        if key_tuple is not None:
            for key in key_tuple:
                rec_val = _get_dot_path(recorded.body, key)
                inc_val = _get_dot_path(incoming.body, key)
                if rec_val is _MISSING or inc_val is _MISSING or rec_val != inc_val:
                    return False
            return True
        return _is_subset(recorded.body, incoming.body)

    return _matcher


def match_all(*matchers: RequestMatcher) -> RequestMatcher:
    """Logical AND combinator over multiple RequestMatchers."""

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        return all(m(recorded, incoming) for m in matchers)

    return _matcher


def match_any(*matchers: RequestMatcher) -> RequestMatcher:
    """Logical OR combinator over multiple RequestMatchers."""

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        return any(m(recorded, incoming) for m in matchers)

    return _matcher


def match_json_regex(path: str, pattern: str | re.Pattern[str]) -> RequestMatcher:
    """Match when dot-path `path` in both recorded and incoming bodies matches `pattern`."""
    compiled = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern)

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_val = _get_dot_path(recorded.body, path)
        inc_val = _get_dot_path(incoming.body, path)
        if rec_val is _MISSING or inc_val is _MISSING:
            return False
        return bool(compiled.search(str(rec_val))) and bool(compiled.search(str(inc_val)))

    return _matcher


def _lookup_header(headers: dict[str, str], target_lower: str) -> str | None:
    for k, v in headers.items():
        if k.lower() == target_lower:
            return v
    return None


def match_header_equals(
    name: str,
    value: str | None = None,
    *,
    case_sensitive: bool = False,
) -> RequestMatcher:
    """Match on a specific HTTP header (exact equality or matching a fixed expected value)."""
    target_lower = name.lower().strip()

    def _norm(s: str | None) -> str | None:
        if s is None:
            return None
        return s if case_sensitive else s.lower()

    expected_norm = _norm(value)

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_val = _norm(_lookup_header(recorded.headers, target_lower))
        inc_val = _norm(_lookup_header(incoming.headers, target_lower))
        if expected_norm is not None:
            return rec_val == expected_norm and inc_val == expected_norm
        return rec_val == inc_val

    return _matcher


def _flatten_text_value(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif "content" in item:
                    sub = _flatten_text_value(item["content"])
                    if sub:
                        parts.append(sub)
                elif isinstance(item.get("parts"), list):
                    sub = _flatten_text_value(item["parts"])
                    if sub:
                        parts.append(sub)
        return "\n".join(parts) if parts else None
    if isinstance(val, dict):
        if isinstance(val.get("text"), str):
            return str(val["text"])
        if "content" in val:
            return _flatten_text_value(val["content"])
    return None


def _extract_prompt_text(body: Any, path: str | None) -> str | None:
    if path is not None:
        val = _get_dot_path(body, path)
        if val is _MISSING:
            return None
        flat = _flatten_text_value(val)
        return flat if flat is not None else str(val)
    if isinstance(body, str):
        return body
    if not isinstance(body, dict):
        return None
    # Auto-detect common LLM prompt containers (OpenAI, Anthropic, Gemini, Ollama, Cohere, Bedrock)
    for key in ("messages", "input", "contents", "prompt", "message"):
        if key in body:
            extracted = _flatten_text_value(body[key])
            if extracted is not None:
                return extracted
    return None


def _fuzzy_ratio_at_least(left: str, right: str, threshold: float) -> bool:
    if left == right or threshold == 0.0:
        return True
    total_len = len(left) + len(right)
    if total_len == 0:
        return True
    if (2.0 * min(len(left), len(right))) / total_len < threshold:
        return False
    sm = difflib.SequenceMatcher(None, left, right)
    return sm.quick_ratio() >= threshold and sm.ratio() >= threshold


def match_fuzzy_text(
    path: str | None = None,
    *,
    threshold: float = 0.85,
    case_sensitive: bool = False,
    normalize_whitespace: bool = True,
    scorer: Callable[[str, str], float] | None = None,
) -> RequestMatcher:
    """Match requests when extracted prompt/field text meets a similarity threshold.

    When `path` is None, automatically extracts prompt text from common LLM request formats
    (`messages`, `input`, `contents`, `prompt`, `message`, or a plain string body).
    Uses stdlib `difflib.SequenceMatcher` by default, or a pluggable `scorer(a, b) -> float`.
    """
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}")

    def _normalize(text: str) -> str:
        out = " ".join(text.split()) if normalize_whitespace else text
        return out if case_sensitive else out.lower()

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_raw = _extract_prompt_text(recorded.body, path)
        inc_raw = _extract_prompt_text(incoming.body, path)
        if rec_raw is None or inc_raw is None:
            return False
        rec_norm = _normalize(rec_raw)
        inc_norm = _normalize(inc_raw)
        if scorer is not None:
            score = float(scorer(rec_norm, inc_norm))
            return math.isfinite(score) and score >= threshold
        return _fuzzy_ratio_at_least(rec_norm, inc_norm, threshold)

    return _matcher


def normalize_dynamic_prompt(
    text: str,
    *,
    extra_patterns: Iterable[str | re.Pattern[str]] = (),
) -> str:
    """Replace dynamic UUIDs, ISO-8601 timestamps, and custom regex patterns in prompt text."""
    out = text
    if "-" in out:
        out = _UUID_RE.sub("<UUID>", out)
        out = _ISO_TS_RE.sub("<ISO_TS>", out)
    for raw_pat in extra_patterns:
        pat = raw_pat if isinstance(raw_pat, re.Pattern) else re.compile(raw_pat)
        out = pat.sub("<DYNAMIC>", out)
    return out


def _normalize_dynamic_node(
    node: Any,
    compiled_extra: tuple[re.Pattern[str], ...] = (),
) -> Any:
    if isinstance(node, str):
        out = node
        if "-" in out:
            out = _UUID_RE.sub("<UUID>", out)
            out = _ISO_TS_RE.sub("<ISO_TS>", out)
        for pat in compiled_extra:
            out = pat.sub("<DYNAMIC>", out)
        return out
    if isinstance(node, list):
        changed = False
        out_list: list[Any] = []
        for item in node:
            norm_item = _normalize_dynamic_node(item, compiled_extra)
            if norm_item is not item:
                changed = True
            out_list.append(norm_item)
        return out_list if changed else node
    if isinstance(node, dict):
        changed = False
        out_dict: dict[str, Any] = {}
        for k, v in node.items():
            norm_v = _normalize_dynamic_node(v, compiled_extra)
            if norm_v is not v:
                changed = True
            out_dict[k] = norm_v
        return out_dict if changed else node
    return node


def _extract_user_turns(body: Any) -> list[str] | None:
    if isinstance(body, str):
        return [body]
    if not isinstance(body, dict):
        return None
    if isinstance(body.get("messages"), list):
        turns: list[str] = []
        for msg in body["messages"]:
            if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
                flat = _flatten_text_value(msg.get("content"))
                if flat is not None:
                    turns.append(flat)
        return turns
    if "input" in body:
        inp = body["input"]
        if isinstance(inp, str):
            return [inp]
        if isinstance(inp, list):
            turns = []
            for item in inp:
                if isinstance(item, str):
                    turns.append(item)
                elif isinstance(item, dict) and str(item.get("role", "")).lower() == "user":
                    flat = _flatten_text_value(item.get("content"))
                    if flat is not None:
                        turns.append(flat)
            return turns
    if isinstance(body.get("contents"), list):
        turns = []
        for item in body["contents"]:
            if isinstance(item, dict):
                role = str(item.get("role", "user")).lower()
                if role == "user":
                    flat = _flatten_text_value(item.get("parts"))
                    if flat is not None:
                        turns.append(flat)
        return turns
    for single_key in ("message", "prompt"):
        if isinstance(body.get(single_key), str):
            return [str(body[single_key])]
    return None


def _model_name(request: RecordedRequest) -> str | None:
    body = request.body
    model = body.get("model") if isinstance(body, dict) else None
    if isinstance(model, str) and model.strip():
        return model.strip()
    path = urlsplit(request.url).path
    match = _GEMINI_MODEL_PATH_RE.search(path) or _BEDROCK_MODEL_PATH_RE.search(path)
    return unquote(match.group(1)) if match else None


def match_model(expected: str | None = None, *, case_sensitive: bool = False) -> RequestMatcher:
    """Match declared model IDs in the JSON body or a Gemini/Bedrock URL."""

    def normalize(value: str) -> str:
        return value if case_sensitive else value.casefold()

    def matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        left, right = _model_name(recorded), _model_name(incoming)
        if not left or not right:
            return False
        return normalize(left) == normalize(right) and (
            expected is None or normalize(left) == normalize(expected)
        )

    return matcher


def _system_prompt(body: Any) -> str | None:
    if not isinstance(body, dict):
        return None
    for key in ("system", "instructions", "systemInstruction", "preamble"):
        value = body.get(key)
        if key == "systemInstruction" and isinstance(value, dict):
            value = value.get("parts")
        flat = _flatten_text_value(value)
        if flat:
            return flat
    for key in ("messages", "input"):
        messages = body.get(key)
        if isinstance(messages, list):
            parts = [
                text
                for message in messages
                if isinstance(message, dict) and message.get("role") in ("system", "developer")
                if (text := _flatten_text_value(message.get("content"))) is not None
            ]
            if parts:
                return "\n".join(parts)
    return None


def _last_user_message(body: Any) -> str | None:
    turns = _extract_user_turns(body)
    return turns[-1] if turns else None


def _match_extracted_text(
    extract: Callable[[Any], str | None],
    threshold: float | None,
    *,
    normalize_whitespace: bool = False,
) -> RequestMatcher:
    if threshold is not None and (
        isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 <= threshold <= 1
    ):
        raise ValueError("fuzzy_threshold must be a finite float in [0, 1]")

    def matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        left, right = extract(recorded.body), extract(incoming.body)
        if left is None or right is None:
            return False
        if normalize_whitespace:
            left, right = " ".join(left.split()), " ".join(right.split())
        if threshold is None:
            return left == right
        return _fuzzy_ratio_at_least(left, right, threshold)

    return matcher


def match_system_prompt(*, fuzzy_threshold: float | None = None) -> RequestMatcher:
    """Compare extracted system instructions across provider request formats."""
    return _match_extracted_text(_system_prompt, fuzzy_threshold)


def match_last_user_message(
    *, fuzzy_threshold: float | None = None, normalize_whitespace: bool = True
) -> RequestMatcher:
    """Compare only the latest user turn, including multipart text turns."""
    return _match_extracted_text(
        _last_user_message, fuzzy_threshold, normalize_whitespace=normalize_whitespace
    )


def match_user_messages(
    *,
    last_n: int | None = None,
    normalize_whitespace: bool = True,
    strip_dynamic: bool = False,
) -> RequestMatcher:
    """Match LLM requests on ordered user-role messages, ignoring system/tools/sampling tweaks."""
    if last_n is not None and (isinstance(last_n, bool) or last_n < 1):
        raise ValueError(f"last_n must be a positive integer >= 1 or None, got {last_n!r}")

    def _clean_turns(turns: list[str]) -> list[str]:
        selected = turns[-last_n:] if last_n is not None else turns
        cleaned: list[str] = []
        for t in selected:
            val = normalize_dynamic_prompt(t) if strip_dynamic else t
            cleaned.append(" ".join(val.split()) if normalize_whitespace else val)
        return cleaned

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_turns = _extract_user_turns(recorded.body)
        inc_turns = _extract_user_turns(incoming.body)
        if rec_turns is None or inc_turns is None:
            return False
        if last_n is None:
            if len(rec_turns) != len(inc_turns):
                return False
        elif min(len(rec_turns), last_n) != min(len(inc_turns), last_n):
            return False
        return _clean_turns(rec_turns) == _clean_turns(inc_turns)

    return _matcher


_DEFAULT_NOISE_DROP_KEYS: frozenset[str] = _SYSTEM_FIELDS | _TOOL_FIELDS | _SAMPLING_FIELDS
_SYSTEM_ROLES: frozenset[str] = frozenset({"system", "developer"})
_MSG_CONTAINERS: frozenset[str] = frozenset({"messages", "input", "contents"})


def _build_noise_drop_keys(*, ignore_tools: bool, ignore_sampling: bool) -> frozenset[str]:
    if ignore_tools and ignore_sampling:
        return _DEFAULT_NOISE_DROP_KEYS
    drop: set[str] = set(_SYSTEM_FIELDS)
    if ignore_tools:
        drop |= _TOOL_FIELDS
    if ignore_sampling:
        drop |= _SAMPLING_FIELDS
    return frozenset(drop)


def _strip_llm_noise(
    body: Any,
    *,
    ignore_tools: bool,
    ignore_sampling: bool,
    strip_dynamic: bool,
    _drop_keys: frozenset[str] | None = None,
) -> Any:
    if not isinstance(body, dict):
        return _normalize_dynamic_node(body) if strip_dynamic else body
    drop_keys = (
        _drop_keys
        if _drop_keys is not None
        else _build_noise_drop_keys(ignore_tools=ignore_tools, ignore_sampling=ignore_sampling)
    )

    cleaned: dict[str, Any] = {}
    for k, v in body.items():
        if k in drop_keys:
            continue
        if k in _MSG_CONTAINERS and isinstance(v, list):
            kept: list[Any] = []
            for item in v:
                if isinstance(item, dict):
                    role = item.get("role")
                    if isinstance(role, str) and role.lower() in _SYSTEM_ROLES:
                        continue
                kept.append(_normalize_dynamic_node(item) if strip_dynamic else item)
            cleaned[k] = kept
        else:
            cleaned[k] = _normalize_dynamic_node(v) if strip_dynamic else v
    return cleaned


def extract_heal_primary_body(body: Any) -> Any:
    """Return normalized body structure used by default primary auto-healing."""
    return _strip_llm_noise(
        body,
        ignore_tools=True,
        ignore_sampling=True,
        strip_dynamic=True,
        _drop_keys=_DEFAULT_NOISE_DROP_KEYS,
    )


def extract_heal_secondary_turns(body: Any) -> list[str] | None:
    """Return normalized user-turn list used by default secondary auto-healing."""
    turns = _extract_user_turns(body)
    if turns is None:
        return None
    return [" ".join(normalize_dynamic_prompt(t).split()) for t in turns]


def match_without_system_prompt(
    *,
    ignore_tools: bool = True,
    ignore_sampling: bool = True,
    strip_dynamic: bool = False,
) -> RequestMatcher:
    """Match LLM requests structurally while stripping system prompts, tools, and sampling."""
    drop_keys = _build_noise_drop_keys(ignore_tools=ignore_tools, ignore_sampling=ignore_sampling)

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_norm = _strip_llm_noise(
            recorded.body,
            ignore_tools=ignore_tools,
            ignore_sampling=ignore_sampling,
            strip_dynamic=strip_dynamic,
            _drop_keys=drop_keys,
        )
        inc_norm = _strip_llm_noise(
            incoming.body,
            ignore_tools=ignore_tools,
            ignore_sampling=ignore_sampling,
            strip_dynamic=strip_dynamic,
            _drop_keys=drop_keys,
        )
        return bool(rec_norm == inc_norm)

    return _matcher


def match_normalized_prompt(
    path: str | None = None,
    *,
    extra_patterns: Iterable[str | re.Pattern[str]] = (),
    case_sensitive: bool = False,
    normalize_whitespace: bool = True,
) -> RequestMatcher:
    """Match prompts after normalizing UUIDs, ISO timestamps, and custom dynamic patterns."""
    compiled_extra = tuple(
        p if isinstance(p, re.Pattern) else re.compile(p) for p in extra_patterns
    )

    def _norm(text: str) -> str:
        out = normalize_dynamic_prompt(text, extra_patterns=compiled_extra)
        if normalize_whitespace:
            out = " ".join(out.split())
        return out if case_sensitive else out.lower()

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_raw = _extract_prompt_text(recorded.body, path)
        inc_raw = _extract_prompt_text(incoming.body, path)
        if rec_raw is None or inc_raw is None:
            return False
        return _norm(rec_raw) == _norm(inc_raw)

    return _matcher


def match_token_jaccard(
    path: str | None = None,
    *,
    threshold: float = 0.80,
    ngram: int = 2,
    case_sensitive: bool = False,
) -> RequestMatcher:
    """O(N) token n-gram Jaccard similarity matcher suited for large RAG prompts."""
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be a finite float in [0.0, 1.0], got {threshold!r}")
    if isinstance(ngram, bool) or not isinstance(ngram, int) or ngram < 1:
        raise ValueError(f"ngram must be a positive integer >= 1, got {ngram!r}")

    def _shingles(text: str) -> set[tuple[str, ...]]:
        norm = text if case_sensitive else text.lower()
        tokens = _TOKEN_RE.findall(norm)
        if not tokens:
            return set()
        if len(tokens) < ngram:
            return {tuple(tokens)}
        return {tuple(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)}

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        rec_raw = _extract_prompt_text(recorded.body, path)
        inc_raw = _extract_prompt_text(incoming.body, path)
        if rec_raw is None or inc_raw is None:
            return False
        if rec_raw == inc_raw:
            return True
        s_a = _shingles(rec_raw)
        s_b = _shingles(inc_raw)
        if not s_a and not s_b:
            return True
        if not s_a or not s_b:
            return threshold == 0.0
        len_a, len_b = len(s_a), len(s_b)
        if threshold > 0.0 and (min(len_a, len_b) / max(len_a, len_b)) < threshold:
            return False
        inter_len = len(s_a & s_b)
        union_len = len_a + len_b - inter_len
        return (inter_len / union_len) >= threshold

    return _matcher

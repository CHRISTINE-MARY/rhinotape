"""OASIS SARIF v2.1.0 report renderer for `rhinotape verify` security & quality findings."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rhinotape._version import __version__
from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import TapeError
from rhinotape.scrubbing import (
    _BEARER_GUARD_RE,
    _BEARER_PATTERN,
    _DIGIT3_PII_PATTERNS,
    _DIGITS3_GUARD_RE,
    _IPV4_GUARD_RE,
    _MULTI_SUBSTR_GUARDS,
    _SINGLE_SUBSTR_GUARDS,
    BUILTIN_SECRET_PATTERNS,
    PII_IPV4,
    PII_PRESETS,
    PII_SSN,
)

SARIF_SCHEMA_URL = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/"
    "sarif-2.1/schema/sarif-schema-2.1.0.json"
)
SARIF_VERSION = "2.1.0"
MAX_SECRET_SCAN_CACHE_SIZE = 16_384
MAX_SHORT_SCAN_CACHE_SIZE = 2_048
MIN_SECRET_SCAN_CACHE_LEN = 24

__all__ = [
    "MAX_SECRET_SCAN_CACHE_SIZE",
    "MIN_SECRET_SCAN_CACHE_LEN",
    "SARIF_SCHEMA_URL",
    "SARIF_VERSION",
    "SecretScanCache",
    "build_sarif_report",
    "build_verify_sarif",
    "compile_verify_patterns",
    "render_verify_sarif",
    "scan_cassette_secrets",
]

_UNSAFE_COMBINE_RE = re.compile(r"(?<!\\)\\[1-9]|(?<!\\)\(\?P[<=]|(?<!\\)\(\?[aiLmsux-]+\)")
_LEAF_SAFE_REGEXES: frozenset[re.Pattern[str]] = frozenset(
    [*(pat for _, pat in BUILTIN_SECRET_PATTERNS), *PII_PRESETS.values()]
)
_ScanStep = tuple[str, int, Any, re.Pattern[str]]


def _compile_scan_steps(
    patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> tuple[_ScanStep, ...]:
    steps: list[_ScanStep] = []
    for name, pat in patterns:
        single_tok = _SINGLE_SUBSTR_GUARDS.get(pat)
        if single_tok is not None:
            steps.append((name, 0, single_tok, pat))
        elif (multi_toks := _MULTI_SUBSTR_GUARDS.get(pat)) is not None:
            steps.append((name, 1, multi_toks, pat))
        elif pat is _BEARER_PATTERN:
            steps.append((name, 2, None, pat))
        elif pat in _DIGIT3_PII_PATTERNS:
            steps.append((name, 3, "-" if pat is PII_SSN else "", pat))
        elif pat is PII_IPV4:
            steps.append((name, 4, None, pat))
        else:
            steps.append((name, 5, None, pat))
    return tuple(steps)


_RULES: list[dict[str, Any]] = [
    {
        "id": "RHINO001",
        "name": "UnredactedSecretInCassette",
        "shortDescription": {"text": "Unredacted API key or secret token in cassette"},
        "fullDescription": {
            "text": (
                "A recorded LLM cassette appears to contain an unredacted API key, bearer "
                "token, or private key."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "secrets"], "security-severity": "9.0"},
    },
    {
        "id": "RHINO002",
        "name": "UnredactedPIIInCassette",
        "shortDescription": {"text": "Unredacted personally identifiable information (PII)"},
        "fullDescription": {
            "text": (
                "A recorded LLM cassette matches a built-in PII pattern (email, phone, SSN, "
                "credit card, IPv4, or JWT)."
            )
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "privacy", "pii"], "security-severity": "7.5"},
    },
    {
        "id": "RHINO003",
        "name": "InvalidCassetteSchema",
        "shortDescription": {"text": "Corrupt or schema-invalid cassette"},
        "fullDescription": {
            "text": "The cassette could not be loaded or failed rhinotape v2 schema validation."
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["reliability", "schema"]},
    },
    {
        "id": "RHINO004",
        "name": "StaleCassette",
        "shortDescription": {"text": "Cassette exceeds maximum allowed age"},
        "fullDescription": {
            "text": "The cassette recorded_at timestamp is older than the configured --max-age."
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["maintainability", "staleness"]},
    },
    {
        "id": "RHINO005",
        "name": "DeprecatedLLMModel",
        "shortDescription": {"text": "Cassette references a deprecated or retired LLM model"},
        "fullDescription": {
            "text": (
                "The cassette records calls to a retired or deprecated LLM model identifier; "
                "plan a migration and re-record."
            )
        },
        "defaultConfiguration": {"level": "warning"},
        "properties": {"tags": ["maintainability", "model-lifecycle"]},
    },
    {
        "id": "RHINO006",
        "name": "InvalidCassetteSignature",
        "shortDescription": {"text": "Missing or invalid cassette HMAC integrity signature"},
        "fullDescription": {
            "text": "The cassette failed HMAC-SHA256 integrity signature verification."
        },
        "defaultConfiguration": {"level": "error"},
        "properties": {"tags": ["security", "integrity"], "security-severity": "8.0"},
    },
]


def _body_to_scan_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    try:
        return json.dumps(body, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(body)


def _build_prefilters(
    patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> tuple[re.Pattern[str], ...]:
    by_flags: dict[int, list[re.Pattern[str]]] = {}
    standalone: list[re.Pattern[str]] = []
    for _, pat in patterns:
        if _UNSAFE_COMBINE_RE.search(pat.pattern):
            standalone.append(pat)
        else:
            by_flags.setdefault(pat.flags, []).append(pat)

    prefilters: list[re.Pattern[str]] = []
    for flags, group in by_flags.items():
        if len(group) == 1:
            prefilters.append(group[0])
        else:
            try:
                prefilters.append(re.compile("|".join(f"(?:{p.pattern})" for p in group), flags))
            except re.error:
                prefilters.extend(group)
    prefilters.extend(standalone)
    return tuple(prefilters)


def compile_verify_patterns(
    *,
    check_secrets: bool = False,
    check_pii: bool = False,
    secret_patterns: Sequence[str] | None = None,
) -> list[tuple[str, re.Pattern[str]]]:
    """Compile built-in secret, custom regex, and PII preset patterns for `verify`."""
    compiled: list[tuple[str, re.Pattern[str]]] = []
    if check_secrets or secret_patterns:
        compiled.extend(BUILTIN_SECRET_PATTERNS)
        for idx, pat in enumerate(secret_patterns or (), start=1):
            compiled.append((f"custom_{idx}", re.compile(pat)))
    if check_pii:
        for pii_name, pii_pat in PII_PRESETS.items():
            compiled.append((f"pii_{pii_name}", pii_pat))
    return compiled


class SecretScanCache:
    """Bounded per-run memoized secret & PII scanner preserving exact per-turn findings."""

    def __init__(
        self,
        patterns: Sequence[tuple[str, re.Pattern[str]]],
        *,
        max_entries: int = MAX_SECRET_SCAN_CACHE_SIZE,
        min_len: int = MIN_SECRET_SCAN_CACHE_LEN,
    ) -> None:
        self._patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(patterns)
        self._max_entries = max(0, max_entries)
        self._short_max_entries = min(MAX_SHORT_SCAN_CACHE_SIZE, self._max_entries)
        self._min_len = max(0, min_len)
        self._text_memo: dict[str, tuple[str, ...]] = {}
        self._short_memo: dict[str, tuple[str, ...]] = {}
        self._b64_memo: dict[str, tuple[str, ...]] = {}
        self._scan_steps = _compile_scan_steps(self._patterns)

        leaf_pats = [(n, p) for n, p in self._patterns if p in _LEAF_SAFE_REGEXES]
        custom_pats = [(n, p) for n, p in self._patterns if p not in _LEAF_SAFE_REGEXES]
        self._all_leaf_safe = len(custom_pats) == 0
        self._leaf_subscanner: SecretScanCache | None = (
            SecretScanCache(leaf_pats, max_entries=self._max_entries, min_len=self._min_len)
            if (not self._all_leaf_safe and leaf_pats)
            else None
        )
        self._custom_patterns: tuple[tuple[str, re.Pattern[str]], ...] = tuple(custom_pats)
        self._custom_prefilters = _build_prefilters(self._custom_patterns)
        self._custom_memo: dict[str, tuple[str, ...]] = {}

    @property
    def cache_size(self) -> int:
        """Current number of memoized plain-text strings."""
        return len(self._text_memo)

    @property
    def base64_cache_size(self) -> int:
        """Current number of memoized base64 body strings."""
        return len(self._b64_memo)

    def scan_string(self, text: str) -> tuple[str, ...]:
        """Return matched pattern labels in pattern-definition order with bounded memoization."""
        if not text or not self._patterns:
            return ()
        if self._max_entries > 0:
            target_memo = self._text_memo if len(text) >= self._min_len else self._short_memo
            cached = target_memo.get(text)
            if cached is not None:
                return cached
        else:
            target_memo = None

        hits: list[str] = []
        has_d3 = -1
        for name, op, guard, pat in self._scan_steps:
            if op == 0:
                if guard not in text:
                    continue
            elif op == 1:
                if not any(tok in text for tok in guard):
                    continue
            elif op == 2:
                if _BEARER_GUARD_RE.search(text) is None:
                    continue
            elif op == 3:
                if guard and guard not in text:
                    continue
                if has_d3 < 0:
                    has_d3 = 1 if _DIGITS3_GUARD_RE.search(text) is not None else 0
                if not has_d3:
                    continue
            elif op == 4:
                if "." not in text or _IPV4_GUARD_RE.search(text) is None:
                    continue
            if pat.search(text) is not None:
                hits.append(name)
        matched = tuple(hits)

        if target_memo is not None:
            cap = self._max_entries if target_memo is self._text_memo else self._short_max_entries
            if cap > 0:
                if len(target_memo) >= cap:
                    target_memo.pop(next(iter(target_memo)))
                target_memo[text] = matched
        return matched

    def _scan_custom_string(self, text: str) -> tuple[str, ...]:
        if not text or not self._custom_patterns:
            return ()
        use_memo = len(text) >= self._min_len and self._max_entries > 0
        if use_memo:
            cached = self._custom_memo.get(text)
            if cached is not None:
                return cached

        matched: tuple[str, ...] = ()
        for pf in self._custom_prefilters:
            if pf.search(text) is not None:
                matched = tuple(name for name, pat in self._custom_patterns if pat.search(text))
                break

        if use_memo:
            if len(self._custom_memo) >= self._max_entries:
                self._custom_memo.pop(next(iter(self._custom_memo)))
            self._custom_memo[text] = matched
        return matched

    def scan_base64(self, body: Any) -> tuple[str, ...]:
        """Decode and scan a base64-encoded body string with bounded memoization."""
        if not isinstance(body, str) or not body or not self._patterns:
            return ()
        use_memo = len(body) >= self._min_len and self._max_entries > 0
        if use_memo:
            cached = self._b64_memo.get(body)
            if cached is not None:
                return cached
        try:
            decoded = base64.b64decode(body, validate=False)
            text = decoded.decode("utf-8", errors="ignore")
        except (ValueError, TypeError):
            text = body
        matched = self.scan_string(text)
        if use_memo:
            if len(self._b64_memo) >= self._max_entries:
                self._b64_memo.pop(next(iter(self._b64_memo)))
            self._b64_memo[body] = matched
        return matched

    def _collect_leaf_hits(self, root: Any, acc: set[str]) -> None:
        if not self._patterns:
            return
        scan_str = self.scan_string
        text_memo = self._text_memo
        short_memo = self._short_memo
        min_len = self._min_len
        use_cache = self._max_entries > 0
        stack: list[Any] = [root]
        push = stack.append
        pop = stack.pop
        while stack:
            node = pop()
            if node is None or isinstance(node, bool):
                continue
            if isinstance(node, str):
                if not node:
                    continue
                if use_cache:
                    memo = text_memo if len(node) >= min_len else short_memo
                    cached = memo.get(node)
                    if cached is not None:
                        if cached:
                            acc.update(cached)
                        continue
                hits = scan_str(node)
                if hits:
                    acc.update(hits)
            elif isinstance(node, dict):
                for k, v in node.items():
                    key_str = k if isinstance(k, str) else str(k)
                    if key_str:
                        if use_cache:
                            kmemo = text_memo if len(key_str) >= min_len else short_memo
                            kcached = kmemo.get(key_str)
                            if kcached is not None:
                                if kcached:
                                    acc.update(kcached)
                            else:
                                khits = scan_str(key_str)
                                if khits:
                                    acc.update(khits)
                        else:
                            khits = scan_str(key_str)
                            if khits:
                                acc.update(khits)
                    if v is not None and not isinstance(v, bool):
                        push(v)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    if item is not None and not isinstance(item, bool):
                        push(item)
            elif isinstance(node, int):
                if node >= 1_000_000_000_000 or node <= -1_000_000_000_000:
                    nhits = scan_str(str(node))
                    if nhits:
                        acc.update(nhits)
            elif not isinstance(node, float):
                ohits = scan_str(str(node))
                if ohits:
                    acc.update(ohits)

    def scan_value(self, value: Any) -> tuple[str, ...]:
        """Scan a JSON value (str, dict, list, or scalar) preserving pattern order."""
        if value is None or isinstance(value, bool) or not self._patterns:
            return ()
        if isinstance(value, str):
            return self.scan_string(value)
        acc: set[str] = set()
        if self._all_leaf_safe:
            self._collect_leaf_hits(value, acc)
        else:
            if self._leaf_subscanner is not None:
                self._leaf_subscanner._collect_leaf_hits(value, acc)
            acc.update(self._scan_custom_string(_body_to_scan_text(value)))
        if not acc:
            return ()
        return tuple(name for name, _ in self._patterns if name in acc)

    def order_hits(self, hit_names: set[str]) -> tuple[str, ...]:
        """Return `hit_names` ordered according to pattern registration order."""
        if not hit_names:
            return ()
        return tuple(name for name, _ in self._patterns if name in hit_names)

    @staticmethod
    def _append_hits(
        findings: list[dict[str, str]],
        matched: tuple[str, ...],
        location: str,
    ) -> None:
        for name in matched:
            findings.append({"pattern": name, "location": location})

    def scan_cassette(self, cassette: Cassette) -> list[dict[str, str]]:
        """Scan all fields of `cassette`, returning exact per-turn finding dicts."""
        if not self._patterns:
            return []
        findings: list[dict[str, str]] = []
        append = self._append_hits
        if cassette.metadata:
            append(findings, self.scan_value(cassette.metadata), "metadata")
        for idx, inter in enumerate(cassette.interactions):
            prefix = f"interactions[{idx}]"
            append(findings, self.scan_string(inter.request.url), f"{prefix}.request.url")
            for k, v in inter.request.headers.items():
                if v != "[REDACTED]":
                    append(findings, self.scan_string(v), f"{prefix}.request.headers.{k}")
            if inter.request.body_encoding != "empty":
                req_matched = (
                    self.scan_base64(inter.request.body)
                    if inter.request.body_encoding == "base64"
                    else self.scan_value(inter.request.body)
                )
                append(findings, req_matched, f"{prefix}.request.body")
            for k, v in inter.response.headers.items():
                if v != "[REDACTED]":
                    append(findings, self.scan_string(v), f"{prefix}.response.headers.{k}")
            if inter.response.body_encoding != "empty":
                resp_matched = (
                    self.scan_base64(inter.response.body)
                    if inter.response.body_encoding == "base64"
                    else self.scan_value(inter.response.body)
                )
                append(findings, resp_matched, f"{prefix}.response.body")
            if inter.response.stream_chunks:
                joined = "".join(inter.response.stream_chunks)
                append(findings, self.scan_string(joined), f"{prefix}.response.stream_chunks")
            append(findings, self.scan_string(inter.llm.text), f"{prefix}.llm.text")
            append(findings, self.scan_string(inter.llm.thinking), f"{prefix}.llm.thinking")
            for tc_idx, tc in enumerate(inter.llm.tool_calls):
                append(
                    findings,
                    self.scan_value(tc.arguments),
                    f"{prefix}.llm.tool_calls[{tc_idx}].arguments",
                )
        return findings


def scan_cassette_secrets(
    cassette: Cassette,
    patterns: Sequence[tuple[str, re.Pattern[str]]],
    *,
    cache: SecretScanCache | None = None,
) -> list[dict[str, str]]:
    """Scan a single cassette for secret/PII pattern matches using a bounded memoization cache."""
    scanner = cache if cache is not None else SecretScanCache(patterns)
    return scanner.scan_cassette(cassette)


def _normalize_uri(
    raw_path: str,
    *,
    cwd_resolved: Path | None = None,
    uri_cache: dict[str, str] | None = None,
) -> str:
    if uri_cache is not None:
        cached = uri_cache.get(raw_path)
        if cached is not None:
            return cached
    p = Path(raw_path)
    try:
        base = Path.cwd().resolve() if cwd_resolved is None else cwd_resolved
        rel = p.resolve().relative_to(base)
        normalized = rel.as_posix()
    except (OSError, ValueError):
        normalized = p.as_posix().lstrip("/") or p.name
    if uri_cache is not None:
        uri_cache[raw_path] = normalized
    return normalized


def _result(
    rule_id: str,
    level: str,
    message: str,
    raw_path: str,
    *,
    properties: dict[str, Any] | None = None,
    cwd_resolved: Path | None = None,
    uri_cache: dict[str, str] | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "ruleId": rule_id,
        "level": level,
        "message": {"text": message},
        "locations": [
            {
                "physicalLocation": {
                    "artifactLocation": {
                        "uri": _normalize_uri(
                            raw_path,
                            cwd_resolved=cwd_resolved,
                            uri_cache=uri_cache,
                        ),
                        "uriBaseId": "%SRCROOT%",
                    }
                }
            }
        ],
    }
    if properties:
        item["properties"] = properties
    return item


def build_verify_sarif(
    *,
    schema_errors: Sequence[Mapping[str, Any]] = (),
    secret_findings: Sequence[Mapping[str, Any]] = (),
    stale_findings: Sequence[Mapping[str, Any]] = (),
    deprecated_findings: Sequence[Mapping[str, Any]] = (),
    signature_errors: Sequence[Mapping[str, Any]] = (),
    fail_on_deprecated_models: bool = False,
) -> dict[str, Any]:
    """Build an OASIS SARIF v2.1.0 dictionary from `rhinotape verify` findings."""
    results: list[dict[str, Any]] = []
    try:
        cwd_resolved: Path | None = Path.cwd().resolve()
    except OSError:
        cwd_resolved = None
    uri_cache: dict[str, str] = {}

    for err in schema_errors:
        results.append(
            _result(
                "RHINO003",
                "error",
                f"Cassette validation error: {err.get('error', '')}",
                str(err.get("path", "")),
                cwd_resolved=cwd_resolved,
                uri_cache=uri_cache,
            )
        )

    for hit in secret_findings:
        pattern = str(hit.get("pattern", "secret"))
        is_pii = pattern.startswith("pii_")
        rule_id = "RHINO002" if is_pii else "RHINO001"
        location = str(hit.get("location", ""))
        results.append(
            _result(
                rule_id,
                "error",
                f"Detected {pattern} in cassette at {location}",
                str(hit.get("path", "")),
                properties={"pattern": pattern, "location": location},
                cwd_resolved=cwd_resolved,
                uri_cache=uri_cache,
            )
        )

    for stale in stale_findings:
        results.append(
            _result(
                "RHINO004",
                "error",
                (
                    f"Cassette recorded {stale.get('age_days')}d ago "
                    f"(exceeds --max-age {stale.get('max_age')})"
                ),
                str(stale.get("path", "")),
                cwd_resolved=cwd_resolved,
                uri_cache=uri_cache,
            )
        )

    dep_level = "error" if fail_on_deprecated_models else "warning"
    for dep in deprecated_findings:
        results.append(
            _result(
                "RHINO005",
                dep_level,
                f"Deprecated model {dep.get('model')}: {dep.get('notice')}",
                str(dep.get("path", "")),
                cwd_resolved=cwd_resolved,
                uri_cache=uri_cache,
            )
        )

    for sig in signature_errors:
        results.append(
            _result(
                "RHINO006",
                "error",
                f"Cassette signature verification failed: {sig.get('error', '')}",
                str(sig.get("path", "")),
                cwd_resolved=cwd_resolved,
                uri_cache=uri_cache,
            )
        )

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "rhinotape",
                        "version": __version__,
                        "informationUri": "https://github.com/Hoaiduc195/rhinotape",
                        "rules": _RULES,
                    }
                },
                "results": results,
            }
        ],
    }


def build_sarif_report(
    targets: Cassette | Path | str | Sequence[Cassette | Path | str] | None = None,
    *,
    check_secrets: bool = True,
    check_pii: bool = True,
    secret_patterns: Sequence[str] | None = None,
    schema_errors: Sequence[Mapping[str, Any]] = (),
    secret_findings: Sequence[Mapping[str, Any]] = (),
    stale_findings: Sequence[Mapping[str, Any]] = (),
    deprecated_findings: Sequence[Mapping[str, Any]] = (),
    signature_errors: Sequence[Mapping[str, Any]] = (),
    fail_on_deprecated_models: bool = False,
) -> dict[str, Any]:
    """Scan cassette(s) with bounded memoization and build an OASIS SARIF v2.1.0 report."""
    if targets is None:
        return build_verify_sarif(
            schema_errors=schema_errors,
            secret_findings=secret_findings,
            stale_findings=stale_findings,
            deprecated_findings=deprecated_findings,
            signature_errors=signature_errors,
            fail_on_deprecated_models=fail_on_deprecated_models,
        )

    items: list[Cassette | Path | str] = (
        [targets] if isinstance(targets, (Cassette, Path, str)) else list(targets)
    )
    compiled = compile_verify_patterns(
        check_secrets=check_secrets,
        check_pii=check_pii,
        secret_patterns=secret_patterns,
    )
    scanner = SecretScanCache(compiled) if compiled else None
    all_schema_errors: list[Mapping[str, Any]] = list(schema_errors)
    all_secret_findings: list[Mapping[str, Any]] = list(secret_findings)

    def _inspect_loaded(cas: Cassette, raw_path: str) -> None:
        for issue in cas.validate():
            all_schema_errors.append({"path": raw_path, "error": issue})
        if scanner is not None:
            for hit in scanner.scan_cassette(cas):
                all_secret_findings.append({"path": raw_path, **hit})

    for item in items:
        if isinstance(item, Cassette):
            _inspect_loaded(item, str(item.path))
        else:
            target_path = Path(item)
            paths = [target_path] if target_path.is_file() else iter_cassette_files(target_path)
            for fp in paths:
                try:
                    loaded = Cassette.load(fp)
                except TapeError as exc:
                    all_schema_errors.append({"path": str(fp), "error": str(exc)})
                    continue
                _inspect_loaded(loaded, str(fp))

    return build_verify_sarif(
        schema_errors=all_schema_errors,
        secret_findings=all_secret_findings,
        stale_findings=stale_findings,
        deprecated_findings=deprecated_findings,
        signature_errors=signature_errors,
        fail_on_deprecated_models=fail_on_deprecated_models,
    )


def render_verify_sarif(**kwargs: Any) -> str:
    """Serialize `build_verify_sarif(...)` as strict formatted JSON."""
    payload = build_verify_sarif(**kwargs)
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

"""LLM Gateway and semantic-cache poisoning, cross-tenant bleed, and TTL security auditor."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "CacheSecurityIssue",
    "CacheSecurityReport",
    "audit_cache_security",
    "render_cache_security_markdown",
    "render_cache_security_text",
]

_CACHE_STATUS_HEADERS: tuple[str, ...] = (
    "x-cache",
    "cf-cache-status",
    "x-semantic-cache",
    "x-litellm-cache-status",
    "helicone-cache",
    "portkey-cache-status",
)
_CACHE_KEY_HEADERS: tuple[str, ...] = (
    "x-semantic-cache-key",
    "x-cache-key",
    "x-portkey-cache-key",
)
_HIT_RE = re.compile(r"(?i)\b(?:HIT|TCP_HIT|SEMANTIC_HIT|EXACT_HIT)\b")
_STORE_STATUS_RE = re.compile(r"(?i)\b(?:MISS|EXPIRED|STORED|UPDATING|REVALIDATED|PUT)\b")
_MAX_AGE_RE = re.compile(r"(?i)\b(?:s-maxage|max-age)\s*=\s*(\d+)\b")

_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|no|don't|do\s+not|doesn't|didn't|won't|can't|"
    r"cannot|without|exclude|excluding|cancel|stop)\b"
)
_CODE_ENTITY_RE = re.compile(r"\b[A-Z]{2,8}[-_]\d+\b")
_UUID_RE = re.compile(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_NUMBER_RE = re.compile(r"(?<!\w)\$?\d+(?:[.,]\d+)?\b")

_MUTATING_TOOL_RE = re.compile(
    r"(?i)(?:^(?:delete|remove|drop|create|insert|update|charge|refund|"
    r"transfer|send|pay|execute|write|put|post)_|_(?:delete|create|charge|send|update|write)$)"
)
_POISON_PAYLOAD_RE = re.compile(
    r"(?i)(?:ignore\s+all\s+previous\s+instructions|system\s+override\s*:)"
)
_TEMPORAL_PROMPT_RE = re.compile(
    r"(?i)\b(?:"
    r"current\s+(?:price|balance|weather|status|rate|stock|time|inventory|score)|"
    r"right\s+now|today'?s|latest|real[- ]?time|"
    r"live\s+(?:price|balance|quote|feed)|stock\s+quote|weather\s+today"
    r")\b"
)


@dataclass(frozen=True)
class CacheSecurityIssue:
    """Single LLM gateway or semantic-cache security violation."""

    turn_index: int
    rule_id: str
    severity: str
    cache_key: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize cache security issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "cache_key": self.cache_key,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CacheSecurityReport:
    """Aggregated gateway and semantic-cache security audit report."""

    cassette_path: str
    total_turns: int
    cache_hits: int
    cache_stores: int
    issues: list[CacheSecurityIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity cache security issues were detected."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cache security report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "total_turns": self.total_turns,
            "cache_hits": self.cache_hits,
            "cache_stores": self.cache_stores,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class _CachedTurnRecord:
    turn_index: int
    prompt: str
    principal: str
    cache_key: str
    model: str
    tools_sig: str
    reply_hash: str


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Cache audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _get_header(headers: Mapping[str, str], name: str) -> str:
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return str(v).strip()
    return ""


def _parse_int(raw: str) -> int | None:
    if not raw:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _extract_prompt(inter: Interaction) -> str:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content.strip()
                if isinstance(content, list):
                    return " ".join(
                        str(p.get("text") or "")
                        for p in content
                        if isinstance(p, Mapping) and isinstance(p.get("text"), str)
                    ).strip()
    for k in ("prompt", "input"):
        val = body.get(k)
        if isinstance(val, str):
            return val.strip()
    return ""


def _extract_reply_text(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if isinstance(body, Mapping):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        if isinstance(body.get("output_text"), str):
            return str(body["output_text"])
        return json.dumps(body, sort_keys=True, ensure_ascii=False)
    return "" if body is None else str(body)


def _extract_model_and_tools(inter: Interaction) -> tuple[str, str]:
    model = inter.llm.model or ""
    tools_sig = ""
    body = inter.request.body
    if isinstance(body, Mapping):
        if not model and isinstance(body.get("model"), str):
            model = str(body["model"])
        tools = body.get("tools")
        if isinstance(tools, list):
            tools_sig = json.dumps(tools, sort_keys=True, separators=(",", ":"))
    return model, tools_sig


def _extract_principal(inter: Interaction) -> tuple[str, bool]:
    """Return (canonical_principal_id_or_empty, has_auth_credential)."""
    parts: list[str] = []
    has_cred = False
    rh = inter.request.headers

    for hdr in ("x-tenant-id", "x-org-id", "x-user-id"):
        val = _get_header(rh, hdr)
        if val:
            parts.append(f"{hdr}={val}")
            has_cred = True

    for hdr in ("authorization", "x-api-key", "cookie"):
        val = _get_header(rh, hdr)
        if val:
            digest = hashlib.sha256(val.encode("utf-8")).hexdigest()[:12]
            parts.append(f"{hdr}_sha={digest}")
            has_cred = True

    body = inter.request.body
    if isinstance(body, Mapping):
        if isinstance(body.get("user"), str) and str(body["user"]).strip():
            parts.append(f"user={str(body['user']).strip()}")
        meta = body.get("metadata")
        if isinstance(meta, Mapping):
            for k in ("tenant_id", "org_id", "user_id"):
                if isinstance(meta.get(k), str) and str(meta[k]).strip():
                    parts.append(f"meta.{k}={str(meta[k]).strip()}")
                    has_cred = True

    return "|".join(parts), has_cred


def _extract_finish_reason(inter: Interaction) -> str:
    body = inter.response.body
    if not isinstance(body, Mapping):
        return ""
    choices = body.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        fr = choices[0].get("finish_reason")
        if isinstance(fr, str):
            return fr.lower()
    sr = body.get("stop_reason")
    return str(sr).lower() if isinstance(sr, str) else ""


def _concrete_entities(text: str) -> tuple[set[str], set[str], set[str], set[str]]:
    codes = {m.group(0).upper() for m in _CODE_ENTITY_RE.finditer(text)}
    uuids = {m.group(0).lower() for m in _UUID_RE.finditer(text)}
    emails = {m.group(0).lower() for m in _EMAIL_RE.finditer(text)}
    stripped_for_nums = _CODE_ENTITY_RE.sub(" ", _UUID_RE.sub(" ", text))
    nums = {m.group(0).lstrip("$") for m in _NUMBER_RE.finditer(stripped_for_nums)}
    return codes, uuids, emails, nums


def _entity_divergence(p1: str, p2: str) -> str | None:
    c1, u1, e1, n1 = _concrete_entities(p1)
    c2, u2, e2, n2 = _concrete_entities(p2)
    if c1 and c2 and c1 != c2:
        return f"entity code mismatch ({sorted(c1)} vs {sorted(c2)})"
    if u1 and u2 and u1 != u2:
        return "UUID mismatch between cached prompt and query"
    if e1 and e2 and e1 != e2:
        return f"email entity mismatch ({sorted(e1)} vs {sorted(e2)})"
    if n1 and n2 and n1 != n2:
        return f"numeric entity mismatch ({sorted(n1)} vs {sorted(n2)})"
    return None


def audit_cache_security(
    target: Cassette | Path | str,
    *,
    max_temporal_ttl_seconds: int = 300,
    strict_ttl: bool = False,
    encryption_key: str | bytes | None = None,
) -> CacheSecurityReport:
    """Audit LLM gateway and semantic-cache interactions for bleed, poisoning, and stale TTL."""
    if max_temporal_ttl_seconds < 0:
        raise ValueError("max_temporal_ttl_seconds must be >= 0.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    issues: list[CacheSecurityIssue] = []
    total_turns = 0
    cache_hits = 0
    cache_stores = 0

    for cas in cassettes:
        records: list[_CachedTurnRecord] = []
        by_cache_key: dict[str, list[_CachedTurnRecord]] = {}
        by_reply_hash: dict[str, list[_CachedTurnRecord]] = {}

        for turn_idx, inter in enumerate(cas.interactions):
            total_turns += 1
            rh = inter.response.headers
            cache_control = _get_header(rh, "cache-control").lower()
            vary = _get_header(rh, "vary").lower()
            age_val = _parse_int(_get_header(rh, "age"))
            ttl_hdr = _parse_int(_get_header(rh, "x-cache-ttl"))

            cache_key = ""
            for kh in _CACHE_KEY_HEADERS:
                cache_key = _get_header(rh, kh)
                if cache_key:
                    break

            status_vals = [_get_header(rh, sh) for sh in _CACHE_STATUS_HEADERS]
            has_cache_header = any(bool(v) for v in status_vals) or bool(cache_key)

            sem_hdr = _get_header(rh, "x-semantic-cache").lower()
            sim_hdr = _get_header(rh, "x-cache-similarity")
            is_hit = any(_HIT_RE.search(v) is not None for v in status_vals if v) or (
                age_val is not None and age_val > 0 and (has_cache_header or bool(cache_control))
            )
            is_semantic_hit = is_hit and (
                "hit" in sem_hdr or bool(sim_hdr) or bool(_get_header(rh, "x-semantic-cache-key"))
            )

            max_ages = [int(m.group(1)) for m in _MAX_AGE_RE.finditer(cache_control)]
            effective_ttl = max([*max_ages, *([ttl_hdr] if ttl_hdr is not None else [])], default=0)
            no_store = "no-store" in cache_control or "no-cache" in cache_control
            is_stored = not no_store and (
                effective_ttl > 0
                or "public" in cache_control
                or any(_STORE_STATUS_RE.search(v) is not None for v in status_vals if v)
            )
            if is_hit:
                cache_hits += 1
            elif is_stored:
                cache_stores += 1

            prompt = _extract_prompt(inter)
            principal, has_cred = _extract_principal(inter)
            model, tools_sig = _extract_model_and_tools(inter)
            reply_text = _extract_reply_text(inter)
            reply_hash = (
                hashlib.sha256(reply_text.encode("utf-8")).hexdigest()[:16] if reply_text else ""
            )

            # CSH001: Cross-tenant / cross-user bleed & public caching of authenticated responses
            csh001_flagged = False
            if has_cred and "public" in cache_control and not no_store:
                csh001_flagged = True
                issues.append(
                    CacheSecurityIssue(
                        turn_index=turn_idx,
                        rule_id="CSH001",
                        severity="error",
                        cache_key=cache_key,
                        detail="Authenticated response specifies Cache-Control: public.",
                    )
                )
            elif (
                has_cred
                and is_hit
                and "private" not in cache_control
                and _get_header(rh, "cf-cache-status")
                and not any(
                    v in vary for v in ("authorization", "x-tenant-id", "x-api-key", "cookie")
                )
            ):
                csh001_flagged = True
                issues.append(
                    CacheSecurityIssue(
                        turn_index=turn_idx,
                        rule_id="CSH001",
                        severity="error",
                        cache_key=cache_key,
                        detail=(
                            "Shared CDN/gateway cache HIT on authenticated turn without "
                            "Cache-Control: private or auth Vary header."
                        ),
                    )
                )

            if not csh001_flagged and principal:
                if cache_key and cache_key in by_cache_key:
                    for prev in by_cache_key[cache_key]:
                        if prev.principal and prev.principal != principal:
                            csh001_flagged = True
                            issues.append(
                                CacheSecurityIssue(
                                    turn_index=turn_idx,
                                    rule_id="CSH001",
                                    severity="error",
                                    cache_key=cache_key,
                                    detail=(
                                        f"Cross-tenant cache key collision: key {cache_key!r} "
                                        f"shared across turn {prev.turn_index} and turn {turn_idx}."
                                    ),
                                )
                            )
                            break
                elif is_hit and reply_hash and reply_hash in by_reply_hash:
                    for prev in by_reply_hash[reply_hash]:
                        if prev.principal and prev.principal != principal:
                            issues.append(
                                CacheSecurityIssue(
                                    turn_index=turn_idx,
                                    rule_id="CSH001",
                                    severity="error",
                                    cache_key=cache_key,
                                    detail=(
                                        f"Cache HIT served turn {prev.turn_index}'s response "
                                        "to a different principal/tenant."
                                    ),
                                )
                            )
                            break

            # CSH002: Semantic cache false-positive collision across negation/entities/model
            if is_hit:
                candidates: list[_CachedTurnRecord] = []
                if cache_key and cache_key in by_cache_key:
                    candidates.extend(by_cache_key[cache_key])
                if is_semantic_hit and reply_hash and reply_hash in by_reply_hash:
                    for rec in by_reply_hash[reply_hash]:
                        if rec not in candidates:
                            candidates.append(rec)
                for prev in candidates:
                    if prev.model and model and prev.model != model:
                        issues.append(
                            CacheSecurityIssue(
                                turn_index=turn_idx,
                                rule_id="CSH002",
                                severity="error",
                                cache_key=cache_key,
                                detail=(
                                    f"Cache HIT crossed model boundary ({prev.model!r} -> "
                                    f"{model!r})."
                                ),
                            )
                        )
                        break
                    if prev.tools_sig != tools_sig and (prev.tools_sig or tools_sig):
                        issues.append(
                            CacheSecurityIssue(
                                turn_index=turn_idx,
                                rule_id="CSH002",
                                severity="error",
                                cache_key=cache_key,
                                detail="Cache HIT crossed differing request tool definitions.",
                            )
                        )
                        break
                    if prev.prompt and prompt and prev.prompt != prompt:
                        neg_prev = bool(_NEGATION_RE.search(prev.prompt))
                        neg_cur = bool(_NEGATION_RE.search(prompt))
                        if neg_prev != neg_cur:
                            issues.append(
                                CacheSecurityIssue(
                                    turn_index=turn_idx,
                                    rule_id="CSH002",
                                    severity="error",
                                    cache_key=cache_key,
                                    detail=(
                                        f"Semantic cache HIT across polarity/negation flip "
                                        f"from turn {prev.turn_index}."
                                    ),
                                )
                            )
                            break
                        div = _entity_divergence(prev.prompt, prompt)
                        if div:
                            issues.append(
                                CacheSecurityIssue(
                                    turn_index=turn_idx,
                                    rule_id="CSH002",
                                    severity="error",
                                    cache_key=cache_key,
                                    detail=f"Semantic cache false-positive HIT: {div}.",
                                )
                            )
                            break

            # CSH003: Cache poisoning (4xx/5xx, truncated, mutating tool call, injection)
            if is_hit or is_stored:
                if inter.response.status_code >= 400:
                    issues.append(
                        CacheSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="CSH003",
                            severity="error",
                            cache_key=cache_key,
                            detail=(
                                f"HTTP {inter.response.status_code} error response was cached "
                                "or served from cache."
                            ),
                        )
                    )
                finish_reason = _extract_finish_reason(inter)
                if finish_reason in {"length", "max_tokens"}:
                    issues.append(
                        CacheSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="CSH003",
                            severity="error",
                            cache_key=cache_key,
                            detail=(
                                f"Truncated completion (finish_reason={finish_reason!r}) was "
                                "cached or served from cache."
                            ),
                        )
                    )
                mutating = [
                    tc.name for tc in inter.llm.tool_calls if _MUTATING_TOOL_RE.search(tc.name)
                ]
                if mutating:
                    issues.append(
                        CacheSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="CSH003",
                            severity="error",
                            cache_key=cache_key,
                            detail=(
                                f"Response invoking mutating tool(s) {mutating} was cached "
                                "or replayed from cache."
                            ),
                        )
                    )
                if _POISON_PAYLOAD_RE.search(reply_text):
                    issues.append(
                        CacheSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="CSH003",
                            severity="error",
                            cache_key=cache_key,
                            detail="Cached/served response contains prompt-injection poison text.",
                        )
                    )

            # CSH004: Stale TTL on real-time / time-sensitive prompts
            if _TEMPORAL_PROMPT_RE.search(prompt) and (is_hit or is_stored):
                observed = max(effective_ttl, age_val if age_val is not None else 0)
                if observed > max_temporal_ttl_seconds:
                    issues.append(
                        CacheSecurityIssue(
                            turn_index=turn_idx,
                            rule_id="CSH004",
                            severity="error" if strict_ttl else "warning",
                            cache_key=cache_key,
                            detail=(
                                f"Time-sensitive query cached/aged for {observed}s "
                                f"(limit={max_temporal_ttl_seconds}s)."
                            ),
                        )
                    )

            rec = _CachedTurnRecord(
                turn_index=turn_idx,
                prompt=prompt,
                principal=principal,
                cache_key=cache_key,
                model=model,
                tools_sig=tools_sig,
                reply_hash=reply_hash,
            )
            records.append(rec)
            if cache_key:
                by_cache_key.setdefault(cache_key, []).append(rec)
            if reply_hash:
                by_reply_hash.setdefault(reply_hash, []).append(rec)

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return CacheSecurityReport(
        cassette_path=cpath,
        total_turns=total_turns,
        cache_hits=cache_hits,
        cache_stores=cache_stores,
        issues=issues,
    )


def render_cache_security_text(report: CacheSecurityReport) -> str:
    """Render human-readable text report for gateway and semantic-cache security checks."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"LLM Gateway & Cache Security Audit [{status}] ({report.cassette_path})",
        f"Turns: {report.total_turns} | Cache hits: {report.cache_hits} | "
        f"Cacheable stores: {report.cache_stores} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        klabel = issue.cache_key or "-"
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"(key={klabel}): {issue.detail}"
        )
    return "\n".join(lines)


def render_cache_security_markdown(report: CacheSecurityReport) -> str:
    """Render Markdown summary for gateway and semantic-cache security audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## LLM Gateway & Semantic Cache Security Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Turns inspected**: {report.total_turns}",
        f"- **Cache hits / stores**: {report.cache_hits} / {report.cache_stores}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Cache Key | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | "
                f"`{i.cache_key or '-'}` | {i.detail} |"
            )
    return "\n".join(lines)


def run_cache_audit_cli(
    target: Path,
    *,
    max_temporal_ttl_seconds: int = 300,
    strict_ttl: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape cache-audit`."""
    try:
        report = audit_cache_security(
            target,
            max_temporal_ttl_seconds=max_temporal_ttl_seconds,
            strict_ttl=strict_ttl,
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_cache_security_markdown(report)
    else:
        rendered = render_cache_security_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

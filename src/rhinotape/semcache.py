"""Exact and fuzzy semantic response cache hit-rate and savings simulator."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.matchers import normalize_dynamic_prompt
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "CacheEntryMatch",
    "SemanticCacheReport",
    "render_semcache_markdown",
    "render_semcache_text",
    "simulate_semantic_cache",
]

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CacheEntryMatch:
    """Simulated cache lookup result for one recorded LLM interaction."""

    turn_index: int
    hit_type: str  # "miss" | "exact" | "semantic"
    matched_turn_index: int | None
    similarity: float
    saved_tokens: int
    saved_cost_usd: float
    saved_latency_ms: float
    collision_risk: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "hit_type": self.hit_type,
            "matched_turn_index": self.matched_turn_index,
            "similarity": round(self.similarity, 4),
            "saved_tokens": self.saved_tokens,
            "saved_cost_usd": round(self.saved_cost_usd, 8),
            "saved_latency_ms": round(self.saved_latency_ms, 2),
            "collision_risk": self.collision_risk,
        }


@dataclass(frozen=True)
class SemanticCacheReport:
    """Aggregate cache hit-rate, savings, and collision-risk simulation report."""

    target: str
    total_calls: int
    exact_hits: int
    semantic_hits: int
    misses: int
    hit_rate: float
    saved_tokens: int
    saved_cost_usd: float
    saved_latency_ms: float
    collision_risks: int
    entries: tuple[CacheEntryMatch, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_calls": self.total_calls,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "saved_tokens": self.saved_tokens,
            "saved_cost_usd": round(self.saved_cost_usd, 8),
            "saved_latency_ms": round(self.saved_latency_ms, 2),
            "collision_risks": self.collision_risks,
            "entries": [e.to_dict() for e in self.entries],
        }


@dataclass(frozen=True)
class _CachedSlot:
    turn_index: int
    scope: str
    exact_text: str
    shingles: frozenset[str]
    shingle_count: int
    tool_digest: str
    numbers: tuple[str, ...]


def _flatten_content(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        items = [_flatten_content(item) for item in val]
        return "\n".join(s for s in items if s)
    if isinstance(val, dict):
        if "role" in val:
            role = str(val.get("role", ""))
            raw = val["content"] if "content" in val else val.get("text", "")
            return f"{role}:{_flatten_content(raw)}"
        itype = val.get("type")
        if itype == "function_call_output":
            return f"function_call_output:{_flatten_content(val.get('output', ''))}"
        if itype == "function_call":
            return (
                f"function_call:{val.get('name', '')}:{_flatten_content(val.get('arguments', ''))}"
            )
        text_val = val.get("text")
        if isinstance(text_val, str):
            return text_val
        if "content" in val:
            return _flatten_content(val["content"])
        if isinstance(val.get("parts"), list):
            return _flatten_content(val["parts"])
        return json.dumps(val, ensure_ascii=False, sort_keys=True, default=str)
    return json.dumps(val, ensure_ascii=False, sort_keys=True, default=str)


def _extract_prompt_text(body: Any) -> str:
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    if not isinstance(body, dict):
        return json.dumps(body, ensure_ascii=False, sort_keys=True)

    parts: list[str] = []
    for k in ("instructions", "system", "systemInstruction", "system_instruction"):
        if k in body and body[k]:
            parts.append(str(body[k]) if isinstance(body[k], str) else json.dumps(body[k]))
    has_turn_input = False
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                role = str(m.get("role", ""))
                content = m.get("content", "")
                c_txt = content if isinstance(content, str) else json.dumps(content)
                parts.append(f"{role}:{c_txt}")
                has_turn_input = True
    contents = body.get("contents")
    if isinstance(contents, list):
        for c in contents:
            if isinstance(c, dict):
                parts.append(json.dumps(c, ensure_ascii=False))
                has_turn_input = True
    if not has_turn_input:
        for k in ("prompt", "input"):
            raw_val = body.get(k)
            if isinstance(raw_val, (str, list)):
                flat = _flatten_content(raw_val)
                if flat:
                    parts.append(flat)
                    break
    return "\n".join(parts)


def _tool_digest(body: Any) -> str:
    if not isinstance(body, dict):
        return ""
    tools = body.get("tools") or body.get("functions")
    if not tools:
        return ""
    canon = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _trigrams(text: str) -> frozenset[str]:
    clean = _WS_RE.sub(" ", text.lower()).strip()
    if not clean:
        return frozenset()
    if len(clean) < 3:
        return frozenset({clean})
    grams = {clean[i : i + 3] for i in range(len(clean) - 2)}
    grams.update(f"w:{tok}" for tok in clean.split())
    return frozenset(grams)


def _jaccard(a: frozenset[str], b: frozenset[str], *, min_score: float = 0.0) -> float:
    len_a = len(a)
    len_b = len(b)
    if not len_a or not len_b:
        return 0.0
    if min_score > 0.0:
        lo, hi = (len_a, len_b) if len_a <= len_b else (len_b, len_a)
        if lo < min_score * hi:
            return 0.0
    inter = len(a & b)
    union = len_a + len_b - inter
    return inter / union if union else 0.0


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> tuple[str, list[Interaction]]:
    if isinstance(target, Cassette):
        return (str(target.path), list(target.interactions))
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            cas = Cassette.load(path, encryption_key=encryption_key)
            return (str(path), list(cas.interactions))
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return (str(path), merged)
    return ("<interactions>", list(target))


def simulate_semantic_cache(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    similarity_threshold: float = 0.85,
    max_entries: int = 1000,
    exact_only: bool = False,
    scope_by_model: bool = True,
    encryption_key: str | None = None,
) -> SemanticCacheReport:
    """Simulate an LRU exact + fuzzy semantic response cache across interactions."""
    th_obj: object = similarity_threshold
    if (
        isinstance(th_obj, bool)
        or not math.isfinite(similarity_threshold)
        or not (0.0 < similarity_threshold <= 1.0)
    ):
        raise ValueError("similarity_threshold must be in (0.0, 1.0].")
    me_obj: object = max_entries
    if isinstance(me_obj, bool) or max_entries < 1:
        raise ValueError("max_entries must be >= 1.")

    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    lru: OrderedDict[int, _CachedSlot] = OrderedDict()
    exact_index: dict[tuple[str, str], int] = {}
    tool_memo: dict[int, tuple[Any, str]] = {}
    norm_piece_memo: dict[str, str] = {}
    matches: list[CacheEntryMatch] = []

    exact_hits = 0
    semantic_hits = 0
    misses = 0
    saved_tokens = 0
    saved_cost = 0.0
    saved_lat = 0.0
    collision_risks = 0

    def _cached_norm_piece(piece: str) -> str:
        cached = norm_piece_memo.get(piece)
        if cached is None:
            cached = _WS_RE.sub(" ", normalize_dynamic_prompt(piece)).strip().lower()
            norm_piece_memo[piece] = cached
        return cached

    def _cached_tool_digest(body: Any) -> str:
        if not isinstance(body, dict):
            return ""
        tools = body.get("tools") or body.get("functions")
        if not tools:
            return ""
        tid = id(tools)
        hit = tool_memo.get(tid)
        if hit is not None and hit[0] is tools:
            return hit[1]
        canon = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
        tool_memo[tid] = (tools, digest)
        return digest

    for idx, inter in enumerate(interactions):
        raw_prompt = _extract_prompt_text(inter.request.body)
        if "\n" in raw_prompt:
            norm_pieces = [_cached_norm_piece(ln) for ln in raw_prompt.split("\n")]
            norm_prompt = " ".join(p for p in norm_pieces if p)
        else:
            norm_prompt = _cached_norm_piece(raw_prompt)
        scope = (inter.llm.model or inter.llm.provider or "") if scope_by_model else ""
        t_digest = _cached_tool_digest(inter.request.body)

        exact_slot: _CachedSlot | None = None
        if norm_prompt:
            exact_idx = exact_index.get((scope, norm_prompt))
            if exact_idx is not None:
                cand_exact = lru.get(exact_idx)
                if cand_exact is not None:
                    exact_slot = cand_exact

        if exact_slot is not None:
            lru.move_to_end(exact_slot.turn_index)
            tok = inter.llm.usage.total_tokens
            cost = inter.llm.estimated_cost_usd
            lat = inter.latency_ms
            risk = exact_slot.tool_digest != t_digest
            exact_hits += 1
            saved_tokens += tok
            saved_cost += cost
            saved_lat += lat
            if risk:
                collision_risks += 1
            matches.append(
                CacheEntryMatch(
                    turn_index=idx,
                    hit_type="exact",
                    matched_turn_index=exact_slot.turn_index,
                    similarity=1.0,
                    saved_tokens=tok,
                    saved_cost_usd=cost,
                    saved_latency_ms=lat,
                    collision_risk=risk,
                )
            )
            continue

        nums = tuple(_NUM_RE.findall(raw_prompt))
        grams = _trigrams(norm_prompt)
        len_grams = len(grams)

        best_slot: _CachedSlot | None = None
        best_sim = 0.0
        if not exact_only and len_grams:
            for slot in lru.values():
                if slot.scope != scope:
                    continue
                thresh = similarity_threshold if similarity_threshold >= best_sim else best_sim
                len_b = slot.shingle_count
                if not len_b:
                    continue
                lo, hi = (len_grams, len_b) if len_grams <= len_b else (len_b, len_grams)
                if lo < thresh * hi:
                    continue
                inter_len = len(grams & slot.shingles)
                sim = inter_len / (len_grams + len_b - inter_len)
                if sim >= similarity_threshold and sim > best_sim:
                    best_sim = sim
                    best_slot = slot

        if best_slot is not None:
            lru.move_to_end(best_slot.turn_index)
            tok = inter.llm.usage.total_tokens
            cost = inter.llm.estimated_cost_usd
            lat = inter.latency_ms
            risk = (best_slot.tool_digest != t_digest) or (best_slot.numbers != nums)
            semantic_hits += 1
            saved_tokens += tok
            saved_cost += cost
            saved_lat += lat
            if risk:
                collision_risks += 1
            matches.append(
                CacheEntryMatch(
                    turn_index=idx,
                    hit_type="semantic",
                    matched_turn_index=best_slot.turn_index,
                    similarity=round(best_sim, 4),
                    saved_tokens=tok,
                    saved_cost_usd=cost,
                    saved_latency_ms=lat,
                    collision_risk=risk,
                )
            )
            continue

        misses += 1
        matches.append(
            CacheEntryMatch(
                turn_index=idx,
                hit_type="miss",
                matched_turn_index=None,
                similarity=0.0,
                saved_tokens=0,
                saved_cost_usd=0.0,
                saved_latency_ms=0.0,
                collision_risk=False,
            )
        )
        if inter.response.status_code < 400 and norm_prompt:
            if len(lru) >= max_entries:
                evicted_idx, evicted_slot = lru.popitem(last=False)
                ekey = (evicted_slot.scope, evicted_slot.exact_text)
                if exact_index.get(ekey) == evicted_idx:
                    del exact_index[ekey]
            lru[idx] = _CachedSlot(
                turn_index=idx,
                scope=scope,
                exact_text=norm_prompt,
                shingles=grams,
                shingle_count=len_grams,
                tool_digest=t_digest,
                numbers=nums,
            )
            exact_index[(scope, norm_prompt)] = idx

    total_calls = len(interactions)
    hit_rate = ((exact_hits + semantic_hits) / total_calls) if total_calls > 0 else 0.0

    return SemanticCacheReport(
        target=label,
        total_calls=total_calls,
        exact_hits=exact_hits,
        semantic_hits=semantic_hits,
        misses=misses,
        hit_rate=round(hit_rate, 4),
        saved_tokens=saved_tokens,
        saved_cost_usd=round(saved_cost, 8),
        saved_latency_ms=round(saved_lat, 2),
        collision_risks=collision_risks,
        entries=tuple(matches),
    )


def render_semcache_text(report: SemanticCacheReport) -> str:
    """Render concise plain-text semantic response cache simulation report."""
    lines = [
        f"Semantic Cache Simulation: {report.target}",
        f"Calls: {report.total_calls} | Exact Hits: {report.exact_hits} | "
        f"Semantic Hits: {report.semantic_hits} | Misses: {report.misses} | "
        f"Hit Rate: {report.hit_rate:.1%}",
        f"Savings: {report.saved_tokens} tokens, ${report.saved_cost_usd:.6f}, "
        f"{report.saved_latency_ms:.1f}ms | Collision Risks: {report.collision_risks}",
    ]
    for e in report.entries:
        if e.hit_type != "miss":
            risk_tag = " [COLLISION_RISK]" if e.collision_risk else ""
            lines.append(
                f"  #{e.turn_index}: {e.hit_type} -> #{e.matched_turn_index} "
                f"(sim={e.similarity:.2f}, saved={e.saved_tokens} tok){risk_tag}"
            )
    return "\n".join(lines) + "\n"


def render_semcache_markdown(report: SemanticCacheReport) -> str:
    """Render GFM Markdown semantic response cache simulation report."""
    lines = [
        f"## Semantic Cache Simulation (`{report.target}`)",
        "",
        f"- **Calls:** {report.total_calls}",
        f"- **Exact / Semantic / Miss:** "
        f"{report.exact_hits} / {report.semantic_hits} / {report.misses} "
        f"({report.hit_rate:.1%} hit rate)",
        f"- **Estimated Savings:** {report.saved_tokens} tokens, "
        f"${report.saved_cost_usd:.6f}, {report.saved_latency_ms:.1f}ms",
        f"- **Collision Risks:** {report.collision_risks}",
        "",
        "| Turn | Result | Matched Turn | Similarity | Saved Tokens | Collision Risk |",
        "| ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for e in report.entries:
        matched = "-" if e.matched_turn_index is None else str(e.matched_turn_index)
        lines.append(
            f"| {e.turn_index} | {e.hit_type} | {matched} | {e.similarity:.2f} | "
            f"{e.saved_tokens} | {e.collision_risk} |"
        )
    return "\n".join(lines) + "\n"


def run_cache_sim_cli(
    target: Path,
    *,
    similarity_threshold: float = 0.85,
    max_entries: int = 1000,
    exact_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape cache-sim` CLI subcommand."""
    report = simulate_semantic_cache(
        target,
        similarity_threshold=similarity_threshold,
        max_entries=max_entries,
        exact_only=exact_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_semcache_markdown(report)
    else:
        rendered = render_semcache_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0

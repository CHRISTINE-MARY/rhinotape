"""Offline cassette re-fingerprinting and runtime LLM-aware auto-healing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette
from rhinotape.matchers import (
    RequestMatcher,
    extract_heal_primary_body,
    extract_heal_secondary_turns,
)
from rhinotape.models import Interaction, RecordedRequest
from rhinotape.scrubbing import DEFAULT_MATCH_ON, fingerprint_request

__all__ = [
    "find_heal_candidate",
    "rehash_cassette",
]


def rehash_cassette(
    cassette: Cassette,
    *,
    ignore_fields: Iterable[str] = (),
    ignore_query_params: Iterable[str] = (),
    ignore_json_array_order: Iterable[str] = (),
    match_on: Sequence[str] = DEFAULT_MATCH_ON,
    match_headers: Iterable[str] = (),
) -> tuple[Cassette, int]:
    """Recompute request fingerprints for all interactions in a cassette offline."""
    changed = 0
    new_interactions: list[Interaction] = []
    for inter in cassette.interactions:
        req = inter.request
        new_fp = fingerprint_request(
            req.method,
            req.url,
            req.body,
            headers=req.headers,
            ignore_fields=ignore_fields,
            ignore_query_params=ignore_query_params,
            ignore_json_array_order=ignore_json_array_order,
            match_on=match_on,
            match_headers=match_headers,
        )
        if new_fp != req.fingerprint:
            changed += 1
            new_req = RecordedRequest(
                method=req.method,
                url=req.url,
                headers=req.headers,
                body=req.body,
                fingerprint=new_fp,
                body_encoding=req.body_encoding,
            )
            new_interactions.append(
                Interaction(
                    request=new_req,
                    response=inter.response,
                    latency_ms=inter.latency_ms,
                    llm=inter.llm,
                )
            )
        else:
            new_interactions.append(inter)

    updated = Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=dict(cassette.metadata),
    )
    return updated, changed


def _select_unique(matches: list[tuple[int, Interaction]]) -> tuple[int, Interaction] | None:
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    first_dict = matches[0][1].to_dict()
    if all(m[1].to_dict() == first_dict for m in matches[1:]):
        return matches[0]
    return None


def _unique_candidate(
    incoming: RecordedRequest,
    unconsumed: Sequence[tuple[int, Interaction]],
    matcher: RequestMatcher,
) -> tuple[int, Interaction] | None:
    matches = [(idx, inter) for idx, inter in unconsumed if matcher(inter.request, incoming)]
    return _select_unique(matches)


def find_heal_candidate(
    incoming: RecordedRequest,
    unconsumed: Sequence[tuple[int, Interaction]],
    *,
    matcher: RequestMatcher | None = None,
    _route_cache: dict[int, tuple[str, str]] | None = None,
    _primary_cache: dict[int, Any] | None = None,
    _secondary_cache: dict[int, list[str] | None] | None = None,
) -> tuple[int, Interaction] | None:
    """Find a unique unconsumed interaction matching `incoming` for auto-healing."""
    if not unconsumed:
        return None
    if matcher is not None:
        return _unique_candidate(incoming, unconsumed, matcher)

    inc_route = (incoming.method.upper(), urlsplit(incoming.url).path)
    route_candidates: list[tuple[int, Interaction]] = []
    for idx, inter in unconsumed:
        if _route_cache is not None:
            cand_route = _route_cache.get(idx)
            if cand_route is None:
                cand_route = (inter.request.method.upper(), urlsplit(inter.request.url).path)
                _route_cache[idx] = cand_route
        else:
            cand_route = (inter.request.method.upper(), urlsplit(inter.request.url).path)
        if cand_route == inc_route:
            route_candidates.append((idx, inter))

    if not route_candidates:
        return None

    inc_primary = extract_heal_primary_body(incoming.body)
    primary_matches: list[tuple[int, Interaction]] = []
    for idx, inter in route_candidates:
        if _primary_cache is not None and idx in _primary_cache:
            cand_primary = _primary_cache[idx]
        else:
            cand_primary = extract_heal_primary_body(inter.request.body)
            if _primary_cache is not None:
                _primary_cache[idx] = cand_primary
        if cand_primary == inc_primary:
            primary_matches.append((idx, inter))

    primary = _select_unique(primary_matches)
    if primary is not None:
        return primary

    inc_secondary = extract_heal_secondary_turns(incoming.body)
    if inc_secondary is None:
        return None

    secondary_matches: list[tuple[int, Interaction]] = []
    for idx, inter in route_candidates:
        if _secondary_cache is not None and idx in _secondary_cache:
            cand_secondary = _secondary_cache[idx]
        else:
            cand_secondary = extract_heal_secondary_turns(inter.request.body)
            if _secondary_cache is not None:
                _secondary_cache[idx] = cand_secondary
        if cand_secondary is not None and cand_secondary == inc_secondary:
            secondary_matches.append((idx, inter))

    return _select_unique(secondary_matches)

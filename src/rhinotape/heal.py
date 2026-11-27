"""Offline cassette re-fingerprinting and runtime LLM-aware auto-healing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from rhinotape.cassette import Cassette
from rhinotape.matchers import (
    RequestMatcher,
    match_all,
    match_method,
    match_path,
    match_user_messages,
    match_without_system_prompt,
)
from rhinotape.models import Interaction, RecordedRequest
from rhinotape.scrubbing import DEFAULT_MATCH_ON, fingerprint_request

__all__ = [
    "find_heal_candidate",
    "rehash_cassette",
]

_DEFAULT_HEAL_PRIMARY = match_all(
    match_method(),
    match_path(),
    match_without_system_prompt(strip_dynamic=True),
)
_DEFAULT_HEAL_SECONDARY = match_all(
    match_method(),
    match_path(),
    match_user_messages(strip_dynamic=True),
)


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


def _unique_candidate(
    incoming: RecordedRequest,
    unconsumed: Sequence[tuple[int, Interaction]],
    matcher: RequestMatcher,
) -> tuple[int, Interaction] | None:
    matches = [(idx, inter) for idx, inter in unconsumed if matcher(inter.request, incoming)]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    first_dict = matches[0][1].to_dict()
    if all(m[1].to_dict() == first_dict for m in matches[1:]):
        return matches[0]
    return None


def find_heal_candidate(
    incoming: RecordedRequest,
    unconsumed: Sequence[tuple[int, Interaction]],
    *,
    matcher: RequestMatcher | None = None,
) -> tuple[int, Interaction] | None:
    """Find a unique unconsumed interaction matching `incoming` for auto-healing."""
    if matcher is not None:
        return _unique_candidate(incoming, unconsumed, matcher)
    primary = _unique_candidate(incoming, unconsumed, _DEFAULT_HEAL_PRIMARY)
    if primary is not None:
        return primary
    return _unique_candidate(incoming, unconsumed, _DEFAULT_HEAL_SECONDARY)

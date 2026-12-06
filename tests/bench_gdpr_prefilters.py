"""Offline scan benchmark: ``uv run python tests/bench_gdpr_prefilters.py``.

Run the same file on both revisions. Timings are observations, not CI assertions;
the regression tests separately check matching semantics and skipped regex calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import cast

from rhinotape import Cassette, Interaction, LLMCallSummary, RecordedRequest, RecordedResponse
from rhinotape.gdpr_erasure import _compile_subjects, _scan_cassette_matches

SUBJECTS = [f"missing_subject_{i:03d}@example.invalid" for i in range(4)]


class _CountingPattern:
    def __init__(self, pattern: re.Pattern[str]) -> None:
        self.pattern = pattern
        self.calls = 0

    def search(self, text: str) -> re.Match[str] | None:
        self.calls += 1
        return self.pattern.search(text)


def _cassette(turns: int, kind: str) -> Cassette:
    payload = "Public synthetic status message without a subject. " * 24
    if kind == "unicode_no_match":
        payload += "Příliš žluťoučký kůň. Καλημέρα. "
    interactions = []
    for i in range(turns):
        text = payload
        if kind == "ascii_match_heavy" or (kind == "ascii_sparse" and i % 32 == 0):
            text += " ".join(SUBJECTS)
        interactions.append(
            Interaction(
                request=RecordedRequest(
                    method="POST",
                    url="https://api.example.invalid/chat",
                    headers={"content-type": "application/json"},
                    body={"messages": [{"role": "user", "content": text}]},
                    fingerprint=f"synthetic-{i}",
                ),
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body={"answer": text},
                    stream_chunks=(text,),
                ),
                llm=LLMCallSummary(provider="synthetic", model="offline", text=text),
            )
        )
    return Cassette(path=Path("synthetic-benchmark.tape.json"), interactions=interactions)


def benchmark(turns: int, rounds: int) -> dict[str, object]:
    observations = []
    for kind in (
        "ascii_no_match",
        "ascii_sparse",
        "ascii_match_heavy",
        "unicode_no_match",
        "case_sensitive_no_match",
    ):
        case_sensitive = kind == "case_sensitive_no_match"
        cassette = _cassette(turns, kind)
        specs, _ = _compile_subjects(SUBJECTS, case_sensitive=case_sensitive)
        expected = _scan_cassette_matches(cassette, specs)
        samples = []
        for _ in range(rounds):
            start = time.perf_counter()
            actual = _scan_cassette_matches(cassette, specs)
            samples.append(time.perf_counter() - start)
            assert actual == expected

        counters = [_CountingPattern(spec.pattern) for spec in specs]
        counted_specs = [
            replace(spec, pattern=cast(re.Pattern[str], counter))
            for spec, counter in zip(specs, counters, strict=True)
        ]
        assert _scan_cassette_matches(cassette, counted_specs) == expected
        matches, matched_turns = expected
        result = {
            "matches": [match.to_dict() for match in matches],
            "matched_turns": sorted(matched_turns),
        }
        result_bytes = json.dumps(result, sort_keys=True).encode()
        observations.append(
            {
                "case": kind,
                "turns": turns,
                "subjects": len(SUBJECTS),
                "samples_seconds": samples,
                "median_seconds": statistics.median(samples),
                "regex_search_calls": sum(counter.calls for counter in counters),
                "matched_turns": len(matched_turns),
                "match_records": len(matches),
                "result_sha256": hashlib.sha256(result_bytes).hexdigest(),
            }
        )
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "rounds": rounds,
        "observations": observations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.turns < 1 or args.rounds < 1:
        parser.error("--turns and --rounds must be positive")
    print(json.dumps(benchmark(args.turns, args.rounds), indent=2))

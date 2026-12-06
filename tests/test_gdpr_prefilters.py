"""Preserve literal discovery and erasure results while skipping impossible regex scans."""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import replace
from datetime import datetime, timezone, tzinfo
from pathlib import Path
from typing import cast

import pytest

import rhinotape.gdpr_erasure as erasure
from rhinotape import (
    Cassette,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    ToolCall,
    discover_subject_records,
    erase_subject_from_cassettes,
)


@pytest.mark.parametrize(
    ("subject", "value", "case_sensitive", "expected"),
    [
        ("A+B C@example.test", "A+B C@example.test", True, True),
        ("A+B C@example.test", "A%2BB%20C%40example.test", True, True),
        ("A+B C@example.test", "A%2BB+C%40example.test", True, True),
        ("A+B C@example.test", "a%2bb%20c%40example.test", False, True),
        ("A+B C@example.test", "a%2bb%20c%40example.test", True, False),
        ("id.+[42]", "idZZ42", False, False),
        ("ID_i_42", "ID_ı_42", False, True),
        ("ID_ı_42", "ID_i_42", False, True),
        ("ID_i_42", "ID_İ_42", False, True),
        ("ID_s_42", "ID_ſ_42", False, True),
        ("ID_K_42", "ID_k_42", False, True),
        ("ID_ß_42", "ID_ss_42", False, False),
        ("ID_Σ_42", "ID_ς_42", False, True),
        ("ID_i_42", "ID_ı_42", True, False),
        ("ID_é_42", "ID_%C3%A9_42", True, True),
        ("A+B C@example.test", "Příjemce A+B C@EXAMPLE.TEST", False, True),
    ],
)
def test_discovery_preserves_literal_variants_and_unicode(
    tmp_path: Path, subject: str, value: str, case_sensitive: bool, expected: bool
) -> None:
    cas = Cassette(path=tmp_path / "subject.tape.json", metadata={"value": value})
    before = copy.deepcopy(cas.metadata)

    report = discover_subject_records(cas, subjects=[subject], case_sensitive=case_sensitive)

    hash_input = subject if case_sensitive else subject.lower()
    full_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
    assert report.subject_hashes == [full_hash]
    assert report.clean is not expected
    assert report.affected_cassettes == int(expected)
    assert report.matched_turns == 0
    assert [(m.turn_index, m.location, m.identifier_hash) for m in report.matches] == (
        [(-1, "metadata", full_hash[:16])] if expected else []
    )
    assert cas.metadata == before


def _erasure_fixture() -> Cassette:
    subject = "a+b c@example.test"
    affected = Interaction(
        request=RecordedRequest(
            method="POST",
            url="https://example.test/?subject=a%2Bb%20c%40example.test",
            headers={"X-Subject": subject},
            body={"labels": [{subject: "a%2Bb+c%40example.test"}], "safe": [0, None, False]},
            fingerprint="original",
        ),
        response=RecordedResponse(
            status_code=200,
            headers={"X-Subject": subject.upper()},
            body={"echo": subject},
            stream_chunks=(subject, "public"),
        ),
        llm=LLMCallSummary(
            text=subject,
            thinking=subject,
            tool_calls=(ToolCall(name=subject, arguments={subject: subject}),),
        ),
    )
    clean = Interaction(
        request=RecordedRequest(
            method="GET",
            url="https://example.test/health",
            headers={},
            body={"safe": "public"},
            fingerprint="clean",
        ),
        response=RecordedResponse(status_code=200, headers={}, body={"status": "ok"}),
        llm=LLMCallSummary(text="public"),
    )
    return Cassette(
        path=Path("subject.tape.json"),
        interactions=[affected, clean],
        metadata={subject: "public", "owner": subject, "gdpr_erasures": [{"old": subject}]},
    )


class _FixedDatetime(datetime):
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        instant = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        return instant.astimezone(tz) if tz is not None else instant.replace(tzinfo=None)


@pytest.mark.parametrize(
    ("mode", "redacted", "purged", "deleted", "receipt"),
    [
        ("redact", 14, 0, 0, "47abda2898a89cbec3b7e1125069a8137e2a3205e774d1215011804ddcbde02a"),
        (
            "purge_turns",
            2,
            1,
            0,
            "46b04467bd842a28010f3c010bda2761dec271f6d61b3edf3be04c84211832e6",
        ),
        (
            "delete_cassette",
            0,
            0,
            1,
            "20f4d7dce801c84fd22a953dcab800145166d1170f36a54b8d14321f01290af7",
        ),
    ],
)
def test_erasure_preserves_locations_counts_receipts_and_unrelated_turns(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    redacted: int,
    purged: int,
    deleted: int,
    receipt: str,
) -> None:
    monkeypatch.setattr(erasure, "datetime", _FixedDatetime)
    cas = _erasure_fixture()
    subject = "a+b c@example.test"
    full_hash = "e26dd3eb15571e524f3f957841762b52cbeb433aebee96299bfab8f827d191da"
    clean_turn = copy.deepcopy(cas.interactions[1])
    original_tombstone = copy.deepcopy(cas.metadata["gdpr_erasures"][0])

    report = erase_subject_from_cassettes(cas, subjects=[subject], mode=mode)

    locations = [
        "metadata",
        "request.url",
        "request.headers",
        "request.body",
        "response.headers",
        "response.body",
        "response.stream_chunks",
        "llm.text",
        "llm.thinking",
        "llm.tool_calls",
    ]
    assert report.to_dict() == {
        "target": "subject.tape.json",
        "subject_count": 1,
        "subject_hashes": [full_hash],
        "mode": mode,
        "scanned_cassettes": 1,
        "affected_cassettes": 1,
        "matched_turns": 1,
        "redacted_occurrences": redacted,
        "purged_turns": purged,
        "deleted_cassettes": deleted,
        "erased_at": "2026-01-02T03:04:05+00:00",
        "receipt_sha256": receipt,
        "clean": False,
        "matches": [
            {
                "cassette_path": "subject.tape.json",
                "turn_index": -1 if location == "metadata" else 0,
                "location": location,
                "identifier_hash": full_hash[:16],
            }
            for location in locations
        ],
    }
    assert cas.metadata["gdpr_erasures"][0] == original_tombstone
    if mode == "delete_cassette":
        assert cas.interactions == []
        assert len(cas.metadata["gdpr_erasures"]) == 1
    else:
        assert cas.interactions[-1] == clean_turn
        assert len(cas.interactions) == (2 if mode == "redact" else 1)
        assert discover_subject_records(cas, subjects=[subject]).clean
        assert cas.metadata["gdpr_erasures"][-1] == {
            "subject_hashes": [full_hash],
            "mode": mode,
            "erased_at": "2026-01-02T03:04:05+00:00",
        }


class _CountingPattern:
    def __init__(self, pattern: re.Pattern[str]) -> None:
        self.pattern = pattern
        self.calls = 0

    def search(self, value: str) -> re.Match[str] | None:
        self.calls += 1
        return self.pattern.search(value)


@pytest.mark.parametrize("case_sensitive", [False, True])
def test_absent_ascii_identifiers_skip_regex_searches(case_sensitive: bool) -> None:
    specs, _ = erasure._compile_subjects(["missing@example.test"], case_sensitive=case_sensitive)
    spy = _CountingPattern(specs[0].pattern)
    counted = replace(specs[0], pattern=cast("re.Pattern[str]", spy))
    value = {"status": "all clear", "items": [{"note": "healthy"}, ("safe", "ready")]}

    assert erasure._matched_hashes_in_value(value, [counted]) == set()
    assert spy.calls == 0


class _CasefoldString(str):
    def casefold(self) -> str:
        return "unrelated-prefilter-value"


class _ContainsString(str):
    def __contains__(self, value: str) -> bool:
        return False


class _SubjectString(_CasefoldString):
    def strip(self, chars: str | None = None) -> str:
        return self


@pytest.mark.parametrize("location", ["key", "value"])
@pytest.mark.parametrize(
    ("string_type", "case_sensitive"), [(_CasefoldString, False), (_ContainsString, True)]
)
def test_discovery_preserves_string_subclass_values(
    tmp_path: Path, location: str, string_type: type[str], case_sensitive: bool
) -> None:
    subject = "person@example.test"
    value = string_type(subject)
    metadata = {value: "public"} if location == "key" else {"owner": value}
    cas = Cassette(path=tmp_path / "subclass.tape.json", metadata=metadata)

    report = discover_subject_records(cas, subjects=[subject], case_sensitive=case_sensitive)

    assert report.affected_cassettes == 1
    assert [(m.turn_index, m.location) for m in report.matches] == [(-1, "metadata")]
    assert not report.clean


def test_discovery_preserves_string_subclass_subject(tmp_path: Path) -> None:
    subject = _SubjectString("person@example.test")
    cas = Cassette(path=tmp_path / "subclass.tape.json", metadata={"owner": str(subject)})

    report = discover_subject_records(cas, subjects=[subject])

    assert report.affected_cassettes == 1
    assert [(m.turn_index, m.location) for m in report.matches] == [(-1, "metadata")]
    assert not report.clean

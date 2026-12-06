"""GDPR Art. 17 / CCPA Right-to-Be-Forgotten subject discovery and cassette tombstone eraser."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import (
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeNotFoundError,
    ToolCall,
)
from rhinotape.scrubbing import fingerprint_request

__all__ = [
    "GDPRErasureReport",
    "GDPRMatch",
    "discover_subject_records",
    "erase_subject_from_cassettes",
    "render_gdpr_markdown",
    "render_gdpr_text",
]

VALID_ERASURE_MODES: frozenset[str] = frozenset({"redact", "purge_turns", "delete_cassette"})


@dataclass(frozen=True)
class GDPRMatch:
    """Single subject-identifier match location inside a cassette (no raw PII stored)."""

    cassette_path: str
    turn_index: int
    location: str
    identifier_hash: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize GDPR match to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "turn_index": self.turn_index,
            "location": self.location,
            "identifier_hash": self.identifier_hash,
        }


@dataclass(frozen=True)
class GDPRErasureReport:
    """Compliance receipt and audit summary for GDPR/CCPA subject discovery or erasure."""

    target: str
    subject_count: int
    subject_hashes: list[str]
    mode: str
    scanned_cassettes: int
    affected_cassettes: int
    matched_turns: int
    redacted_occurrences: int
    purged_turns: int
    deleted_cassettes: int
    erased_at: str
    receipt_sha256: str
    matches: list[GDPRMatch]

    @property
    def clean(self) -> bool:
        """Return True when zero subject identifier matches were found."""
        return len(self.matches) == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize GDPR erasure report and receipt to a JSON-compatible dict."""
        return {
            "target": self.target,
            "subject_count": self.subject_count,
            "subject_hashes": list(self.subject_hashes),
            "mode": self.mode,
            "scanned_cassettes": self.scanned_cassettes,
            "affected_cassettes": self.affected_cassettes,
            "matched_turns": self.matched_turns,
            "redacted_occurrences": self.redacted_occurrences,
            "purged_turns": self.purged_turns,
            "deleted_cassettes": self.deleted_cassettes,
            "erased_at": self.erased_at,
            "receipt_sha256": self.receipt_sha256,
            "clean": self.clean,
            "matches": [m.to_dict() for m in self.matches],
        }


@dataclass(frozen=True)
class _SubjectSpec:
    raw: str
    short_hash: str
    full_hash: str
    pattern: re.Pattern[str]
    needles: tuple[str, ...]
    case_sensitive: bool


def _compile_subjects(
    subjects: Sequence[str],
    *,
    case_sensitive: bool,
) -> tuple[list[_SubjectSpec], re.Pattern[str]]:
    seen_raw: set[str] = set()
    normalized: list[str] = []
    for item in subjects:
        if isinstance(item, str):
            trimmed = item.strip()
            if trimmed and trimmed not in seen_raw:
                seen_raw.add(trimmed)
                normalized.append(trimmed)
    if not normalized:
        raise ValueError("At least one non-empty subject identifier is required.")

    flags = 0 if case_sensitive else re.IGNORECASE
    specs: list[_SubjectSpec] = []
    all_variants: list[str] = []

    for raw in normalized:
        hash_input = raw if case_sensitive else raw.lower()
        full_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()
        variants: list[str] = [raw]
        pct = quote(raw, safe="")
        if pct and pct not in variants:
            variants.append(pct)
        plus = quote_plus(raw)
        if plus and plus not in variants:
            variants.append(plus)
        variants.sort(key=len, reverse=True)
        escaped = [re.escape(v) for v in variants]
        needles: tuple[str, ...]
        if not all(type(v) is str for v in variants):
            needles = ()
        elif case_sensitive:
            needles = tuple(variants)
        elif all(v.isascii() for v in variants):
            needles = tuple(v.casefold() for v in variants)
        else:
            # Unicode IGNORECASE is not equivalent to casefold substring matching
            # (for example, dotless i also matches ASCII i). Keep the regex path.
            needles = ()
        specs.append(
            _SubjectSpec(
                raw=raw,
                short_hash=full_hash[:16],
                full_hash=full_hash,
                pattern=re.compile("|".join(escaped), flags),
                needles=needles,
                case_sensitive=case_sensitive,
            )
        )
        all_variants.extend(variants)

    dedup_variants = sorted(set(all_variants), key=len, reverse=True)
    combined = re.compile("|".join(re.escape(v) for v in dedup_variants), flags)
    return specs, combined


def _resolve_target_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[list[Cassette], bool]:
    """Return (cassettes, persist_to_disk)."""
    if isinstance(target, Cassette):
        return [target], False
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"GDPR target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)], True
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files], True


def _add_matching_hashes(text: str, specs: Sequence[_SubjectSpec], found: set[str]) -> None:
    # In-memory cassettes can contain str subclasses with overridden string
    # methods. The regex reads their actual contents; retain that behavior.
    plain_text = type(text) is str
    ascii_text = plain_text and text.isascii()
    folded_text: str | None = None
    for spec in specs:
        if plain_text and spec.needles and spec.case_sensitive:
            for needle in spec.needles:
                if needle in text:
                    found.add(spec.short_hash)
                    break
            continue
        elif spec.needles and ascii_text:
            if folded_text is None:
                folded_text = text.casefold()
            for needle in spec.needles:
                if needle in folded_text:
                    found.add(spec.short_hash)
                    break
            continue
        if spec.pattern.search(text):
            found.add(spec.short_hash)


def _matched_hashes_in_value(
    value: Any,
    specs: Sequence[_SubjectSpec],
    *,
    skip_meta_erasures: bool = False,
) -> set[str]:
    found: set[str] = set()
    if isinstance(value, str):
        _add_matching_hashes(value, specs, found)
        return found
    if isinstance(value, Mapping):
        for k, v in value.items():
            if skip_meta_erasures and k == "gdpr_erasures":
                continue
            if isinstance(k, str):
                _add_matching_hashes(k, specs, found)
            found.update(_matched_hashes_in_value(v, specs))
        return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found.update(_matched_hashes_in_value(item, specs))
        return found
    return found


def _scan_cassette_matches(
    cassette: Cassette,
    specs: Sequence[_SubjectSpec],
) -> tuple[list[GDPRMatch], set[int]]:
    matches: list[GDPRMatch] = []
    matched_turns: set[int] = set()
    cpath = str(cassette.path)

    for shash in sorted(
        _matched_hashes_in_value(cassette.metadata, specs, skip_meta_erasures=True)
    ):
        matches.append(
            GDPRMatch(
                cassette_path=cpath,
                turn_index=-1,
                location="metadata",
                identifier_hash=shash,
            )
        )

    for idx, inter in enumerate(cassette.interactions):
        turn_hit = False
        fields: list[tuple[str, Any]] = [
            ("request.url", inter.request.url),
            ("request.headers", inter.request.headers),
            ("request.body", inter.request.body),
            ("response.headers", inter.response.headers),
            ("response.body", inter.response.body),
            ("response.stream_chunks", inter.response.stream_chunks),
            ("llm.text", inter.llm.text),
            ("llm.thinking", inter.llm.thinking),
            (
                "llm.tool_calls",
                [{"name": tc.name, "arguments": tc.arguments} for tc in inter.llm.tool_calls],
            ),
        ]
        for location, val in fields:
            if val is None or val == "" or val == [] or val == {}:
                continue
            hashes = sorted(_matched_hashes_in_value(val, specs))
            if hashes:
                turn_hit = True
                for shash in hashes:
                    matches.append(
                        GDPRMatch(
                            cassette_path=cpath,
                            turn_index=idx,
                            location=location,
                            identifier_hash=shash,
                        )
                    )
        if turn_hit:
            matched_turns.add(idx)

    return matches, matched_turns


def _redact_string(text: str, combined: re.Pattern[str], replacement: str) -> tuple[str, int]:
    if not text:
        return text, 0
    return combined.subn(replacement, text)


def _redact_value(
    value: Any,
    combined: re.Pattern[str],
    replacement: str,
    *,
    skip_meta_erasures: bool = False,
) -> tuple[Any, int]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                new_parsed, nested_cnt = _redact_value(parsed, combined, replacement)
                if nested_cnt == 0:
                    return value, 0
                return json.dumps(new_parsed, ensure_ascii=False), nested_cnt
        return _redact_string(value, combined, replacement)
    if isinstance(value, Mapping):
        total = 0
        out_dict: dict[Any, Any] = {}
        for k, v in value.items():
            if skip_meta_erasures and k == "gdpr_erasures":
                out_dict[k] = v
                continue
            new_k, kc = _redact_string(k, combined, replacement) if isinstance(k, str) else (k, 0)
            new_v, vc = _redact_value(v, combined, replacement)
            total += kc + vc
            out_dict[new_k] = new_v
        return out_dict, total
    if isinstance(value, list):
        total = 0
        out_list: list[Any] = []
        for item in value:
            new_item, ic = _redact_value(item, combined, replacement)
            total += ic
            out_list.append(new_item)
        return out_list, total
    if isinstance(value, tuple):
        total = 0
        out_items: list[Any] = []
        for item in value:
            new_item, ic = _redact_value(item, combined, replacement)
            total += ic
            out_items.append(new_item)
        return tuple(out_items), total
    return value, 0


def _redact_interaction(
    inter: Interaction,
    combined: re.Pattern[str],
    replacement: str,
) -> tuple[Interaction, int]:
    cnt_total = 0

    new_url, c_url = _redact_string(inter.request.url, combined, replacement)
    cnt_total += c_url
    new_req_hdrs, c_rh = _redact_value(inter.request.headers, combined, replacement)
    cnt_total += c_rh
    new_req_body, c_rb = _redact_value(inter.request.body, combined, replacement)
    cnt_total += c_rb

    new_resp_hdrs, c_rsh = _redact_value(inter.response.headers, combined, replacement)
    cnt_total += c_rsh
    new_resp_body, c_rsb = _redact_value(inter.response.body, combined, replacement)
    cnt_total += c_rsb

    new_chunks: tuple[str, ...] | None = inter.response.stream_chunks
    if inter.response.stream_chunks is not None:
        chunk_list: list[str] = []
        for chunk in inter.response.stream_chunks:
            new_chunk, c_ch = _redact_string(chunk, combined, replacement)
            cnt_total += c_ch
            chunk_list.append(new_chunk)
        new_chunks = tuple(chunk_list)

    new_text, c_txt = _redact_string(inter.llm.text, combined, replacement)
    cnt_total += c_txt
    new_thinking, c_thk = _redact_string(inter.llm.thinking, combined, replacement)
    cnt_total += c_thk

    new_tcs: list[ToolCall] = []
    for tc in inter.llm.tool_calls:
        new_name, c_tn = _redact_string(tc.name, combined, replacement)
        new_args, c_ta = _redact_value(tc.arguments, combined, replacement)
        cnt_total += c_tn + c_ta
        new_tcs.append(replace(tc, name=new_name, arguments=new_args))

    if cnt_total == 0:
        return inter, 0

    new_fp = fingerprint_request(inter.request.method, new_url, new_req_body, headers=new_req_hdrs)
    new_req: RecordedRequest = replace(
        inter.request,
        url=new_url,
        headers=new_req_hdrs,
        body=new_req_body,
        fingerprint=new_fp,
    )
    new_resp: RecordedResponse = replace(
        inter.response,
        headers=new_resp_hdrs,
        body=new_resp_body,
        stream_chunks=new_chunks,
    )
    new_llm: LLMCallSummary = replace(
        inter.llm,
        text=new_text,
        thinking=new_thinking,
        tool_calls=tuple(new_tcs),
    )
    return replace(inter, request=new_req, response=new_resp, llm=new_llm), cnt_total


def _compute_receipt_sha256(
    *,
    subject_hashes: Sequence[str],
    mode: str,
    affected_paths: Sequence[str],
    erased_at: str,
    redacted_occurrences: int,
    purged_turns: int,
    deleted_cassettes: int,
) -> str:
    payload = {
        "subject_hashes": list(subject_hashes),
        "mode": mode,
        "affected_paths": sorted(affected_paths),
        "erased_at": erased_at,
        "redacted_occurrences": redacted_occurrences,
        "purged_turns": purged_turns,
        "deleted_cassettes": deleted_cassettes,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _append_tombstone_metadata(
    cassette: Cassette,
    *,
    subject_hashes: Sequence[str],
    mode: str,
    erased_at: str,
) -> None:
    existing = cassette.metadata.get("gdpr_erasures")
    ledger: list[Any] = list(existing) if isinstance(existing, list) else []
    ledger.append(
        {
            "subject_hashes": list(subject_hashes),
            "mode": mode,
            "erased_at": erased_at,
        }
    )
    cassette.metadata["gdpr_erasures"] = ledger


def discover_subject_records(
    target: Cassette | Path | str,
    *,
    subjects: Sequence[str],
    case_sensitive: bool = False,
    encryption_key: str | bytes | None = None,
) -> GDPRErasureReport:
    """Discover all occurrences of GDPR/CCPA subject identifiers without mutating cassettes."""
    specs, _combined = _compile_subjects(subjects, case_sensitive=case_sensitive)
    cassettes, _persist = _resolve_target_cassettes(target, encryption_key=encryption_key)
    all_matches: list[GDPRMatch] = []
    affected_paths: list[str] = []
    matched_turn_total = 0

    for cas in cassettes:
        matches, turn_idxs = _scan_cassette_matches(cas, specs)
        if matches:
            all_matches.extend(matches)
            affected_paths.append(str(cas.path))
            matched_turn_total += len(turn_idxs)

    subject_hashes = [s.full_hash for s in specs]
    timestamp = datetime.now(timezone.utc).isoformat()
    receipt = _compute_receipt_sha256(
        subject_hashes=subject_hashes,
        mode="dry_run",
        affected_paths=affected_paths,
        erased_at=timestamp,
        redacted_occurrences=0,
        purged_turns=0,
        deleted_cassettes=0,
    )
    target_label = str(target.path) if isinstance(target, Cassette) else str(target)
    return GDPRErasureReport(
        target=target_label,
        subject_count=len(specs),
        subject_hashes=subject_hashes,
        mode="dry_run",
        scanned_cassettes=len(cassettes),
        affected_cassettes=len(affected_paths),
        matched_turns=matched_turn_total,
        redacted_occurrences=0,
        purged_turns=0,
        deleted_cassettes=0,
        erased_at=timestamp,
        receipt_sha256=receipt,
        matches=all_matches,
    )


def erase_subject_from_cassettes(
    target: Path | str | Cassette,
    *,
    subjects: Sequence[str],
    mode: str = "redact",
    tombstone_token: str = "[GDPR_ERASED]",
    case_sensitive: bool = False,
    dry_run: bool = False,
    record_tombstone_metadata: bool = True,
    encryption_key: str | bytes | None = None,
) -> GDPRErasureReport:
    """Execute GDPR Art. 17 erasure (`redact`, `purge_turns`, or `delete_cassette`)."""
    if mode not in VALID_ERASURE_MODES:
        valid = ", ".join(sorted(VALID_ERASURE_MODES))
        raise ValueError(f"Invalid GDPR erasure mode {mode!r}. Expected one of: {valid}")
    if dry_run:
        return discover_subject_records(
            target,
            subjects=subjects,
            case_sensitive=case_sensitive,
            encryption_key=encryption_key,
        )

    specs, combined = _compile_subjects(subjects, case_sensitive=case_sensitive)
    cassettes, persist = _resolve_target_cassettes(target, encryption_key=encryption_key)
    subject_hashes = [s.full_hash for s in specs]
    erased_at = datetime.now(timezone.utc).isoformat()

    all_matches: list[GDPRMatch] = []
    affected_paths: list[str] = []
    matched_turn_total = 0
    redacted_occurrences = 0
    purged_turns = 0
    deleted_cassettes = 0

    for cas in cassettes:
        matches, turn_idxs = _scan_cassette_matches(cas, specs)
        if not matches:
            continue
        all_matches.extend(matches)
        affected_paths.append(str(cas.path))
        matched_turn_total += len(turn_idxs)

        if mode == "delete_cassette":
            if persist:
                cas.path.unlink()
            else:
                cas.interactions.clear()
            deleted_cassettes += 1
            continue

        if mode == "redact":
            new_meta, meta_cnt = _redact_value(
                cas.metadata, combined, tombstone_token, skip_meta_erasures=True
            )
            redacted_occurrences += meta_cnt
            cas.metadata = copy.deepcopy(new_meta)
            new_interactions: list[Interaction] = []
            for inter in cas.interactions:
                redacted_inter, inter_cnt = _redact_interaction(inter, combined, tombstone_token)
                redacted_occurrences += inter_cnt
                new_interactions.append(redacted_inter)
            cas.interactions = new_interactions
            if record_tombstone_metadata:
                _append_tombstone_metadata(
                    cas,
                    subject_hashes=subject_hashes,
                    mode=mode,
                    erased_at=erased_at,
                )
            if persist:
                cas.save(encryption_key=encryption_key)
            continue

        # mode == "purge_turns"
        new_meta, meta_cnt = _redact_value(
            cas.metadata, combined, tombstone_token, skip_meta_erasures=True
        )
        redacted_occurrences += meta_cnt
        cas.metadata = copy.deepcopy(new_meta)
        kept: list[Interaction] = []
        for idx, inter in enumerate(cas.interactions):
            if idx in turn_idxs:
                purged_turns += 1
            else:
                kept.append(inter)
        cas.interactions = kept
        if record_tombstone_metadata:
            _append_tombstone_metadata(
                cas,
                subject_hashes=subject_hashes,
                mode=mode,
                erased_at=erased_at,
            )
        if persist:
            cas.save(encryption_key=encryption_key)

    receipt = _compute_receipt_sha256(
        subject_hashes=subject_hashes,
        mode=mode,
        affected_paths=affected_paths,
        erased_at=erased_at,
        redacted_occurrences=redacted_occurrences,
        purged_turns=purged_turns,
        deleted_cassettes=deleted_cassettes,
    )
    target_label = str(target.path) if isinstance(target, Cassette) else str(target)
    return GDPRErasureReport(
        target=target_label,
        subject_count=len(specs),
        subject_hashes=subject_hashes,
        mode=mode,
        scanned_cassettes=len(cassettes),
        affected_cassettes=len(affected_paths),
        matched_turns=matched_turn_total,
        redacted_occurrences=redacted_occurrences,
        purged_turns=purged_turns,
        deleted_cassettes=deleted_cassettes,
        erased_at=erased_at,
        receipt_sha256=receipt,
        matches=all_matches,
    )


def render_gdpr_text(report: GDPRErasureReport) -> str:
    """Render human-readable text receipt for GDPR/CCPA subject discovery or erasure."""
    lines = [
        f"GDPR Subject Erasure Report ({report.target})",
        f"Mode: {report.mode} | Subjects: {report.subject_count} | "
        f"Scanned: {report.scanned_cassettes} | Affected: {report.affected_cassettes}",
        f"Matched turns: {report.matched_turns} | Redacted: {report.redacted_occurrences} | "
        f"Purged turns: {report.purged_turns} | Deleted files: {report.deleted_cassettes}",
        f"Receipt SHA-256: {report.receipt_sha256} (erased_at={report.erased_at})",
    ]
    for m in report.matches:
        lines.append(
            f"- {m.cassette_path} turn {m.turn_index} [{m.location}] "
            f"(subject_hash={m.identifier_hash})"
        )
    return "\n".join(lines)


def render_gdpr_markdown(report: GDPRErasureReport) -> str:
    """Render Markdown compliance receipt for GDPR/CCPA subject discovery or erasure."""
    status = "CLEAN" if report.clean else f"MATCHES ({len(report.matches)})"
    lines = [
        "## GDPR / CCPA Right-to-Be-Forgotten Receipt",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Status**: {status} (`mode={report.mode}`)",
        f"- **Subjects**: {report.subject_count}",
        f"- **Scanned cassettes**: {report.scanned_cassettes}",
        f"- **Affected cassettes**: {report.affected_cassettes}",
        f"- **Redacted occurrences**: {report.redacted_occurrences}",
        f"- **Purged turns**: {report.purged_turns}",
        f"- **Deleted cassettes**: {report.deleted_cassettes}",
        f"- **Receipt SHA-256**: `{report.receipt_sha256}`",
    ]
    if report.matches:
        lines.extend(
            [
                "",
                "| Cassette | Turn | Location | Subject Hash |",
                "| --- | --- | --- | --- |",
            ]
        )
        for m in report.matches:
            lines.append(
                f"| `{m.cassette_path}` | {m.turn_index} | `{m.location}` | `{m.identifier_hash}` |"
            )
    return "\n".join(lines)


def _flatten_subjects(raw_subjects: Iterable[str]) -> list[str]:
    out: list[str] = []
    for item in raw_subjects:
        for part in item.split(","):
            trimmed = part.strip()
            if trimmed:
                out.append(trimmed)
    return out


def run_gdpr_erase_cli(
    target: Path,
    *,
    subjects: list[str],
    mode: str = "redact",
    tombstone_token: str = "[GDPR_ERASED]",
    case_sensitive: bool = False,
    dry_run: bool = False,
    verify_absent: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape gdpr-erase`."""
    flat_subjects = _flatten_subjects(subjects)
    try:
        if verify_absent:
            report = discover_subject_records(
                target,
                subjects=flat_subjects,
                case_sensitive=case_sensitive,
                encryption_key=encryption_key,
            )
        else:
            report = erase_subject_from_cassettes(
                target,
                subjects=flat_subjects,
                mode=mode,
                tombstone_token=tombstone_token,
                case_sensitive=case_sensitive,
                dry_run=dry_run,
                encryption_key=encryption_key,
            )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_gdpr_markdown(report)
    else:
        rendered = render_gdpr_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if verify_absent and not report.clean:
        return 1
    return 0

"""Keyed HMAC-SHA256 deterministic, format-preserving PII pseudonymizer for LLM cassettes."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from rhinotape.cassette import Cassette, _unsigned_metadata
from rhinotape.models import Interaction, RecordedRequest, RecordedResponse, TapeError
from rhinotape.parsers import parse_llm_interaction
from rhinotape.scrubbing import (
    PII_CREDIT_CARD,
    PII_EMAIL,
    PII_IPV4,
    PII_JWT,
    PII_PHONE,
    PII_SSN,
    fingerprint_request,
)

__all__ = [
    "PSEUDO_SALT_ENV",
    "Pseudonymizer",
]

PSEUDO_SALT_ENV = "RHINOTAPE_PSEUDO_SALT"

PII_UUID_RE: re.Pattern[str] = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

_ORDERED_CATEGORIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("jwt", PII_JWT),
    ("uuid", PII_UUID_RE),
    ("email", PII_EMAIL),
    ("credit_card", PII_CREDIT_CARD),
    ("ssn", PII_SSN),
    ("phone", PII_PHONE),
    ("ipv4", PII_IPV4),
)
_SUPPORTED_CATEGORY_NAMES: frozenset[str] = frozenset(name for name, _ in _ORDERED_CATEGORIES)


def _resolve_salt(salt: str | bytes | None, *, env_var: str = PSEUDO_SALT_ENV) -> bytes:
    raw: object = salt if salt is not None else os.environ.get(env_var)
    if raw is None:
        raise TapeError(
            f"Missing pseudonymization salt. Pass `salt=...` or set {env_var} in environment."
        )
    if isinstance(raw, bool):
        raise TypeError("Pseudonymization salt must be a str or bytes, got bool.")
    if isinstance(raw, bytes):
        if not raw:
            raise TapeError("Pseudonymization salt must not be empty.")
        return raw
    if not isinstance(raw, str) or not raw:
        raise TapeError("Pseudonymization salt must not be empty.")
    return raw.encode("utf-8")


def _luhn_check_digit(prefix15: str) -> str:
    total = 0
    # Compute check digit for 16th position (index 15, meaning right-to-left odd indices double)
    digits = [int(ch) for ch in prefix15]
    for rev_idx, digit in enumerate(reversed(digits), start=1):
        if rev_idx % 2 == 1:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return str((10 - (total % 10)) % 10)


class Pseudonymizer:
    """Deterministic HMAC-SHA256 format-preserving PII & identifier pseudonymizer."""

    def __init__(
        self,
        salt: str | bytes | None = None,
        *,
        categories: Iterable[str] = ("email", "phone", "ssn", "credit_card", "ipv4", "jwt", "uuid"),
        env_var: str = PSEUDO_SALT_ENV,
    ) -> None:
        self._salt = _resolve_salt(salt, env_var=env_var)
        selected: set[str] = set()
        for raw_cat in categories:
            norm = raw_cat.strip().lower()
            if not norm:
                continue
            if norm not in _SUPPORTED_CATEGORY_NAMES:
                valid = ", ".join(sorted(_SUPPORTED_CATEGORY_NAMES))
                raise ValueError(f"Unknown pseudonymize category {raw_cat!r}. Expected: {valid}")
            selected.add(norm)
        self._categories: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
            (name, pat) for name, pat in _ORDERED_CATEGORIES if name in selected
        )

    def _digest(self, category: str, raw_value: str) -> bytes:
        canonical = (
            raw_value.lower().strip() if category in {"email", "uuid"} else raw_value.strip()
        )
        msg = f"{category}:{canonical}".encode()
        return hmac.new(self._salt, msg, hashlib.sha256).digest()

    def _replacement(self, category: str, raw_value: str) -> str:
        d = self._digest(category, raw_value)
        h = d.hex()
        if category == "email":
            return f"user_{h[:10]}@example.invalid"
        if category == "ipv4":
            octet = 1 + (int.from_bytes(d[:4], "big") % 254)
            return f"198.51.100.{octet}"
        if category == "phone":
            line_num = int.from_bytes(d[:2], "big") % 100
            return f"+1-202-555-01{line_num:02d}"
        if category == "ssn":
            serial = 1 + (int.from_bytes(d[:2], "big") % 9999)
            return f"900-00-{serial:04d}"
        if category == "credit_card":
            # Build Luhn-valid 16-digit Visa test number starting with 411111
            middle9 = f"{int.from_bytes(d[:6], 'big') % 1_000_000_000:09d}"
            p15 = f"411111{middle9}"
            full16 = f"{p15}{_luhn_check_digit(p15)}"
            return f"{full16[0:4]}-{full16[4:8]}-{full16[8:12]}-{full16[12:16]}"
        if category == "jwt":
            return f"eyJhbGciOiJub25lIn0.eyJsub_{h[:12]}.sig_{h[12:24]}"
        # category == "uuid": deterministic RFC 4122 version-5 variant bits.
        # Re-key if hex groups happen to form 16 decimal digits matching credit_card/phone PII.
        attempt = 0
        while True:
            seed = (
                d
                if attempt == 0
                else hmac.new(self._salt, d + attempt.to_bytes(2, "big"), hashlib.sha256).digest()
            )
            raw16 = bytearray(seed[:16])
            raw16[6] = (raw16[6] & 0x0F) | 0x50
            raw16[8] = (raw16[8] & 0x3F) | 0x80
            uh = bytes(raw16).hex()
            candidate = f"{uh[0:8]}-{uh[8:12]}-{uh[12:16]}-{uh[16:20]}-{uh[20:32]}"
            if not PII_CREDIT_CARD.search(candidate) and not PII_PHONE.search(candidate):
                return candidate
            attempt += 1

    def pseudonymize_text(self, text: str) -> tuple[str, int]:
        """Pseudonymize all configured PII categories in `text`, returning (new_text, count)."""
        if not text or not self._categories:
            return text, 0
        pending: list[tuple[int, str, re.Pattern[str], re.Match[str]]] = []
        for idx, (cat, pat) in enumerate(self._categories):
            m = pat.search(text, 0)
            if m is not None:
                pending.append((idx, cat, pat, m))
        if not pending:
            return text, 0

        pieces: list[str] = []
        pos = 0
        total = 0
        while pending:
            next_pending: list[tuple[int, str, re.Pattern[str], re.Match[str]]] = []
            best: tuple[int, str, re.Pattern[str], re.Match[str]] | None = None
            for idx, cat, pat, m in pending:
                if m.start() < pos:
                    m2 = pat.search(text, pos)
                    if m2 is None:
                        continue
                    m = m2
                next_pending.append((idx, cat, pat, m))
                if best is None or (m.start(), idx) < (best[3].start(), best[0]):
                    best = (idx, cat, pat, m)
            if best is None:
                break
            pending = next_pending
            _, win_cat, _, win_m = best
            pieces.append(text[pos : win_m.start()])
            pieces.append(self._replacement(win_cat, win_m.group(0)))
            total += 1
            pos = win_m.end()
            if pos >= len(text):
                break

        pieces.append(text[pos:])
        return "".join(pieces), total

    def pseudonymize_value(self, value: Any) -> tuple[Any, int]:
        """Recursively pseudonymize strings, nested JSON strings, lists, and dicts."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, (dict, list)):
                    new_parsed, nested_cnt = self.pseudonymize_value(parsed)
                    if nested_cnt == 0:
                        return value, 0
                    return json.dumps(new_parsed, ensure_ascii=False), nested_cnt
            return self.pseudonymize_text(value)
        if isinstance(value, list):
            total = 0
            out_list: list[Any] = []
            for item in value:
                new_item, cnt = self.pseudonymize_value(item)
                total += cnt
                out_list.append(new_item)
            return out_list, total
        if isinstance(value, dict):
            total = 0
            out_dict: dict[Any, Any] = {}
            for k, v in value.items():
                new_k, k_cnt = self.pseudonymize_text(k) if isinstance(k, str) else (k, 0)
                new_v, v_cnt = self.pseudonymize_value(v)
                total += k_cnt + v_cnt
                out_dict[new_k] = new_v
            return out_dict, total
        return value, 0

    def pseudonymize_cassette(
        self,
        cassette: Cassette,
        *,
        rehash: bool = True,
    ) -> tuple[Cassette, int]:
        """Pseudonymize every interaction and metadata in `cassette`, re-parsing LLM metadata."""
        total = 0
        new_meta, meta_cnt = self.pseudonymize_value(_unsigned_metadata(cassette.metadata))
        total += meta_cnt

        new_interactions: list[Interaction] = []
        for inter in cassette.interactions:
            new_url, c_url = self.pseudonymize_text(inter.request.url)
            new_req_hdrs, c_rh = self.pseudonymize_value(inter.request.headers)
            if inter.request.body_encoding in {"base64", "empty"}:
                new_req_body, c_rb = inter.request.body, 0
            else:
                new_req_body, c_rb = self.pseudonymize_value(inter.request.body)
            req_cnt = c_url + c_rh + c_rb

            new_resp_hdrs, c_rsh = self.pseudonymize_value(inter.response.headers)
            if inter.response.body_encoding in {"base64", "empty"}:
                new_resp_body, c_rsb = inter.response.body, 0
            else:
                new_resp_body, c_rsb = self.pseudonymize_value(inter.response.body)
            resp_cnt = c_rsh + c_rsb

            new_chunks: tuple[str, ...] | None = None
            if inter.response.stream_chunks is not None:
                chunk_list: list[str] = []
                for chunk in inter.response.stream_chunks:
                    p_chunk, cnt = self.pseudonymize_text(chunk)
                    resp_cnt += cnt
                    chunk_list.append(p_chunk)
                new_chunks = tuple(chunk_list)

            inter_cnt = req_cnt + resp_cnt
            total += inter_cnt
            if inter_cnt == 0:
                new_interactions.append(inter)
                continue

            new_fp = (
                fingerprint_request(
                    inter.request.method,
                    new_url,
                    new_req_body,
                    headers=new_req_hdrs,
                )
                if rehash and req_cnt > 0
                else inter.request.fingerprint
            )
            new_req = RecordedRequest(
                method=inter.request.method,
                url=new_url,
                headers=new_req_hdrs,
                body=new_req_body,
                fingerprint=new_fp,
                body_encoding=inter.request.body_encoding,
            )
            new_resp = RecordedResponse(
                status_code=inter.response.status_code,
                headers=new_resp_hdrs,
                body=new_resp_body,
                body_encoding=inter.response.body_encoding,
                stream_chunks=new_chunks,
                chunk_delays_ms=inter.response.chunk_delays_ms,
            )
            ct = next(
                (v for k, v in new_resp_hdrs.items() if k.lower() == "content-type"),
                "",
            )
            new_llm = parse_llm_interaction(
                url=new_url,
                request_body=new_req_body,
                response_body=new_resp_body,
                stream_chunks=new_chunks,
                content_type=ct,
            )
            if inter.llm.ttft_ms is not None or inter.llm.tokens_per_second is not None:
                new_llm = replace(
                    new_llm,
                    ttft_ms=inter.llm.ttft_ms,
                    tokens_per_second=inter.llm.tokens_per_second,
                )
            new_interactions.append(
                Interaction(
                    request=new_req,
                    response=new_resp,
                    latency_ms=inter.latency_ms,
                    llm=new_llm,
                )
            )

        updated = Cassette(
            path=cassette.path,
            interactions=new_interactions,
            recorded_at=cassette.recorded_at,
            metadata=new_meta if isinstance(new_meta, dict) else {},
        )
        return updated, total

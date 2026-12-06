"""Deterministic JSON Schema value generator and synthetic cassette builder."""

from __future__ import annotations

import copy
import json
import math
import random
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.jsonschema_validator import (
    _canonical_json_key,
    load_json_schema,
    validate_json_schema,
)
from rhinotape.mock import CassetteBuilder

__all__ = [
    "synthesize_cassette_from_schema",
    "synthesize_json_value",
]


def _resolve_ref(ref: str, root: dict[str, Any]) -> Any:
    if not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        unesc = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, Mapping) and unesc in cur:
            cur = cur[unesc]
        else:
            return None
    return cur


def _merge_subschemas(subschemas: list[Any], root: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    props: dict[str, Any] = {}
    req: list[str] = []
    for raw_sub in subschemas:
        sub = raw_sub
        if isinstance(sub, Mapping) and "$ref" in sub:
            resolved = _resolve_ref(str(sub["$ref"]), root)
            if isinstance(resolved, Mapping):
                sub = resolved
        if not isinstance(sub, Mapping):
            continue
        for k, v in sub.items():
            if k == "properties" and isinstance(v, Mapping):
                for pk, pv in v.items():
                    props[str(pk)] = pv
            elif k == "required" and isinstance(v, list):
                for r in v:
                    if isinstance(r, str) and r not in req:
                        req.append(r)
            else:
                merged[str(k)] = copy.deepcopy(v)
    if props:
        merged["properties"] = props
    if req:
        merged["required"] = req
    return merged


_PRINTABLE_ASCII: tuple[str, ...] = tuple(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
    + "".join(
        chr(c)
        for c in range(32, 127)
        if chr(c) not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
    )
)
_PATTERN_ESCAPES: dict[str, tuple[str, ...]] = {
    "d": tuple("0123456789"),
    "D": tuple("abcdefghijklmnopqrstuvwxyz"),
    "w": tuple("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"),
    "W": tuple("-!:@"),
    "s": (" ",),
    "S": tuple("abcdefghijklmnopqrstuvwxyz0123456789"),
    "t": ("\t",),
    "n": ("\n",),
    "r": ("\r",),
}
_QUANT_RE = re.compile(r"\{(\d+)(?:,(\d*))?\}")


def _split_top_level_alt(body: str) -> list[str]:
    branches: list[str] = []
    start = 0
    in_class = False
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[" and not in_class:
            in_class = True
            if i + 1 < len(body) and body[i + 1] == "^":
                i += 1
            if i + 1 < len(body) and body[i + 1] == "]":
                i += 1
        elif ch == "]" and in_class:
            in_class = False
        elif ch == "|" and not in_class:
            branches.append(body[start:i])
            start = i + 1
        i += 1
    branches.append(body[start:])
    return branches


def _parse_char_class(pat: str, start: int) -> tuple[tuple[str, ...], int]:
    n = len(pat)
    i = start + 1
    negated = False
    if i < n and pat[i] == "^":
        negated = True
        i += 1
    items: list[str] = []
    if i < n and pat[i] == "]":
        items.append("]")
        i += 1
    while i < n and pat[i] != "]":
        if pat[i] == "\\" and i + 1 < n:
            esc = pat[i + 1]
            if esc in _PATTERN_ESCAPES:
                items.extend(_PATTERN_ESCAPES[esc])
                i += 2
                continue
            ch1 = esc
            i += 2
        else:
            ch1 = pat[i]
            i += 1
        if i + 1 < n and pat[i] == "-" and pat[i + 1] != "]":
            if pat[i + 1] == "\\" and i + 2 < n:
                ch2 = pat[i + 2]
                i += 3
            else:
                ch2 = pat[i + 1]
                i += 2
            lo_ord, hi_ord = ord(ch1), ord(ch2)
            if lo_ord > hi_ord:
                raise ValueError(f"Invalid character range in {pat!r}.")
            items.extend(chr(c) for c in range(lo_ord, hi_ord + 1))
        else:
            items.append(ch1)
    if i >= n or pat[i] != "]":
        raise ValueError(f"Unclosed character class in {pat!r}.")
    if negated:
        excluded = set(items)
        pool = tuple(c for c in _PRINTABLE_ASCII if c not in excluded)
    else:
        pool = tuple(dict.fromkeys(items))
    if not pool:
        raise ValueError(f"Empty character class in {pat!r}.")
    return pool, i + 1


def _parse_flat_pattern(body: str) -> list[tuple[tuple[str, ...], int, int | None]]:
    tokens: list[tuple[tuple[str, ...], int, int | None]] = []
    i = 0
    n = len(body)
    while i < n:
        ch = body[i]
        if ch == "[":
            pool, i = _parse_char_class(body, i)
        elif ch == "\\":
            if i + 1 >= n:
                raise ValueError(f"Trailing backslash in {body!r}.")
            esc = body[i + 1]
            pool = _PATTERN_ESCAPES.get(esc, (esc,))
            i += 2
        elif ch == ".":
            pool = tuple(c for c in _PRINTABLE_ASCII if c != "\n")
            i += 1
        elif ch in ("^", "$"):
            i += 1
            continue
        else:
            pool = (ch,)
            i += 1

        min_rep = 1
        max_rep: int | None = 1
        has_quant = False
        if i < n:
            nxt = body[i]
            if nxt == "+":
                min_rep, max_rep, has_quant = 1, None, True
                i += 1
            elif nxt == "*":
                min_rep, max_rep, has_quant = 0, None, True
                i += 1
            elif nxt == "?":
                min_rep, max_rep, has_quant = 0, 1, True
                i += 1
            elif nxt == "{":
                m = _QUANT_RE.match(body, i)
                if m is not None:
                    has_quant = True
                    min_rep = int(m.group(1))
                    if m.group(2) is None:
                        max_rep = min_rep
                    elif m.group(2) == "":
                        max_rep = None
                    else:
                        max_rep = int(m.group(2))
                    i = m.end()
            if has_quant and i < n and body[i] == "?":
                i += 1
        tokens.append((pool, min_rep, max_rep))
    return tokens


def _has_even_trailing_backslashes(text: str, end_idx: int) -> bool:
    bs = 0
    k = end_idx
    while k >= 0 and text[k] == "\\":
        bs += 1
        k -= 1
    return bs % 2 == 0


def _synth_pattern(pattern: str, min_l: int, max_l: int | None, rng: random.Random) -> str:
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern {pattern!r}: {exc}") from exc

    branches = _split_top_level_alt(pattern)
    last_err: ValueError | None = None
    for branch in branches:
        work = branch
        anchored_start = False
        anchored_end = False
        if work.startswith("\\A"):
            anchored_start = True
            work = work[2:]
        elif work.startswith("^"):
            anchored_start = True
            work = work[1:]
        if work.endswith("\\Z") and _has_even_trailing_backslashes(work, len(work) - 3):
            anchored_end = True
            work = work[:-2]
        elif work.endswith("$") and _has_even_trailing_backslashes(work, len(work) - 2):
            anchored_end = True
            work = work[:-1]

        try:
            tokens = _parse_flat_pattern(work)
        except ValueError as exc:
            last_err = exc
            continue

        total_min = sum(t[1] for t in tokens)
        if max_l is not None and total_min > max_l:
            last_err = ValueError(
                f"Pattern {pattern!r} minimum length {total_min} exceeds maxLength={max_l}."
            )
            continue

        counts = [t[1] for t in tokens]
        cur_len = total_min
        for idx, (_, min_r, max_r) in enumerate(tokens):
            if max_r is None or max_r > min_r:
                room = (max_l - cur_len) if max_l is not None else 3
                if max_r is not None:
                    room = min(room, max_r - counts[idx])
                if room > 0:
                    cap = min(room, 3 if max_r is None else room)
                    extra = rng.randint(0, cap)
                    counts[idx] += extra
                    cur_len += extra

        if cur_len < min_l:
            expandable = [
                idx
                for idx, (_, _, max_r) in enumerate(tokens)
                if max_r is None or counts[idx] < max_r
            ]
            while cur_len < min_l and expandable:
                pick = expandable[rng.randrange(len(expandable))]
                counts[pick] += 1
                cur_len += 1
                max_r = tokens[pick][2]
                if max_r is not None and counts[pick] >= max_r:
                    expandable.remove(pick)

        chars: list[str] = []
        for (pool, _, _), cnt in zip(tokens, counts, strict=False):
            for _ in range(cnt):
                chars.append(pool[rng.randrange(len(pool))])
        s_val = "".join(chars)

        if len(s_val) < min_l and (not anchored_start or not anchored_end):
            pad = "x" * (min_l - len(s_val))
            s_val = (pad + s_val) if anchored_end and not anchored_start else (s_val + pad)

        if (
            len(s_val) >= min_l
            and (max_l is None or len(s_val) <= max_l)
            and compiled.search(s_val) is not None
        ):
            return s_val
        last_err = ValueError(
            f"Generated string {s_val!r} failed constraints for pattern {pattern!r}."
        )

    if last_err is not None:
        raise last_err
    raise ValueError(f"Unable to synthesize string for pattern {pattern!r}.")


def _int_domain_alternatives(schema: Mapping[str, Any]) -> list[int]:
    has_min = False
    int_lo = -1000
    raw_min = schema.get("minimum")
    min_num = (
        float(raw_min)
        if isinstance(raw_min, (int, float)) and not isinstance(raw_min, bool)
        else None
    )
    if min_num is not None:
        int_lo = math.ceil(min_num)
        has_min = True
    if "exclusiveMinimum" in schema:
        ex_lo = schema["exclusiveMinimum"]
        if ex_lo is True and min_num is not None:
            int_lo = max(int_lo, math.floor(min_num) + 1)
        elif isinstance(ex_lo, (int, float)) and not isinstance(ex_lo, bool):
            int_lo = max(int_lo, math.floor(float(ex_lo)) + 1)
            has_min = True

    has_max = False
    int_hi = 1000
    raw_max = schema.get("maximum")
    max_num = (
        float(raw_max)
        if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool)
        else None
    )
    if max_num is not None:
        int_hi = math.floor(max_num)
        has_max = True
    if "exclusiveMaximum" in schema:
        ex_hi = schema["exclusiveMaximum"]
        if ex_hi is True and max_num is not None:
            int_hi = min(int_hi, math.ceil(max_num) - 1)
        elif isinstance(ex_hi, (int, float)) and not isinstance(ex_hi, bool):
            int_hi = min(int_hi, math.ceil(float(ex_hi)) - 1)
            has_max = True

    if has_min and has_max and int_hi < int_lo:
        return []

    mult = schema.get("multipleOf")
    if isinstance(mult, int) and not isinstance(mult, bool) and mult > 1:
        if has_min and has_max:
            first_m = ((int_lo + mult - 1) // mult) * mult
            last_m = (int_hi // mult) * mult
            if last_m < first_m:
                return []
            out: list[int] = []
            cur = first_m
            while cur <= last_m and len(out) < 256:
                out.append(cur)
                cur += mult
            return out
        if has_min:
            first_m = ((int_lo + mult - 1) // mult) * mult
            return [first_m + i * mult for i in range(256)]
        if has_max:
            last_m = (int_hi // mult) * mult
            return [last_m - i * mult for i in range(256)]
        return [mult * (i + 1) for i in range(256)]

    if isinstance(mult, float) and not isinstance(mult, bool) and mult >= 1.0:
        lo_bound = int_lo if has_min else (None if has_max else 1)
        hi_bound = int_hi if has_max else None
        k_start = (
            math.ceil(lo_bound / mult) - 1
            if lo_bound is not None
            else (math.floor(hi_bound / mult) + 1 if hi_bound is not None else 1)
        )
        step_k = -1 if (lo_bound is None and hi_bound is not None) else 1
        out_f: list[int] = []
        for idx_step in range(4096):
            k = k_start + idx_step * step_k
            cand = round(k * mult)
            if lo_bound is not None and cand < lo_bound:
                if step_k < 0:
                    break
                continue
            if hi_bound is not None and cand > hi_bound:
                if step_k > 0:
                    break
                continue
            rem = cand % mult
            if math.isclose(rem, 0.0, abs_tol=1e-9) or math.isclose(rem, mult, abs_tol=1e-9):
                if not out_f or out_f[-1] != cand:
                    out_f.append(cand)
                    if len(out_f) >= 256:
                        break
        return out_f

    if has_min and has_max:
        values: list[int] = (
            list(range(int_lo, int_hi + 1))
            if (int_hi - int_lo) <= 1024
            else list(range(int_lo, int_lo + 256))
        )
    elif has_min:
        values = list(range(int_lo, int_lo + 256))
    elif has_max:
        values = list(range(int_hi, int_hi - 256, -1))
    else:
        values = list(range(1, 257))

    if isinstance(mult, float) and not isinstance(mult, bool) and mult > 0:
        return [
            v
            for v in values
            if math.isclose(v % mult, 0.0, abs_tol=1e-9)
            or math.isclose(v % mult, mult, abs_tol=1e-9)
        ]
    return values


def _deterministic_alternatives(
    schema: Any,
    root: dict[str, Any],
    active_refs: frozenset[str],
) -> list[Any]:
    cur: Any = schema
    seen_refs = set(active_refs)
    while isinstance(cur, Mapping) and "$ref" in cur:
        ref = str(cur["$ref"])
        if ref in seen_refs:
            return []
        target = _resolve_ref(ref, root)
        if target is None:
            return []
        seen_refs.add(ref)
        cur = target

    if cur is True:
        return [None, False, True, *(f"item_{i}" for i in range(256))]
    if not isinstance(cur, Mapping):
        return []
    if "const" in cur:
        return [copy.deepcopy(cur["const"])]
    if "enum" in cur and isinstance(cur["enum"], list):
        return [copy.deepcopy(item) for item in cur["enum"]]
    if "allOf" in cur and isinstance(cur["allOf"], list):
        merged = _merge_subschemas(cur["allOf"], root)
        return _deterministic_alternatives(merged, root, frozenset(seen_refs))

    for comb in ("anyOf", "oneOf"):
        opts = cur.get(comb)
        if isinstance(opts, list) and opts:
            alts: list[Any] = []
            for opt in opts:
                if opt is False:
                    continue
                alts.extend(_deterministic_alternatives(opt, root, frozenset(seen_refs)))
            return alts

    raw_type = cur.get("type")
    if isinstance(raw_type, list):
        types = [str(t).lower() for t in raw_type]
    elif isinstance(raw_type, str):
        types = [raw_type.lower()]
    else:
        types = []

    out_alts: list[Any] = []
    for t_name in types:
        if t_name == "boolean":
            out_alts.extend((False, True))
        elif t_name == "null":
            out_alts.append(None)
        elif t_name == "integer":
            out_alts.extend(_int_domain_alternatives(cur))
    if not out_alts and not cur:
        return [None, False, True, *(f"item_{i}" for i in range(256))]
    return out_alts


def _synth_unique_item(
    elem_sch: Any,
    root: dict[str, Any],
    rng: random.Random,
    depth: int,
    active_refs: frozenset[str],
    seen_keys: set[Any],
    reserved_keys: set[Any] | None = None,
) -> tuple[bool, Any]:
    blocked = seen_keys | reserved_keys if reserved_keys else seen_keys
    for _ in range(16):
        cand = _synth_node(elem_sch, root, rng, depth + 1, active_refs)
        cand_key = _canonical_json_key(cand)
        if cand_key not in blocked:
            seen_keys.add(cand_key)
            return (True, cand)

    alts = _deterministic_alternatives(elem_sch, root, active_refs)
    for alt in alts:
        alt_key = _canonical_json_key(alt)
        if alt_key not in blocked:
            seen_keys.add(alt_key)
            return (True, alt)

    if reserved_keys:
        for _ in range(16):
            cand = _synth_node(elem_sch, root, rng, depth + 1, active_refs)
            cand_key = _canonical_json_key(cand)
            if cand_key not in seen_keys:
                seen_keys.add(cand_key)
                return (True, cand)
        for alt in alts:
            alt_key = _canonical_json_key(alt)
            if alt_key not in seen_keys:
                seen_keys.add(alt_key)
                return (True, alt)

    return (False, None)


def _tuple_alt_keys(
    elem_schemas: list[Any],
    root: dict[str, Any],
    active_refs: frozenset[str],
) -> list[list[Any]]:
    per_pos: list[list[Any]] = []
    for es in elem_schemas:
        if es is True or (isinstance(es, Mapping) and not es):
            per_pos.append([])
            continue
        keys = list(
            dict.fromkeys(
                _canonical_json_key(a) for a in _deterministic_alternatives(es, root, active_refs)
            )
        )
        per_pos.append(keys)
    return per_pos


def _synth_tuple_array(
    elem_schemas: list[Any],
    min_i: int | None,
    unique_items: bool,
    root: dict[str, Any],
    rng: random.Random,
    depth: int,
    active_refs: frozenset[str],
    seen_keys: set[Any],
) -> list[Any]:
    if not unique_items:
        out = [_synth_node(es, root, rng, depth + 1, active_refs) for es in elem_schemas]
        if min_i is not None and len(out) < min_i:
            raise ValueError(f"Cannot satisfy array minItems={min_i}.")
        return out
    alt_keys = _tuple_alt_keys(elem_schemas, root, active_refs)
    out = []
    for idx, elem_sch in enumerate(elem_schemas):
        forced: set[Any] = set()
        for j in range(len(elem_schemas) - 1, idx, -1):
            keys_j = alt_keys[j]
            if keys_j:
                avail = [k for k in keys_j if k not in forced]
                if len(avail) == 1:
                    forced.add(avail[0])
        ok, val = _synth_unique_item(
            elem_sch,
            root,
            rng,
            depth,
            active_refs,
            seen_keys,
            reserved_keys=forced or None,
        )
        if not ok:
            break
        out.append(val)
    if min_i is not None and len(out) < min_i:
        raise ValueError(f"Cannot satisfy array minItems={min_i} with uniqueItems=True.")
    return out


def _synth_node(
    schema: Any,
    root: dict[str, Any],
    rng: random.Random,
    depth: int,
    active_refs: frozenset[str],
) -> Any:
    if schema is True:
        return {"ok": True}
    if schema is False:
        raise ValueError("Cannot synthesize a value for boolean schema False.")
    if not isinstance(schema, Mapping):
        raise TypeError(f"Schema node must be dict or bool, got {type(schema).__name__}")
    if depth > 16:
        return None

    if "$ref" in schema:
        ref = str(schema["$ref"])
        if ref in active_refs:
            return None
        target = _resolve_ref(ref, root)
        if target is not None:
            return _synth_node(target, root, rng, depth + 1, active_refs | {ref})

    if "const" in schema:
        return copy.deepcopy(schema["const"])

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        return copy.deepcopy(schema["enum"][rng.randrange(len(schema["enum"]))])

    if "allOf" in schema and isinstance(schema["allOf"], list):
        merged = _merge_subschemas(schema["allOf"], root)
        return _synth_node(merged, root, rng, depth + 1, active_refs)

    for comb in ("anyOf", "oneOf"):
        opts = schema.get(comb)
        if isinstance(opts, list) and opts:
            for opt in opts:
                if opt is False:
                    continue
                if isinstance(opt, Mapping) and opt.get("type") == "null" and len(opts) > 1:
                    continue
                try:
                    return _synth_node(opt, root, rng, depth + 1, active_refs)
                except ValueError:
                    continue
            return _synth_node(opts[0], root, rng, depth + 1, active_refs)

    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        non_null = [str(t) for t in raw_type if str(t).lower() != "null"]
        chosen_type = non_null[0].lower() if non_null else "null"
    elif isinstance(raw_type, str):
        chosen_type = raw_type.lower()
    elif (
        "properties" in schema
        or "patternProperties" in schema
        or "required" in schema
        or "minProperties" in schema
        or "additionalProperties" in schema
    ):
        chosen_type = "object"
    elif (
        "items" in schema
        or "prefixItems" in schema
        or "uniqueItems" in schema
        or "minItems" in schema
    ):
        chosen_type = "array"
    else:
        chosen_type = "string"

    if chosen_type == "null":
        return None

    if chosen_type == "boolean":
        return bool(rng.randint(0, 1))

    if chosen_type in {"integer", "number"}:
        is_int = chosen_type == "integer"
        step = 1.0 if is_int else 0.25
        lo = float("-inf")
        hi = float("inf")
        has_min = False
        raw_min = schema.get("minimum")
        if isinstance(raw_min, (int, float)) and not isinstance(raw_min, bool):
            lo = float(raw_min)
            has_min = True
        if "exclusiveMinimum" in schema:
            ex_lo = schema["exclusiveMinimum"]
            if ex_lo is True and has_min:
                lo = max(lo, float(raw_min) + step)  # type: ignore[arg-type]
            elif isinstance(ex_lo, (int, float)) and not isinstance(ex_lo, bool):
                lo = max(lo, float(ex_lo) + step)
                has_min = True
        has_max = False
        raw_max = schema.get("maximum")
        if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool):
            hi = float(raw_max)
            has_max = True
        if "exclusiveMaximum" in schema:
            ex_hi = schema["exclusiveMaximum"]
            if ex_hi is True and has_max:
                hi = min(hi, float(raw_max) - step)  # type: ignore[arg-type]
            elif isinstance(ex_hi, (int, float)) and not isinstance(ex_hi, bool):
                hi = min(hi, float(ex_hi) - step)
                has_max = True
        if not has_min:
            lo = min(1.0, hi - (10.0 if is_int else 1.0)) if has_max else 1.0
        if not has_max:
            hi = max(1000.0, lo + (10.0 if is_int else 1.0))
        if hi < lo:
            hi = lo + (10.0 if is_int else 1.0)
        mult = schema.get("multipleOf")
        if is_int:
            int_lo = math.ceil(lo)
            int_hi = math.floor(max(lo, hi))
            if isinstance(mult, int) and not isinstance(mult, bool) and mult > 1:
                first_m = ((int_lo + mult - 1) // mult) * mult
                last_m = (int_hi // mult) * mult
                if first_m <= last_m:
                    steps = (last_m - first_m) // mult
                    return first_m + rng.randint(0, steps) * mult
                return first_m
            return rng.randint(int_lo, int_hi)
        if isinstance(mult, (int, float)) and not isinstance(mult, bool) and mult > 0:
            ticks = math.ceil(lo / float(mult))
            return round(ticks * float(mult), 8)
        val_f = round(rng.uniform(lo, min(hi, lo + 100.0)), 2)
        return val_f

    if chosen_type == "string":
        raw_min_l = schema.get("minLength")
        min_l = (
            max(0, int(raw_min_l))
            if isinstance(raw_min_l, int) and not isinstance(raw_min_l, bool)
            else 0
        )
        raw_max_l = schema.get("maxLength")
        max_l = (
            int(raw_max_l)
            if isinstance(raw_max_l, int) and not isinstance(raw_max_l, bool)
            else None
        )
        raw_pattern = schema.get("pattern")
        fmt = str(schema.get("format") or "").lower()
        if fmt == "email":
            s_val = f"user{rng.randint(10, 999)}@example.com"
        elif fmt == "uuid":
            p1 = f"{rng.getrandbits(32):08x}-{rng.getrandbits(16):04x}"
            p2 = f"4{rng.getrandbits(12):03x}-8{rng.getrandbits(12):03x}"
            s_val = f"{p1}-{p2}-{rng.getrandbits(48):012x}"
        elif fmt == "date-time":
            s_val = "2026-01-15T12:30:00Z"
        elif fmt == "uri":
            s_val = f"https://example.com/item/{rng.randint(1, 999)}"
        elif fmt == "ipv4":
            s_val = f"192.0.2.{rng.randint(1, 254)}"
        else:
            s_val = f"sample_{rng.randint(100, 999)}"
        if len(s_val) < min_l:
            s_val = s_val + ("x" * (min_l - len(s_val)))
        if max_l is not None and len(s_val) > max_l:
            s_val = s_val[:max_l]
        if isinstance(raw_pattern, str):
            try:
                if re.search(raw_pattern, s_val) is None:
                    return _synth_pattern(raw_pattern, min_l, max_l, rng)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern {raw_pattern!r}: {exc}") from exc
        return s_val

    if chosen_type == "array":
        raw_min_i = schema.get("minItems")
        min_i = (
            int(raw_min_i)
            if isinstance(raw_min_i, int) and not isinstance(raw_min_i, bool)
            else None
        )
        raw_max_i = schema.get("maxItems")
        max_i = (
            int(raw_max_i)
            if isinstance(raw_max_i, int) and not isinstance(raw_max_i, bool)
            else None
        )
        unique_items = schema.get("uniqueItems") is True
        seen_keys: set[Any] = set()
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list):
            tail_sch = schema.get("items", False)
            eff_min = len(prefix_items) if min_i is None else min_i
            eff_max = max(len(prefix_items), eff_min) if max_i is None else max_i
            target_len = min(eff_max, max(eff_min, len(prefix_items)))
            elem_schemas: list[Any] = []
            for idx in range(target_len):
                if idx < len(prefix_items):
                    elem_schemas.append(prefix_items[idx])
                elif tail_sch is False or tail_sch is None:
                    break
                else:
                    elem_schemas.append(tail_sch)
            return _synth_tuple_array(
                elem_schemas, min_i, unique_items, root, rng, depth, active_refs, seen_keys
            )

        eff_min_std = 1 if min_i is None else min_i
        eff_max_std = max(2, eff_min_std) if max_i is None else max_i
        count = min(eff_max_std, max(eff_min_std, 0 if max_i == 0 else 1))
        items_sch = schema.get("items", {"type": "string"})
        if isinstance(items_sch, list):
            tuple_len = min(eff_max_std, max(count, len(items_sch) if eff_min_std > 0 else 0))
            tail_add = schema.get("additionalItems", {"type": "string"})
            tuple_schemas: list[Any] = []
            for i in range(tuple_len):
                if i < len(items_sch):
                    tuple_schemas.append(items_sch[i])
                elif tail_add is False:
                    break
                else:
                    tuple_schemas.append({"type": "string"} if tail_add is True else tail_add)
            return _synth_tuple_array(
                tuple_schemas, min_i, unique_items, root, rng, depth, active_refs, seen_keys
            )
        if not unique_items:
            return [_synth_node(items_sch, root, rng, depth + 1, active_refs) for _ in range(count)]
        std_out: list[Any] = []
        for _ in range(count):
            ok, val = _synth_unique_item(items_sch, root, rng, depth, active_refs, seen_keys)
            if not ok:
                break
            std_out.append(val)
        if min_i is not None and len(std_out) < min_i:
            raise ValueError(f"Cannot satisfy array minItems={min_i} with uniqueItems=True.")
        return std_out

    # Object
    props = schema.get("properties")
    prop_map = props if isinstance(props, Mapping) else {}
    pat_props = schema.get("patternProperties")
    pat_map = pat_props if isinstance(pat_props, Mapping) else {}
    req_list = [str(r) for r in schema.get("required", ())]
    keys_order: list[str] = list(dict.fromkeys([*req_list, *list(prop_map.keys())]))
    add_props = schema.get("additionalProperties", True)
    out: dict[str, Any] = {}
    for key in keys_order:
        matched_pats = [
            psch
            for pat, psch in pat_map.items()
            if isinstance(pat, str) and re.search(pat, key) is not None
        ]
        child_sch: Any
        if key in prop_map:
            if matched_pats:
                if prop_map[key] is False or any(p is False for p in matched_pats):
                    child_sch = False
                else:
                    child_sch = _merge_subschemas([prop_map[key], *matched_pats], root)
            else:
                child_sch = prop_map[key]
        elif matched_pats:
            if any(p is False for p in matched_pats):
                child_sch = False
            elif len(matched_pats) == 1:
                child_sch = matched_pats[0]
            else:
                child_sch = _merge_subschemas(matched_pats, root)
        elif add_props is False:
            raise ValueError(
                f"Required property {key!r} is forbidden by additionalProperties=False."
            )
        elif add_props is True or add_props is None:
            child_sch = {"type": "string"}
        else:
            child_sch = add_props
        out[key] = _synth_node(child_sch, root, rng, depth + 1, active_refs)
    raw_min_p = schema.get("minProperties")
    min_p = (
        max(0, int(raw_min_p))
        if isinstance(raw_min_p, int) and not isinstance(raw_min_p, bool)
        else 0
    )
    if len(out) < min_p:
        if add_props is False:
            raise ValueError(
                f"Cannot satisfy minProperties={min_p} with additionalProperties=False."
            )
        extra_sch: Any = {"type": "string"} if add_props is True or add_props is None else add_props
        extra_idx = 1
        while len(out) < min_p:
            extra_key = f"extra_{extra_idx}"
            extra_idx += 1
            if extra_key in out:
                continue
            out[extra_key] = _synth_node(extra_sch, root, rng, depth + 1, active_refs)
    return out


def synthesize_json_value(schema: Mapping[str, Any] | bool, *, seed: int = 0) -> Any:
    """Deterministically generate a valid JSON value satisfying `schema`."""
    rng = random.Random(seed)
    root = dict(schema) if isinstance(schema, Mapping) else {}
    return _synth_node(schema, root, rng, 0, frozenset())


def synthesize_cassette_from_schema(
    output_path: str | Path,
    schema: Mapping[str, Any] | str | Path,
    *,
    prompt: str = "Generate structured output",
    provider: str = "openai",
    model: str = "gpt-4o",
    mode: str = "response",
    seed: int = 0,
) -> Cassette:
    """Synthesize a replayable cassette matching a JSON Schema for response or tools."""
    loaded = load_json_schema(schema) if isinstance(schema, (str, Path)) else dict(schema)
    if not isinstance(loaded, dict):
        raise ValueError("Top-level schema must be a JSON Schema object dict.")

    norm_prov = provider.strip().lower()
    if norm_prov not in {"openai", "anthropic", "gemini"}:
        raise ValueError(
            f"Unsupported provider {provider!r}; expected openai, anthropic, or gemini."
        )
    norm_mode = mode.strip().lower()
    if norm_mode not in {"response", "tools"}:
        raise ValueError(f"Unsupported synthesis mode {mode!r}; expected 'response' or 'tools'.")

    builder = CassetteBuilder(Path(output_path))
    if norm_mode == "response":
        val = synthesize_json_value(loaded, seed=seed)
        issues = validate_json_schema(val, loaded)
        if issues:
            raise ValueError(f"Synthesized value failed schema check: {issues[0].message}")
        reply_json = json.dumps(val, indent=2, ensure_ascii=False)
        if norm_prov == "openai":
            extra = {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "synthesized", "schema": loaded},
                }
            }
            builder.add_openai_chat(
                prompt,
                reply=reply_json,
                model=model,
                extra_request_body=extra,
            )
        elif norm_prov == "gemini":
            builder.add_gemini_generate(
                prompt,
                reply=reply_json,
                model=model,
                extra_request_body={"generationConfig": {"responseSchema": loaded}},
            )
        else:
            builder.add_anthropic_message(prompt, reply=reply_json, model=model)
    else:
        tool_name = str(loaded.get("title") or loaded.get("name") or "execute_action")
        raw_params = loaded.get("parameters")
        param_schema = raw_params if isinstance(raw_params, dict) else loaded
        args = synthesize_json_value(param_schema, seed=seed)
        if not isinstance(args, dict):
            args = {"value": args}
        if norm_prov == "openai":
            openai_tool_def: dict[str, Any] = {
                "type": "function",
                "function": {"name": tool_name, "parameters": param_schema},
            }
            builder.add_openai_chat(
                prompt,
                reply="",
                model=model,
                tool_calls=[{"name": tool_name, "arguments": args}],
                extra_request_body={"tools": [openai_tool_def]},
            )
            builder.add_openai_chat("Tool complete", reply="Done.", model=model)
        elif norm_prov == "anthropic":
            anthropic_tool_def: dict[str, Any] = {"name": tool_name, "input_schema": param_schema}
            builder.add_anthropic_message(
                prompt,
                reply="",
                model=model,
                tool_calls=[{"name": tool_name, "arguments": args}],
                extra_request_body={"tools": [anthropic_tool_def]},
            )
            builder.add_anthropic_message("Tool complete", reply="Done.", model=model)
        else:
            gemini_tool_def: dict[str, Any] = {
                "functionDeclarations": [{"name": tool_name, "parameters": param_schema}]
            }
            builder.add_gemini_generate(
                prompt,
                reply="",
                model=model,
                tool_calls=[{"name": tool_name, "arguments": args}],
                extra_request_body={"tools": [gemini_tool_def]},
            )
            builder.add_gemini_generate("Tool complete", reply="Done.", model=model)

    cas = builder.build()
    cas.save()
    return cas


def run_synth_cli(
    schema_path: Path,
    *,
    output: Path,
    prompt: str = "Generate structured output",
    provider: str = "openai",
    model: str | None = None,
    mode: str = "response",
    seed: int = 0,
    as_json: bool = False,
) -> int:
    """Execute `rhinotape synth` CLI subcommand."""
    default_models = {
        "openai": "gpt-4o",
        "anthropic": "claude-sonnet-4",
        "gemini": "gemini-2.5-flash",
    }
    eff_model = model or default_models.get(provider.lower(), "gpt-4o")
    cas = synthesize_cassette_from_schema(
        output,
        schema_path,
        prompt=prompt,
        provider=provider,
        model=eff_model,
        mode=mode,
        seed=seed,
    )
    if as_json:
        print(json.dumps(cas.stats(), indent=2))
    else:
        print(f"Synthesized {len(cas.interactions)} interaction(s) ({mode}/{provider}) -> {output}")
    return 0

"""Deterministic JSON Schema value generator and synthetic cassette builder."""

from __future__ import annotations

import copy
import json
import math
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.jsonschema_validator import load_json_schema, validate_json_schema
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
    elif "properties" in schema or "required" in schema:
        chosen_type = "object"
    elif "items" in schema or "prefixItems" in schema:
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
        lo = -1000.0
        hi = 1000.0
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
            hi = min(hi, float(raw_max))
            has_max = True
        if "exclusiveMaximum" in schema:
            ex_hi = schema["exclusiveMaximum"]
            if ex_hi is True and has_max:
                hi = min(hi, float(raw_max) - step)  # type: ignore[arg-type]
            elif isinstance(ex_hi, (int, float)) and not isinstance(ex_hi, bool):
                hi = min(hi, float(ex_hi) - step)
        if hi < lo:
            hi = lo + (10.0 if is_int else 1.0)
        lo = max(lo, 1.0) if not has_min else lo
        mult = schema.get("multipleOf")
        if is_int:
            val_i = rng.randint(math.ceil(lo), math.floor(max(lo, hi)))
            if isinstance(mult, int) and not isinstance(mult, bool) and mult > 1:
                val_i = ((math.ceil(lo) + mult - 1) // mult) * mult
            return val_i
        if isinstance(mult, (int, float)) and not isinstance(mult, bool) and mult > 0:
            ticks = math.ceil(lo / float(mult))
            return round(ticks * float(mult), 8)
        val_f = round(rng.uniform(lo, min(hi, lo + 100.0)), 2)
        return val_f

    if chosen_type == "string":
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
        raw_min_l = schema.get("minLength")
        min_l = (
            int(raw_min_l) if isinstance(raw_min_l, int) and not isinstance(raw_min_l, bool) else 0
        )
        raw_max_l = schema.get("maxLength")
        max_l = (
            int(raw_max_l)
            if isinstance(raw_max_l, int) and not isinstance(raw_max_l, bool)
            else None
        )
        if len(s_val) < min_l:
            s_val = s_val + ("x" * (min_l - len(s_val)))
        if max_l is not None and len(s_val) > max_l:
            s_val = s_val[:max_l]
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
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, list):
            tail_sch = schema.get("items", False)
            eff_min = len(prefix_items) if min_i is None else min_i
            eff_max = max(len(prefix_items), eff_min) if max_i is None else max_i
            target_len = min(eff_max, max(eff_min, len(prefix_items)))
            arr_out: list[Any] = []
            for idx in range(target_len):
                if idx < len(prefix_items):
                    elem_sch = prefix_items[idx]
                elif tail_sch is False or tail_sch is None:
                    break
                else:
                    elem_sch = tail_sch
                arr_out.append(_synth_node(elem_sch, root, rng, depth + 1, active_refs))
            return arr_out

        eff_min_std = 1 if min_i is None else min_i
        eff_max_std = max(2, eff_min_std) if max_i is None else max_i
        count = min(eff_max_std, max(eff_min_std, 0 if max_i == 0 else 1))
        items_sch = schema.get("items", {"type": "string"})
        if isinstance(items_sch, list):
            tuple_len = min(eff_max_std, max(count, len(items_sch) if eff_min_std > 0 else 0))
            tail_add = schema.get("additionalItems", {"type": "string"})
            return [
                _synth_node(
                    items_sch[i]
                    if i < len(items_sch)
                    else ({"type": "string"} if tail_add is True else tail_add),
                    root,
                    rng,
                    depth + 1,
                    active_refs,
                )
                for i in range(tuple_len)
            ]
        return [_synth_node(items_sch, root, rng, depth + 1, active_refs) for _ in range(count)]

    # Object
    props = schema.get("properties")
    prop_map = props if isinstance(props, Mapping) else {}
    req_list = [str(r) for r in schema.get("required", ())]
    keys_order: list[str] = list(dict.fromkeys([*req_list, *list(prop_map.keys())]))
    out: dict[str, Any] = {}
    for key in keys_order:
        child_sch = prop_map.get(key, {"type": "string"})
        out[key] = _synth_node(child_sch, root, rng, depth + 1, active_refs)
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

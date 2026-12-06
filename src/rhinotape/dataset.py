"""Fine-tuning (SFT) & DPO preference dataset curation from recorded LLM cassettes."""

from __future__ import annotations

import fnmatch
import json
import os
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeError, TapeNotFoundError
from rhinotape.scrubbing import redact_body, redact_text, resolve_pii_patterns

__all__ = [
    "SUPPORTED_DATASET_FORMATS",
    "DatasetStats",
    "export_dataset_jsonl",
    "extract_dpo_pairs",
    "extract_sft_records",
]

SUPPORTED_DATASET_FORMATS: tuple[str, ...] = (
    "openai",
    "anthropic",
    "sharegpt",
    "alpaca",
    "dpo",
)
_SFT_FORMATS: frozenset[str] = frozenset({"openai", "anthropic", "sharegpt", "alpaca"})
_CASSETTE_STEM_SUFFIXES: tuple[str, ...] = (
    ".tape.json.gz.enc",
    ".tape.json.enc",
    ".tape.json.gz",
    ".tape.json",
    ".json.gz",
    ".json",
)


@dataclass(frozen=True)
class DatasetStats:
    """Extraction counts and filter statistics for a dataset curation run."""

    cassettes_scanned: int
    interactions_scanned: int
    records_emitted: int
    duplicates_skipped: int
    errors_skipped: int
    filtered_skipped: int

    def to_dict(self) -> dict[str, int]:
        return {
            "cassettes_scanned": self.cassettes_scanned,
            "interactions_scanned": self.interactions_scanned,
            "records_emitted": self.records_emitted,
            "duplicates_skipped": self.duplicates_skipped,
            "errors_skipped": self.errors_skipped,
            "filtered_skipped": self.filtered_skipped,
        }


def _load_cassettes_from_target(
    target: str | Path | Sequence[Cassette],
) -> list[tuple[str, Cassette]]:
    if isinstance(target, (str, Path)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            return [(path.name, Cassette.load(path))]
        files = iter_cassette_files(path)
        return [(f.relative_to(path).as_posix(), Cassette.load(f)) for f in files]
    if isinstance(target, Sequence):
        loaded: list[tuple[str, Cassette]] = []
        for idx, item in enumerate(target):
            if not isinstance(item, Cassette):
                raise TypeError(
                    f"Expected Sequence[Cassette], got element {type(item).__name__} at index {idx}"
                )
            loaded.append((item.path.as_posix(), item))
        return loaded
    raise TypeError(
        f"Expected file/directory path or Sequence[Cassette], got {type(target).__name__}"
    )


def _strip_cassette_stem(label: str) -> str:
    lower = label.lower()
    for suffix in _CASSETTE_STEM_SUFFIXES:
        if lower.endswith(suffix):
            return label[: -len(suffix)]
    p = Path(label)
    return (p.parent / p.stem).as_posix() if p.parent != Path(".") else p.stem


def _flatten_block_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            part = _flatten_block_text(item)
            if part:
                parts.append(part)
        return "\n".join(parts)
    if isinstance(value, dict):
        btype = value.get("type")
        if isinstance(value.get("text"), str):
            return str(value["text"])
        if btype == "tool_result":
            return _flatten_block_text(value.get("content"))
        if btype == "functionCall" or "functionCall" in value:
            fc = value.get("functionCall") if "functionCall" in value else value
            if isinstance(fc, dict):
                return json.dumps(
                    {"name": fc.get("name", ""), "arguments": fc.get("args", {})},
                    ensure_ascii=False,
                    sort_keys=True,
                )
        if btype == "functionResponse" or "functionResponse" in value:
            fr = value.get("functionResponse") if "functionResponse" in value else value
            if isinstance(fr, dict):
                return json.dumps(fr.get("response", {}), ensure_ascii=False, sort_keys=True)
        if "content" in value:
            return _flatten_block_text(value["content"])
        if isinstance(value.get("parts"), list):
            return _flatten_block_text(value["parts"])
    return ""


def _parse_json_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
        return {"raw": raw}
    return {}


def _normalize_openai_or_anthropic_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if "system" in body and body["system"] is not None:
        sys_text = _flatten_block_text(body["system"]).strip()
        if sys_text:
            normalized.append({"role": "system", "content": sys_text})

    for msg in body.get("messages") or ():
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        if role == "developer":
            role = "system"
        content = msg.get("content")
        raw_tcs = msg.get("tool_calls")

        # Anthropic list content with mixed text / tool_use / tool_result blocks
        if isinstance(content, list):
            text_parts: list[str] = []
            anth_tcs: list[dict[str, Any]] = []
            anth_results: list[dict[str, Any]] = []
            for block in content:
                if isinstance(block, str):
                    if block:
                        text_parts.append(block)
                elif isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "tool_use":
                        anth_tcs.append(
                            {
                                "id": str(block.get("id") or f"call_{len(anth_tcs)}"),
                                "type": "function",
                                "function": {
                                    "name": str(block.get("name", "")),
                                    "arguments": json.dumps(
                                        _parse_json_args(block.get("input")),
                                        ensure_ascii=False,
                                        sort_keys=True,
                                    ),
                                },
                            }
                        )
                    elif btype == "tool_result":
                        res_text = _flatten_block_text(block.get("content"))
                        anth_results.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(block.get("tool_use_id") or "call_0"),
                                "content": res_text,
                            }
                        )
                    else:
                        txt = _flatten_block_text(block)
                        if txt:
                            text_parts.append(txt)

            if role == "user" and anth_results:
                for tr in anth_results:
                    normalized.append(tr)
                if text_parts:
                    normalized.append({"role": "user", "content": "\n".join(text_parts)})
                continue

            entry: dict[str, Any] = {"role": role, "content": "\n".join(text_parts)}
            if anth_tcs:
                entry["tool_calls"] = anth_tcs
            if entry["content"] or anth_tcs:
                normalized.append(entry)
            continue

        entry = {
            "role": role,
            "content": "" if content is None else _flatten_block_text(content),
        }
        if role == "tool" and msg.get("tool_call_id") is not None:
            entry["tool_call_id"] = str(msg["tool_call_id"])
        if isinstance(raw_tcs, list) and raw_tcs:
            cleaned_tcs: list[dict[str, Any]] = []
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    continue
                raw_fn = tc.get("function")
                fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else tc
                raw_args = fn.get("arguments")
                args_str = (
                    raw_args
                    if isinstance(raw_args, str)
                    else json.dumps(_parse_json_args(raw_args), ensure_ascii=False, sort_keys=True)
                )
                cleaned_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": str(fn.get("name", "")), "arguments": args_str},
                    }
                )
            if cleaned_tcs:
                entry["tool_calls"] = cleaned_tcs
        if entry["content"] or entry.get("tool_calls") or role == "tool":
            normalized.append(entry)
    return normalized


def _extract_request_conversation(
    body: Any,
    *,
    include_tools: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Normalize LLM request payload across providers into (messages, tools)."""
    if isinstance(body, str):
        return ([{"role": "user", "content": body}] if body.strip() else []), None
    if not isinstance(body, dict):
        return [], None

    tools: list[dict[str, Any]] | None = None
    if include_tools and isinstance(body.get("tools"), list) and body["tools"]:
        tools = [t for t in body["tools"] if isinstance(t, dict)] or None

    if isinstance(body.get("messages"), list):
        return _normalize_openai_or_anthropic_messages(body), tools

    normalized: list[dict[str, Any]] = []
    if isinstance(body.get("instructions"), str) and body["instructions"].strip():
        normalized.append({"role": "system", "content": body["instructions"]})

    if "input" in body:
        inp = body["input"]
        if isinstance(inp, str) and inp:
            normalized.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, str):
                    normalized.append({"role": "user", "content": item})
                elif isinstance(item, dict):
                    if item.get("type") == "function_call_output":
                        normalized.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(item.get("call_id") or "call_0"),
                                "content": _flatten_block_text(item.get("output")),
                            }
                        )
                    else:
                        role = str(item.get("role", "user")).lower()
                        if role == "developer":
                            role = "system"
                        txt = _flatten_block_text(item.get("content"))
                        if txt:
                            normalized.append({"role": role, "content": txt})
        return normalized, tools

    if isinstance(body.get("contents"), list):
        sys_inst = body.get("systemInstruction") or body.get("system_instruction")
        if sys_inst is not None:
            sys_txt = _flatten_block_text(sys_inst).strip()
            if sys_txt:
                normalized.append({"role": "system", "content": sys_txt})
        for item in body["contents"]:
            if not isinstance(item, dict):
                continue
            raw_role = str(item.get("role", "user")).lower()
            role = "assistant" if raw_role == "model" else raw_role
            txt = _flatten_block_text(item.get("parts") or item.get("content"))
            if txt:
                normalized.append({"role": role, "content": txt})
        return normalized, tools

    if "system" in body and body["system"] is not None:
        sys_txt = _flatten_block_text(body["system"]).strip()
        if sys_txt:
            normalized.append({"role": "system", "content": sys_txt})
    for single_key in ("prompt", "message"):
        val = body.get(single_key)
        if isinstance(val, str) and val:
            normalized.append({"role": "user", "content": val})
            return normalized, tools

    return normalized, tools


def _redact_dataset_value(
    value: Any,
    compiled_pii: tuple[Any, ...],
) -> Any:
    if not compiled_pii:
        return value
    if isinstance(value, str):
        return redact_text(value, compiled_pii)
    return redact_body(value, redact_fields=(), redact_patterns=compiled_pii)


def _passes_interaction_filters(
    inter: Interaction,
    *,
    status_only_2xx: bool,
    min_output_tokens: int,
    norm_model_filter: str | None,
    norm_provider_filter: str | None,
) -> str | None:
    """Return None if kept, else `'error'` or `'filtered'` skip bucket."""
    if status_only_2xx and not (200 <= inter.response.status_code < 300):
        return "error"
    if norm_provider_filter is not None:
        if inter.llm.provider.lower() != norm_provider_filter:
            return "filtered"
    if norm_model_filter is not None:
        model_name = inter.llm.model or ""
        if not fnmatch.fnmatchcase(model_name.lower(), norm_model_filter):
            return "filtered"
    if min_output_tokens > 0 and inter.llm.usage.output_tokens < min_output_tokens:
        return "filtered"
    return None


def _format_assistant_text_fallback(text: str, tool_calls: Sequence[dict[str, Any]]) -> str:
    if text and not tool_calls:
        return text
    if tool_calls and not text:
        return json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)
    if text and tool_calls:
        return f"{text}\n\n{json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)}"
    return ""


def _as_anthropic_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return [b for b in content if isinstance(b, dict)]
    text = str(content) if content is not None else ""
    return [{"type": "text", "text": text}] if text else []


def _append_anthropic_turn(
    conv: list[dict[str, Any]],
    role: str,
    content: str | list[dict[str, Any]],
) -> None:
    if conv and conv[-1]["role"] == role:
        merged = _as_anthropic_blocks(conv[-1]["content"]) + _as_anthropic_blocks(content)
        conv[-1]["content"] = merged if merged else ""
    else:
        conv.append({"role": role, "content": content})


def _build_sft_record(
    fmt: str,
    prompt_msgs: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    reply_text: str,
    reply_tools: list[dict[str, Any]],
    *,
    include_tools: bool,
    include_system: bool,
) -> dict[str, Any] | None:
    if include_system and include_tools:
        filtered_msgs = prompt_msgs
    else:
        filtered_msgs = []
        for raw_m in prompt_msgs:
            if not include_system and raw_m.get("role") == "system":
                continue
            if not include_tools:
                if raw_m.get("role") == "tool":
                    continue
                m = {k: v for k, v in raw_m.items() if k != "tool_calls"}
                if raw_m.get("tool_calls") and not str(m.get("content", "")).strip():
                    continue
                filtered_msgs.append(m)
            else:
                filtered_msgs.append(raw_m)

    eff_tools = reply_tools if include_tools else []
    if not reply_text.strip() and not eff_tools:
        return None
    if not include_tools and not any(m.get("role") != "system" for m in filtered_msgs):
        return None

    if fmt == "openai":
        oai_assistant: dict[str, Any] = {"role": "assistant", "content": reply_text}
        if eff_tools:
            oai_assistant["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(
                            tc["arguments"], ensure_ascii=False, sort_keys=True
                        ),
                    },
                }
                for tc in eff_tools
            ]
        if include_tools:
            oai_msgs = [*filtered_msgs, oai_assistant]
        else:
            oai_msgs = []
            for m in [*filtered_msgs, oai_assistant]:
                if (
                    oai_msgs
                    and m.get("role") in {"user", "assistant"}
                    and oai_msgs[-1].get("role") == m.get("role")
                ):
                    prev_c = str(oai_msgs[-1].get("content", ""))
                    cur_c = str(m.get("content", ""))
                    oai_msgs[-1]["content"] = (
                        f"{prev_c}\n\n{cur_c}" if prev_c and cur_c else (prev_c or cur_c)
                    )
                else:
                    oai_msgs.append(m)
        out: dict[str, Any] = {"messages": oai_msgs}
        if include_tools and tools:
            out["tools"] = tools
        return out

    if fmt == "anthropic":
        sys_parts = [str(m.get("content", "")) for m in filtered_msgs if m.get("role") == "system"]
        conv: list[dict[str, Any]] = []
        for m in filtered_msgs:
            if m.get("role") == "system":
                continue
            m_role = m.get("role")
            text_val = str(m.get("content", ""))
            if m_role == "tool":
                _append_anthropic_turn(
                    conv,
                    "user",
                    [
                        {
                            "type": "tool_result",
                            "tool_use_id": str(m.get("tool_call_id") or "call_0"),
                            "content": text_val,
                        }
                    ],
                )
                continue

            role = "user" if m_role == "user" else "assistant"
            raw_tcs = m.get("tool_calls") if include_tools and role == "assistant" else None
            if isinstance(raw_tcs, list) and raw_tcs:
                hist_blocks: list[dict[str, Any]] = []
                if text_val:
                    hist_blocks.append({"type": "text", "text": text_val})
                for idx, tc in enumerate(t for t in raw_tcs if isinstance(t, dict)):
                    raw_fn = tc.get("function")
                    fn: dict[str, Any] = raw_fn if isinstance(raw_fn, dict) else tc
                    raw_args = fn.get("arguments") if "arguments" in fn else fn.get("input")
                    hist_blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "name": str(fn.get("name", "")),
                            "input": _parse_json_args(raw_args),
                        }
                    )
                if hist_blocks:
                    _append_anthropic_turn(conv, "assistant", hist_blocks)
                    continue

            _append_anthropic_turn(conv, role, text_val)

        if eff_tools:
            blocks: list[dict[str, Any]] = []
            if reply_text:
                blocks.append({"type": "text", "text": reply_text})
            for tc in eff_tools:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": _parse_json_args(tc["arguments"]),
                    }
                )
            _append_anthropic_turn(conv, "assistant", blocks)
        else:
            _append_anthropic_turn(conv, "assistant", reply_text)

        anth_rec: dict[str, Any] = {"messages": conv}
        joined_sys = "\n\n".join(p for p in sys_parts if p).strip()
        if include_system and joined_sys:
            anth_rec["system"] = joined_sys
        return anth_rec

    if fmt == "sharegpt":
        sg_role_map = {
            "system": "system",
            "user": "human",
            "assistant": "gpt",
            "tool": "observation",
        }
        convs: list[dict[str, str]] = []
        for m in filtered_msgs:
            role = sg_role_map.get(str(m.get("role", "user")), "human")
            val = str(m.get("content", ""))
            if val:
                if (
                    not include_tools
                    and convs
                    and convs[-1]["from"] == role
                    and role
                    in {
                        "human",
                        "gpt",
                    }
                ):
                    convs[-1]["value"] = f"{convs[-1]['value']}\n\n{val}"
                else:
                    convs.append({"from": role, "value": val})
            for tc in m.get("tool_calls") or ():
                convs.append(
                    {
                        "from": "function_call",
                        "value": json.dumps(
                            tc.get("function", tc), ensure_ascii=False, sort_keys=True
                        ),
                    }
                )
        if reply_text:
            if not include_tools and convs and convs[-1]["from"] == "gpt":
                convs[-1]["value"] = f"{convs[-1]['value']}\n\n{reply_text}"
            else:
                convs.append({"from": "gpt", "value": reply_text})
        for tc in eff_tools:
            convs.append(
                {
                    "from": "function_call",
                    "value": json.dumps(
                        {"name": tc["name"], "arguments": tc["arguments"]},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
        return {"conversations": convs}

    # fmt == "alpaca"
    sys_texts = [str(m.get("content", "")) for m in filtered_msgs if m.get("role") == "system"]
    non_sys = [
        str(m.get("content", ""))
        for m in filtered_msgs
        if m.get("role") != "system" and m.get("content")
    ]
    if include_system and sys_texts:
        instruction = "\n\n".join(sys_texts)
        inp_text = "\n\n".join(non_sys)
    else:
        instruction = non_sys[0] if non_sys else ""
        inp_text = "\n\n".join(non_sys[1:])
    output_text = _format_assistant_text_fallback(reply_text, eff_tools)
    return {"instruction": instruction, "input": inp_text, "output": output_text}


def _extract_prepared_interaction(
    inter: Interaction,
    compiled_pii: tuple[Any, ...],
    *,
    include_tools: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, str, list[dict[str, Any]]]:
    msgs, tools = _extract_request_conversation(inter.request.body, include_tools=include_tools)
    msgs = _redact_dataset_value(msgs, compiled_pii)
    if tools is not None:
        tools = _redact_dataset_value(tools, compiled_pii)
    reply_text = redact_text(inter.llm.text, compiled_pii) if compiled_pii else inter.llm.text
    reply_tools = (
        [
            {
                "id": tc.call_id or f"call_{idx}",
                "name": tc.name,
                "arguments": _redact_dataset_value(tc.arguments, compiled_pii),
            }
            for idx, tc in enumerate(inter.llm.tool_calls)
        ]
        if inter.llm.tool_calls
        else []
    )
    return msgs, tools, reply_text, reply_tools


def extract_sft_records(
    target: str | Path | Sequence[Cassette],
    *,
    fmt: str = "openai",
    status_only_2xx: bool = True,
    min_output_tokens: int = 0,
    model_filter: str | None = None,
    provider_filter: str | None = None,
    deduplicate: bool = True,
    redact_pii: bool | str | Iterable[str] = False,
    include_tools: bool = True,
    include_system: bool = True,
) -> tuple[list[dict[str, Any]], DatasetStats]:
    """Extract fine-tuning records (`openai`, `anthropic`, `sharegpt`, `alpaca`) from cassettes."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in _SFT_FORMATS:
        if norm_fmt == "dpo":
            raise ValueError("Use extract_dpo_pairs() for 'dpo' format preference pairs.")
        valid = ", ".join(sorted(_SFT_FORMATS))
        raise ValueError(f"Unsupported SFT dataset format {fmt!r}. Expected one of: {valid}")
    if isinstance(min_output_tokens, bool) or min_output_tokens < 0:
        raise ValueError(f"min_output_tokens must be >= 0, got {min_output_tokens!r}")

    cassettes = _load_cassettes_from_target(target)
    compiled_pii = resolve_pii_patterns(redact_pii)
    norm_model_filter = model_filter.strip().lower() if model_filter is not None else None
    norm_provider_filter = provider_filter.strip().lower() if provider_filter is not None else None

    records: list[dict[str, Any]] = []
    seen_records: set[str] = set()
    scanned_inter = 0
    dups = 0
    errs = 0
    filtered = 0

    for _, cassette in cassettes:
        for inter in cassette.interactions:
            scanned_inter += 1
            skip_reason = _passes_interaction_filters(
                inter,
                status_only_2xx=status_only_2xx,
                min_output_tokens=min_output_tokens,
                norm_model_filter=norm_model_filter,
                norm_provider_filter=norm_provider_filter,
            )
            if skip_reason == "error":
                errs += 1
                continue
            if skip_reason == "filtered":
                filtered += 1
                continue

            msgs, tools, reply_text, reply_tools = _extract_prepared_interaction(
                inter, compiled_pii, include_tools=include_tools
            )
            if not msgs:
                filtered += 1
                continue

            rec = _build_sft_record(
                norm_fmt,
                msgs,
                tools,
                reply_text,
                reply_tools,
                include_tools=include_tools,
                include_system=include_system,
            )
            if rec is None:
                filtered += 1
                continue

            if deduplicate:
                canon_rec = json.dumps(rec, sort_keys=True, ensure_ascii=False)
                if canon_rec in seen_records:
                    dups += 1
                    continue
                seen_records.add(canon_rec)

            records.append(rec)

    stats = DatasetStats(
        cassettes_scanned=len(cassettes),
        interactions_scanned=scanned_inter,
        records_emitted=len(records),
        duplicates_skipped=dups,
        errors_skipped=errs,
        filtered_skipped=filtered,
    )
    return records, stats


def extract_dpo_pairs(
    chosen: str | Path | Sequence[Cassette],
    rejected: str | Path | Sequence[Cassette],
    *,
    match_by: str = "prompt",
    deduplicate: bool = True,
    redact_pii: bool | str | Iterable[str] = False,
) -> tuple[list[dict[str, Any]], DatasetStats]:
    """Build DPO `(prompt, chosen, rejected)` preference pairs from baseline/candidate cassettes."""
    norm_match = match_by.strip().lower()
    if norm_match not in {"prompt", "stem"}:
        raise ValueError(f"Unsupported match_by {match_by!r}. Expected 'prompt' or 'stem'.")

    chosen_items = _load_cassettes_from_target(chosen)
    rejected_items = _load_cassettes_from_target(rejected)
    compiled_pii = resolve_pii_patterns(redact_pii)

    def _prompt_key(msgs: list[dict[str, Any]]) -> str:
        return json.dumps(msgs, sort_keys=True, ensure_ascii=False)

    rejected_by_key: dict[str, tuple[str, Interaction]] = {}
    scanned_inter = 0
    errs = 0
    filtered = 0

    for label, cas in rejected_items:
        stem = _strip_cassette_stem(label) if norm_match != "prompt" else ""
        for idx, inter in enumerate(cas.interactions):
            scanned_inter += 1
            if not (200 <= inter.response.status_code < 300):
                errs += 1
                continue
            msgs, _, reply_text, reply_tools = _extract_prepared_interaction(
                inter, compiled_pii, include_tools=False
            )
            reply_full = _format_assistant_text_fallback(reply_text, reply_tools)
            if not msgs or not reply_full.strip():
                filtered += 1
                continue
            key = _prompt_key(msgs) if norm_match == "prompt" else f"{stem}#{idx}"
            rejected_by_key[key] = (reply_full, inter)

    pairs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    dups = 0

    for label, cas in chosen_items:
        stem = _strip_cassette_stem(label) if norm_match != "prompt" else ""
        for idx, inter in enumerate(cas.interactions):
            scanned_inter += 1
            if not (200 <= inter.response.status_code < 300):
                errs += 1
                continue
            msgs, _, reply_text, reply_tools = _extract_prepared_interaction(
                inter, compiled_pii, include_tools=False
            )
            chosen_full = _format_assistant_text_fallback(reply_text, reply_tools)
            if not msgs or not chosen_full.strip():
                filtered += 1
                continue

            key = _prompt_key(msgs) if norm_match == "prompt" else f"{stem}#{idx}"
            match = rejected_by_key.get(key)
            if match is None:
                filtered += 1
                continue
            rejected_full, rej_inter = match
            if chosen_full == rejected_full:
                dups += 1
                continue

            rec: dict[str, Any] = {
                "prompt": msgs,
                "chosen": chosen_full,
                "rejected": rejected_full,
                "metadata": {
                    "chosen_provider": inter.llm.provider,
                    "chosen_model": inter.llm.model,
                    "rejected_provider": rej_inter.llm.provider,
                    "rejected_model": rej_inter.llm.model,
                },
            }
            if deduplicate:
                prompt_canon = key if norm_match == "prompt" else _prompt_key(msgs)
                dedup_key = (prompt_canon, chosen_full, rejected_full)
                if dedup_key in seen_pairs:
                    dups += 1
                    continue
                seen_pairs.add(dedup_key)
            pairs.append(rec)

    stats = DatasetStats(
        cassettes_scanned=len(chosen_items) + len(rejected_items),
        interactions_scanned=scanned_inter,
        records_emitted=len(pairs),
        duplicates_skipped=dups,
        errors_skipped=errs,
        filtered_skipped=filtered,
    )
    return pairs, stats


def export_dataset_jsonl(
    records: Sequence[dict[str, Any]],
    output: str | Path | None = None,
) -> str:
    """Serialize dataset records to JSONL and optionally write atomically to disk."""
    if not isinstance(records, Sequence):
        raise TapeError("records must be a sequence of dictionaries")
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    rendered = ("\n".join(lines) + "\n") if lines else ""
    if output is not None:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=out_path.parent,
                prefix=f".{out_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(rendered.encode("utf-8"))
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, out_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
    return rendered

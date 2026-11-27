"""Context-window pressure, prompt composition, growth, and truncation inspector."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.parsers import split_sse_chunks
from rhinotape.pricing import _matches_model_prefix, _normalize_model_key

__all__ = [
    "MODEL_CONTEXT_WINDOWS",
    "ContextWindowReport",
    "TurnContextBreakdown",
    "inspect_context_window",
    "render_context_markdown",
    "render_context_text",
    "resolve_context_window",
]

MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # OpenAI
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 1_047_576,
    "gpt-4.1-nano": 1_047_576,
    "o3": 200_000,
    "o3-mini": 200_000,
    "o4-mini": 200_000,
    # Anthropic
    "claude-3-5-sonnet": 200_000,
    "claude-3-5-haiku": 200_000,
    "claude-3-7-sonnet": 200_000,
    "claude-sonnet-4": 200_000,
    "claude-opus-4": 200_000,
    "claude-haiku-4": 200_000,
    # Google Gemini
    "gemini-2.0-flash": 1_048_576,
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.5-flash-lite": 1_048_576,
    "gemini-2.5-pro": 1_048_576,
    # DeepSeek
    "deepseek-chat": 64_000,
    "deepseek-reasoner": 64_000,
    # Mistral
    "mistral-large": 128_000,
    "mistral-small": 128_000,
    "codestral": 256_000,
    "ministral-8b": 128_000,
    "ministral-3b": 128_000,
    # Cohere
    "command-a": 256_000,
    "command-r-plus": 128_000,
    "command-r": 128_000,
    # xAI Grok
    "grok-3": 131_072,
    "grok-3-mini": 131_072,
    "grok-2": 131_072,
    # Perplexity
    "sonar": 128_000,
    "sonar-pro": 200_000,
    "sonar-reasoning": 128_000,
    "sonar-reasoning-pro": 128_000,
    # Amazon Bedrock Nova
    "nova-pro": 300_000,
    "nova-lite": 300_000,
    "nova-micro": 128_000,
}

_TRUNCATION_FINISH_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "max_output_tokens",
        "model_context_window_exceeded",
        "incomplete",
    }
)


@dataclass(frozen=True)
class TurnContextBreakdown:
    """Context-window accounting for a single recorded LLM interaction."""

    index: int
    provider: str
    model: str | None
    context_window: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    utilization: float
    system_tokens: int
    tool_schema_tokens: int
    history_tokens: int
    user_tokens: int
    input_delta_tokens: int
    finish_reason: str | None
    truncated: bool
    tokens_estimated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "provider": self.provider,
            "model": self.model,
            "context_window": self.context_window,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "utilization": round(self.utilization, 6),
            "system_tokens": self.system_tokens,
            "tool_schema_tokens": self.tool_schema_tokens,
            "history_tokens": self.history_tokens,
            "user_tokens": self.user_tokens,
            "input_delta_tokens": self.input_delta_tokens,
            "finish_reason": self.finish_reason,
            "truncated": self.truncated,
            "tokens_estimated": self.tokens_estimated,
        }


@dataclass(frozen=True)
class ContextWindowReport:
    """Aggregate context-window utilization, composition, and truncation report."""

    target: str
    total_turns: int
    peak_input_tokens: int
    peak_total_tokens: int
    peak_utilization: float
    peak_turn_index: int | None
    truncated_turns: tuple[int, ...]
    warnings: tuple[str, ...]
    turns: tuple[TurnContextBreakdown, ...]

    @property
    def has_truncation(self) -> bool:
        return bool(self.truncated_turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_turns": self.total_turns,
            "peak_input_tokens": self.peak_input_tokens,
            "peak_total_tokens": self.peak_total_tokens,
            "peak_utilization": round(self.peak_utilization, 6),
            "peak_turn_index": self.peak_turn_index,
            "truncated_turns": list(self.truncated_turns),
            "warnings": list(self.warnings),
            "turns": [turn.to_dict() for turn in self.turns],
        }


def resolve_context_window(
    model: str | None,
    *,
    custom_limits: Mapping[str, int] | None = None,
    default_limit: int = 128_000,
) -> int:
    """Resolve model context-window token capacity via exact or boundary-safe prefix match."""
    if default_limit <= 0:
        raise ValueError("default_limit must be > 0")
    if custom_limits:
        table = dict(MODEL_CONTEXT_WINDOWS)
        for key, value in custom_limits.items():
            if int(value) <= 0:
                raise ValueError(f"Custom context limit for {key!r} must be > 0")
            table[str(key).lower().strip()] = int(value)
    else:
        table = MODEL_CONTEXT_WINDOWS

    if not model:
        return default_limit
    raw_norm, norm = _normalize_model_key(model)
    for candidate in (raw_norm, norm):
        if candidate in table:
            return table[candidate]
        matches = [key for key in table if _matches_model_prefix(candidate, key)]
        if matches:
            return table[max(matches, key=len)]
    return default_limit


def _text_char_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return len(value)
    if isinstance(value, (list, tuple)):
        return sum(_text_char_len(item) for item in value)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return len(value["text"])
        if "content" in value:
            return _text_char_len(value["content"])
        if "parts" in value:
            return _text_char_len(value["parts"])
        return len(json.dumps(value, ensure_ascii=False))
    return len(str(value))


def _extract_segment_chars(body: Any) -> tuple[int, int, int, int]:
    """Return `(system_chars, tool_schema_chars, history_chars, user_chars)`."""
    if not isinstance(body, dict):
        return (0, 0, 0, len(body) if isinstance(body, str) else 0)

    sys_chars = 0
    if "instructions" in body:
        sys_chars += _text_char_len(body["instructions"])
    if "system" in body:
        sys_chars += _text_char_len(body["system"])
    for key in ("systemInstruction", "system_instruction"):
        if key in body:
            sys_chars += _text_char_len(body[key])

    tool_chars = 0
    for key in ("tools", "functions"):
        if body.get(key):
            tool_chars += len(json.dumps(body[key], ensure_ascii=False))

    msg_seq: list[dict[str, Any]] = []
    raw_msgs = body.get("messages")
    if isinstance(raw_msgs, list):
        for item in raw_msgs:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).lower().strip()
            if role in {"system", "developer"}:
                sys_chars += _text_char_len(item.get("content"))
            else:
                msg_seq.append(item)
    elif isinstance(body.get("contents"), list):
        for item in body["contents"]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).lower().strip()
            if role == "system":
                sys_chars += _text_char_len(item.get("parts") or item.get("content"))
            else:
                msg_seq.append(item)
    elif isinstance(body.get("input"), list):
        for item in body["input"]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).lower().strip()
            if role in {"system", "developer"}:
                sys_chars += _text_char_len(item.get("content"))
            else:
                msg_seq.append(item)

    hist_chars = 0
    user_chars = 0
    if msg_seq:
        last_user_idx = -1
        for idx, msg in enumerate(msg_seq):
            role = str(msg.get("role", "")).lower().strip()
            if role in {"user", ""}:
                last_user_idx = idx
        if last_user_idx == -1:
            last_user_idx = len(msg_seq) - 1
        for idx, msg in enumerate(msg_seq):
            clen = _text_char_len(msg.get("parts") if "parts" in msg else msg.get("content"))
            if clen == 0 and "tool_calls" in msg:
                clen = _text_char_len(msg["tool_calls"])
            if idx < last_user_idx:
                hist_chars += clen
            elif idx == last_user_idx:
                user_chars += clen
            else:
                hist_chars += clen
    else:
        for key in ("prompt", "input"):
            val = body.get(key)
            if isinstance(val, str):
                user_chars += len(val)
                break

    if isinstance(body.get("chat_history"), list):
        hist_chars += _text_char_len(body["chat_history"])
    if isinstance(body.get("message"), str) and user_chars == 0:
        user_chars += len(body["message"])

    return (sys_chars, tool_chars, hist_chars, user_chars)


def _extract_finish_reason_from_obj(obj: Any) -> str | None:
    if not isinstance(obj, dict):
        return None
    choices = obj.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict) and first.get("finish_reason"):
            return str(first["finish_reason"])
    if obj.get("stop_reason"):
        return str(obj["stop_reason"])
    delta = obj.get("delta")
    if isinstance(delta, dict) and delta.get("stop_reason"):
        return str(delta["stop_reason"])
    if obj.get("stopReason"):
        return str(obj["stopReason"])
    cands = obj.get("candidates")
    if isinstance(cands, list) and cands:
        first = cands[0]
        if isinstance(first, dict) and first.get("finishReason"):
            return str(first["finishReason"])
    inc = obj.get("incomplete_details")
    if isinstance(inc, dict) and inc.get("reason"):
        return str(inc["reason"])
    resp_sub = obj.get("response")
    if isinstance(resp_sub, dict):
        sub_reason = _extract_finish_reason_from_obj(resp_sub)
        if sub_reason is not None:
            return sub_reason
    if obj.get("status") == "incomplete":
        return "incomplete"
    if obj.get("finish_reason"):
        return str(obj["finish_reason"])
    return None


def _extract_finish_reason(interaction: Interaction) -> str | None:
    reason = _extract_finish_reason_from_obj(interaction.response.body)
    if reason is not None:
        return reason
    chunks = interaction.response.stream_chunks
    if not chunks:
        return None
    last_reason: str | None = None
    joined = "".join(chunks)
    for piece in split_sse_chunks(joined) or list(chunks):
        for raw_line in piece.splitlines():
            line = raw_line.strip()
            if line.lower().startswith("data:"):
                line = line[5:].strip()
            if not line or line == "[DONE]" or not line.startswith("{"):
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            found = _extract_finish_reason_from_obj(parsed)
            if found is not None:
                last_reason = found
    return last_reason


def _allocate_segment_tokens(
    total: int,
    weights: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    if total <= 0:
        return (0, 0, 0, 0)
    weight_sum = sum(weights)
    if weight_sum <= 0:
        return (0, 0, 0, total)
    exact = [(total * w) / weight_sum for w in weights]
    floored = [math.floor(x) for x in exact]
    remainder = total - sum(floored)
    if remainder > 0:
        order = sorted(range(4), key=lambda idx: exact[idx] - floored[idx], reverse=True)
        for idx in order[:remainder]:
            floored[idx] += 1
    return (floored[0], floored[1], floored[2], floored[3])


def _load_target_interactions(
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


def inspect_context_window(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    warn_utilization: float = 0.85,
    custom_limits: Mapping[str, int] | None = None,
    default_limit: int = 128_000,
    encryption_key: str | None = None,
) -> ContextWindowReport:
    """Analyze per-turn context-window utilization, prompt composition, and truncation."""
    if not (0.0 < warn_utilization <= 1.0):
        raise ValueError("warn_utilization must be in (0.0, 1.0].")
    label, interactions = _load_target_interactions(target, encryption_key=encryption_key)

    turns: list[TurnContextBreakdown] = []
    warnings: list[str] = []
    truncated_turns: list[int] = []
    prev_input = 0

    for idx, interaction in enumerate(interactions):
        model = interaction.llm.model
        ctx_win = resolve_context_window(
            model,
            custom_limits=custom_limits,
            default_limit=default_limit,
        )
        weights = _extract_segment_chars(interaction.request.body)
        char_total = sum(weights)

        usage = interaction.llm.usage
        if usage.input_tokens > 0:
            input_tokens = usage.input_tokens
            estimated = False
        else:
            input_tokens = max(1, (char_total + 3) // 4) if char_total > 0 else 0
            estimated = char_total > 0

        if usage.output_tokens > 0:
            output_tokens = usage.output_tokens
        elif interaction.llm.text:
            output_tokens = max(1, (len(interaction.llm.text) + 3) // 4)
        else:
            output_tokens = 0

        total_tokens = input_tokens + output_tokens
        sys_tok, tool_tok, hist_tok, usr_tok = _allocate_segment_tokens(input_tokens, weights)
        utilization = round(total_tokens / ctx_win, 6)
        delta_in = input_tokens - prev_input if idx > 0 else 0
        prev_input = input_tokens

        finish_reason = _extract_finish_reason(interaction)
        truncated = bool(
            finish_reason and finish_reason.lower().strip() in _TRUNCATION_FINISH_REASONS
        )
        if truncated:
            truncated_turns.append(idx)
            warnings.append(
                f"Turn {idx}: output truncated due to limit (finish_reason={finish_reason!r})."
            )
        if utilization >= warn_utilization:
            warnings.append(
                f"Turn {idx}: high context utilization ({utilization:.1%} of {ctx_win} tokens)."
            )
        if input_tokens > 0 and (tool_tok / input_tokens) > 0.35:
            warnings.append(
                f"Turn {idx}: tool schemas consume {tool_tok / input_tokens:.1%} of input context."
            )

        turns.append(
            TurnContextBreakdown(
                index=idx,
                provider=interaction.llm.provider,
                model=model,
                context_window=ctx_win,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                utilization=utilization,
                system_tokens=sys_tok,
                tool_schema_tokens=tool_tok,
                history_tokens=hist_tok,
                user_tokens=usr_tok,
                input_delta_tokens=delta_in,
                finish_reason=finish_reason,
                truncated=truncated,
                tokens_estimated=estimated,
            )
        )

    if len(turns) >= 3:
        first_in = max(1, turns[0].input_tokens)
        last_in = turns[-1].input_tokens
        if last_in >= first_in * 3 and turns[-1].history_tokens > 0:
            warnings.append(
                f"Context growth {last_in / first_in:.1f}x across {len(turns)} turns "
                "without compaction."
            )

    peak_input = max((t.input_tokens for t in turns), default=0)
    peak_total = max((t.total_tokens for t in turns), default=0)
    peak_turn = max(turns, key=lambda t: t.utilization, default=None)
    peak_util = peak_turn.utilization if peak_turn is not None else 0.0
    peak_idx = peak_turn.index if peak_turn is not None else None

    return ContextWindowReport(
        target=label,
        total_turns=len(turns),
        peak_input_tokens=peak_input,
        peak_total_tokens=peak_total,
        peak_utilization=peak_util,
        peak_turn_index=peak_idx,
        truncated_turns=tuple(truncated_turns),
        warnings=tuple(warnings),
        turns=tuple(turns),
    )


def render_context_text(report: ContextWindowReport) -> str:
    """Render concise plain-text context-window inspection report."""
    lines = [
        f"Context Window Inspection: {report.target}",
        f"Turns: {report.total_turns} | Peak Input: {report.peak_input_tokens} | "
        f"Peak Total: {report.peak_total_tokens} | Peak Utilization: {report.peak_utilization:.1%}",
        f"Truncated Turns: {list(report.truncated_turns) if report.truncated_turns else 'none'}",
    ]
    for turn in report.turns:
        trunc_flag = f" [TRUNCATED:{turn.finish_reason}]" if turn.truncated else ""
        lines.append(
            f"  #{turn.index} ({turn.model or 'unknown'}/{turn.context_window}): "
            f"in={turn.input_tokens} (sys={turn.system_tokens}, tools={turn.tool_schema_tokens}, "
            f"hist={turn.history_tokens}, user={turn.user_tokens}), "
            f"out={turn.output_tokens}, util={turn.utilization:.1%}{trunc_flag}"
        )
    if report.warnings:
        lines.append("Warnings:")
        for warning in report.warnings:
            lines.append(f"  - {warning}")
    return "\n".join(lines) + "\n"


def render_context_markdown(report: ContextWindowReport) -> str:
    """Render GitHub-Flavored Markdown context-window inspection report."""
    lines = [
        f"## Context Window Inspection: `{report.target}`",
        "",
        f"- **Turns:** {report.total_turns}",
        f"- **Peak Input Tokens:** {report.peak_input_tokens}",
        f"- **Peak Total Tokens:** {report.peak_total_tokens}",
        f"- **Peak Utilization:** {report.peak_utilization:.1%}",
        f"- **Truncated Turns:** "
        f"{list(report.truncated_turns) if report.truncated_turns else 'None'}",
        "",
        "| Turn | Model | Window | Input | Sys | Tools | History | User | Out | Util | Finish |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for t in report.turns:
        lines.append(
            f"| {t.index} | {t.model or '-'} | {t.context_window} | {t.input_tokens} | "
            f"{t.system_tokens} | {t.tool_schema_tokens} | {t.history_tokens} | {t.user_tokens} | "
            f"{t.output_tokens} | {t.utilization:.1%} | {t.finish_reason or '-'} |"
        )
    if report.warnings:
        lines.extend(["", "### Warnings", ""])
        for warning in report.warnings:
            lines.append(f"- {warning}")
    return "\n".join(lines) + "\n"


def run_context_cli(
    target: Path,
    *,
    warn_utilization: float = 0.85,
    max_utilization: float | None = None,
    fail_on_truncated: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape context` CLI subcommand."""
    report = inspect_context_window(
        target,
        warn_utilization=warn_utilization,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_context_markdown(report)
    else:
        rendered = render_context_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if fail_on_truncated and report.has_truncation:
        return 1
    if max_utilization is not None and report.peak_utilization > max_utilization:
        return 1
    return 0

"""Human-readable golden Markdown snapshot testing for LLM cassettes and sessions."""

from __future__ import annotations

import difflib
import json
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, TapeAssertionError

if TYPE_CHECKING:
    from rhinotape.session import TapeSession

__all__ = [
    "SNAPSHOT_UPDATE_ENV",
    "SnapshotMismatchError",
    "assert_matches_snapshot",
    "render_golden_snapshot",
]

SNAPSHOT_UPDATE_ENV = "RHINOTAPE_UPDATE_SNAPSHOTS"


class SnapshotMismatchError(TapeAssertionError):
    """Raised when recorded LLM output differs from its golden snapshot file."""

    def __init__(self, message: str, *, snapshot_path: Path, diff: str) -> None:
        super().__init__(message)
        self.snapshot_path = snapshot_path
        self.diff = diff


def _render_block_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        parts: list[str] = []
        for blk in val:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, Mapping):
                if isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
                else:
                    parts.append(json.dumps(blk, sort_keys=True, ensure_ascii=False, default=str))
            else:
                parts.append(str(blk))
        return "\n".join(parts)
    if isinstance(val, Mapping):
        return json.dumps(val, sort_keys=True, ensure_ascii=False, default=str)
    return str(val or "")


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content.encode("utf-8"))
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _render_prompt_section(inter: Interaction) -> list[str]:
    body = inter.request.body
    lines: list[str] = []
    if not isinstance(body, Mapping):
        if body is not None:
            lines.append(str(body))
        return lines

    for sys_key in ("system", "systemInstruction", "system_instruction", "instructions"):
        if sys_key in body and body[sys_key] is not None:
            raw_sys = body[sys_key]
            st = (
                raw_sys.strip() if isinstance(raw_sys, str) else _render_block_text(raw_sys).strip()
            )
            if st:
                lines.append(f"- **system**: {st}")

    for msg_key in ("messages", "input", "contents"):
        seq = body.get(msg_key)
        if not seq:
            continue
        if isinstance(seq, str):
            lines.append(f"- **input**: {seq}")
            continue
        if not isinstance(seq, Sequence) or isinstance(seq, (bytes, bytearray)):
            continue
        for msg in seq:
            if isinstance(msg, Mapping):
                raw_role = msg.get("role")
                role = (
                    raw_role
                    if isinstance(raw_role, str) and raw_role
                    else str(raw_role or msg.get("type") or "message")
                )
                if "content" in msg:
                    raw_c = msg["content"]
                    txt = (
                        raw_c.strip()
                        if isinstance(raw_c, str)
                        else _render_block_text(raw_c).strip()
                    )
                elif "parts" in msg:
                    txt = _render_block_text(msg["parts"]).strip()
                else:
                    txt = _render_block_text(msg.get("output")).strip()
                lines.append(f"- **{role}**: {txt}")
            else:
                lines.append(f"- {msg}")
    return lines


def _extract_interactions(source: Cassette | TapeSession) -> list[Interaction]:
    if isinstance(source, Cassette):
        return list(source.interactions)
    return list(source.interactions)


def render_golden_snapshot(
    source: Cassette | TapeSession,
    *,
    include_usage: bool = False,
    include_thinking: bool = True,
) -> str:
    """Render deterministic golden Markdown snapshot for a Cassette or TapeSession."""
    interactions = _extract_interactions(source)
    lines: list[str] = [
        "# Golden LLM Snapshot",
        f"- **Turns**: {len(interactions)}",
    ]

    for idx, inter in enumerate(interactions):
        lines.append("")
        lines.append(
            f"## Turn {idx} ({inter.llm.provider}/{inter.llm.model or '-'} "
            f"-> HTTP {inter.response.status_code})"
        )
        prompt_lines = _render_prompt_section(inter)
        if prompt_lines:
            lines.append("### Prompt")
            lines.extend(prompt_lines)
        if include_thinking and inter.llm.thinking.strip():
            lines.append("### Thinking")
            lines.append(inter.llm.thinking.strip())
        if inter.llm.tool_calls:
            lines.append("### Tool Calls")
            for tc in inter.llm.tool_calls:
                args_s = json.dumps(tc.arguments, sort_keys=True, ensure_ascii=False, default=str)
                lines.append(f"- `{tc.name}`({args_s})")
        lines.append("### Response")
        lines.append(inter.llm.text.strip() if inter.llm.text.strip() else "<empty>")
        if include_usage:
            u = inter.llm.usage
            lines.append(
                f"### Usage\n- in={u.input_tokens} cached={u.cached_input_tokens} "
                f"out={u.output_tokens} cost=${inter.llm.estimated_cost_usd:.6f}"
            )

    return "\n".join(lines) + "\n"


def _env_requests_update() -> bool:
    raw = os.environ.get(SNAPSHOT_UPDATE_ENV, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def assert_matches_snapshot(
    source: Cassette | TapeSession,
    snapshot_path: str | Path,
    *,
    update: bool | None = None,
    include_usage: bool = False,
    include_thinking: bool = True,
) -> Path:
    """Assert `source` matches `snapshot_path`, updating it when `update` or env var is enabled."""
    target = Path(snapshot_path)
    actual = render_golden_snapshot(
        source,
        include_usage=include_usage,
        include_thinking=include_thinking,
    )
    should_update = _env_requests_update() if update is None else bool(update)
    if should_update:
        _atomic_write_text(target, actual)
        return target

    if not target.exists():
        raise SnapshotMismatchError(
            f"Golden snapshot not found at {target}. Re-run with {SNAPSHOT_UPDATE_ENV}=1.",
            snapshot_path=target,
            diff="",
        )

    expected = target.read_text(encoding="utf-8")
    if expected != actual:
        diff_lines = list(
            difflib.unified_diff(
                expected.splitlines(),
                actual.splitlines(),
                fromfile=f"snapshot/{target.name}",
                tofile="actual",
                lineterm="",
            )
        )
        diff_text = "\n".join(diff_lines)
        raise SnapshotMismatchError(
            f"Golden snapshot mismatch for {target}:\n{diff_text}",
            snapshot_path=target,
            diff=diff_text,
        )
    return target


def run_snapshot_cli(
    action: str,
    cassette_path: Path,
    *,
    snapshot_path: Path,
    include_usage: bool = False,
    no_thinking: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape snapshot update|check` CLI subcommands."""
    cas = Cassette.load(cassette_path, encryption_key=encryption_key)
    if action == "update":
        out_p = assert_matches_snapshot(
            cas,
            snapshot_path,
            update=True,
            include_usage=include_usage,
            include_thinking=not no_thinking,
        )
        print(f"Updated golden snapshot -> {out_p}")
        return 0
    if action == "check":
        try:
            assert_matches_snapshot(
                cas,
                snapshot_path,
                update=False,
                include_usage=include_usage,
                include_thinking=not no_thinking,
            )
        except SnapshotMismatchError as exc:
            print(exc.diff or str(exc), file=sys.stderr)
            return 1
        print(f"Snapshot matched OK: {snapshot_path}")
        return 0
    raise ValueError(f"Unknown snapshot action: {action!r}")

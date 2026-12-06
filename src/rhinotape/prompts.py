"""System prompt inventory, dynamic-slot deduplication, and template drift catalog."""

from __future__ import annotations

import difflib
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.matchers import normalize_dynamic_prompt
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.sqlite_store import SQLiteCassetteStore

__all__ = [
    "PromptCatalogReport",
    "PromptTemplateEntry",
    "catalog_prompts",
    "diff_prompt_templates",
    "render_prompts_markdown",
    "render_prompts_text",
]

_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


@dataclass(frozen=True)
class PromptTemplateEntry:
    """Unique normalized system/developer prompt template observed across interactions."""

    prompt_id: str
    raw_preview: str
    normalized_text: str
    char_length: int
    estimated_tokens: int
    occurrences: int
    cassettes: tuple[str, ...]
    models: tuple[str, ...]
    total_cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "raw_preview": self.raw_preview,
            "normalized_text": self.normalized_text,
            "char_length": self.char_length,
            "estimated_tokens": self.estimated_tokens,
            "occurrences": self.occurrences,
            "cassettes": list(self.cassettes),
            "models": list(self.models),
            "total_cost_usd": round(self.total_cost_usd, 8),
        }


@dataclass(frozen=True)
class PromptCatalogReport:
    """Inventory of normalized system prompt templates across a cassette corpus."""

    target: str
    total_cassettes: int
    unique_prompts: int
    entries: tuple[PromptTemplateEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_cassettes": self.total_cassettes,
            "unique_prompts": self.unique_prompts,
            "entries": [e.to_dict() for e in self.entries],
        }


def _flatten_prompt_value(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        parts: list[str] = []
        for blk in val:
            if isinstance(blk, str) and blk.strip():
                parts.append(blk.strip())
            elif isinstance(blk, Mapping):
                if isinstance(blk.get("text"), str) and blk["text"].strip():
                    parts.append(blk["text"].strip())
                elif "parts" in blk:
                    sub = _flatten_prompt_value(blk["parts"])
                    if sub:
                        parts.append(sub)
        return "\n".join(parts)
    if isinstance(val, Mapping):
        raw_t = val.get("text")
        if isinstance(raw_t, str):
            return raw_t.strip()
        if "parts" in val:
            return _flatten_prompt_value(val["parts"])
    return ""


def _extract_system_prompts(inter: Interaction) -> list[str]:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return []
    out: list[str] = []

    for top_key in ("system", "systemInstruction", "system_instruction", "instructions"):
        if top_key in body and body[top_key] is not None:
            txt = _flatten_prompt_value(body[top_key])
            if txt:
                out.append(txt)

    for seq_key in ("messages", "input"):
        seq = body.get(seq_key)
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
            continue
        for msg in seq:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").lower()
            if role in {"system", "developer"}:
                txt = _flatten_prompt_value(msg.get("content"))
                if txt:
                    out.append(txt)

    return out


def _collect_cassettes(
    target: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[tuple[str, Cassette]]]:
    if isinstance(target, Cassette):
        return str(target.path), [(target.path.name, target)]

    target_path = Path(target)
    if not target_path.exists():
        raise TapeNotFoundError(f"Prompt catalog target not found: {target_path}")

    items: list[tuple[str, Cassette]] = []
    if target_path.is_file() and target_path.suffix.lower() in _SQLITE_SUFFIXES:
        with SQLiteCassetteStore(target_path, encryption_key=encryption_key) as store:
            for key in store.list_keys():
                items.append((key, store.load(key)))
    elif target_path.is_file():
        cas = Cassette.load(target_path, encryption_key=encryption_key)
        items.append((target_path.name, cas))
    else:
        root = target_path.resolve()
        for fpath in iter_cassette_files(target_path):
            cas = Cassette.load(fpath, encryption_key=encryption_key)
            items.append((fpath.resolve().relative_to(root).as_posix(), cas))
    return str(target_path), items


def catalog_prompts(
    target: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> PromptCatalogReport:
    """Extract and deduplicate system/developer prompts across a cassette corpus."""
    label, pairs = _collect_cassettes(target, encryption_key=encryption_key)

    grouped_norm: dict[str, str] = {}
    grouped_preview: dict[str, str] = {}
    grouped_occ: dict[str, int] = defaultdict(int)
    grouped_cas: dict[str, set[str]] = defaultdict(set)
    grouped_models: dict[str, set[str]] = defaultdict(set)
    grouped_cost: dict[str, float] = defaultdict(float)
    raw_memo: dict[str, tuple[str, str, str]] = {}

    for cas_name, cas in pairs:
        for inter in cas.interactions:
            sys_texts = _extract_system_prompts(inter)
            if not sys_texts:
                continue
            raw_cost = inter.llm.estimated_cost_usd
            cost = raw_cost if (math.isfinite(raw_cost) and raw_cost >= 0.0) else 0.0
            model_name = inter.llm.model or "unknown"
            for raw_txt in sys_texts:
                cached = raw_memo.get(raw_txt)
                if cached is None:
                    norm_txt = normalize_dynamic_prompt(raw_txt).strip()
                    pid = hashlib.sha256(norm_txt.encode("utf-8")).hexdigest()[:12]
                    compact = " ".join(raw_txt.split())
                    preview = compact if len(compact) <= 80 else compact[:77] + "..."
                    cached = (pid, norm_txt, preview)
                    raw_memo[raw_txt] = cached
                pid, norm_txt, preview = cached
                if pid not in grouped_norm:
                    grouped_norm[pid] = norm_txt
                    grouped_preview[pid] = preview
                grouped_occ[pid] += 1
                grouped_cas[pid].add(cas_name)
                grouped_models[pid].add(model_name)
                grouped_cost[pid] += cost

    entries: list[PromptTemplateEntry] = []
    for pid, norm_txt in grouped_norm.items():
        char_len = len(norm_txt)
        est_tok = max(1, math.ceil(char_len / 4)) if char_len > 0 else 0
        entries.append(
            PromptTemplateEntry(
                prompt_id=pid,
                raw_preview=grouped_preview[pid],
                normalized_text=norm_txt,
                char_length=char_len,
                estimated_tokens=est_tok,
                occurrences=grouped_occ[pid],
                cassettes=tuple(sorted(grouped_cas[pid])),
                models=tuple(sorted(grouped_models[pid])),
                total_cost_usd=round(grouped_cost[pid], 8),
            )
        )

    entries.sort(key=lambda e: (-e.occurrences, e.prompt_id))
    return PromptCatalogReport(
        target=label,
        total_cassettes=len(pairs),
        unique_prompts=len(entries),
        entries=tuple(entries),
    )


def diff_prompt_templates(a: PromptTemplateEntry, b: PromptTemplateEntry) -> str:
    """Return a unified line diff between two cataloged system prompt templates."""
    lines = difflib.unified_diff(
        a.normalized_text.splitlines(),
        b.normalized_text.splitlines(),
        fromfile=f"prompt:{a.prompt_id}",
        tofile=f"prompt:{b.prompt_id}",
        lineterm="",
    )
    return "\n".join(lines)


def render_prompts_text(report: PromptCatalogReport) -> str:
    """Render plain-text summary of a PromptCatalogReport."""
    lines = [
        f"Prompt Catalog: {report.target}",
        f"  Cassettes: {report.total_cassettes} | Unique templates: {report.unique_prompts}",
    ]
    for e in report.entries:
        lines.append(
            f"    - [{e.prompt_id}] occ={e.occurrences} tok~{e.estimated_tokens} "
            f"cost=${e.total_cost_usd:.6f} models={','.join(e.models)} | {e.raw_preview}"
        )
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_prompts_markdown(report: PromptCatalogReport) -> str:
    """Render GitHub-Flavored Markdown table for a PromptCatalogReport."""
    lines = [
        f"### System Prompt Catalog: `{_md_escape(report.target)}`",
        "",
        "| ID | Occurrences | Est. Tokens | Cost (USD) | Models | Preview |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for e in report.entries:
        models_s = ", ".join(e.models)
        lines.append(
            f"| `{e.prompt_id}` | {e.occurrences} | {e.estimated_tokens} | "
            f"${e.total_cost_usd:.6f} | `{_md_escape(models_s)}` | {_md_escape(e.raw_preview)} |"
        )
    return "\n".join(lines)


def run_prompts_cli(
    target: Path,
    *,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape prompts` CLI subcommand."""
    report = catalog_prompts(target, encryption_key=encryption_key)
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_prompts_markdown(report)
    else:
        rendered = render_prompts_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0

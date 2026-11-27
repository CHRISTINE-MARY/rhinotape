"""RAG retrieved-chunk redundancy, answer utilization, and lost-in-the-middle auditor."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "RAGAuditReport",
    "RetrievedChunkInfo",
    "audit_rag_context",
    "render_rag_audit_markdown",
    "render_rag_audit_text",
]

_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_XML_LEAF_CHUNK_RE = re.compile(
    r"(?is)<(?:document|doc|chunk)(?:\s[^>]*)?>(.*?)</(?:document|doc|chunk)>"
)
_XML_CTX_RE = re.compile(r"(?is)<context(?:\s[^>]*)?>(.*?)</context>")
_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "were",
        "been",
        "will",
        "would",
        "could",
        "should",
        "they",
        "them",
        "their",
        "there",
        "about",
        "which",
        "when",
        "what",
        "where",
        "your",
        "into",
        "also",
        "than",
        "then",
        "some",
        "more",
        "most",
        "only",
    }
)


@dataclass(frozen=True)
class RetrievedChunkInfo:
    """Audit metrics for one retrieved RAG context chunk in a turn."""

    turn_index: int
    chunk_index: int
    position_bucket: str
    token_estimate: int
    answer_overlap: float
    is_duplicate: bool
    utilized: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "chunk_index": self.chunk_index,
            "position_bucket": self.position_bucket,
            "token_estimate": self.token_estimate,
            "answer_overlap": round(self.answer_overlap, 4),
            "is_duplicate": self.is_duplicate,
            "utilized": self.utilized,
        }


@dataclass(frozen=True)
class RAGAuditReport:
    """Aggregated RAG retrieval quality, redundancy, and position-bias audit."""

    target: str
    rag_turns: int
    total_chunks: int
    duplicate_chunks: int
    utilized_chunks: int
    duplicate_ratio: float
    utilization_ratio: float
    top_utilization: float
    middle_utilization: float
    bottom_utilization: float
    wasted_tokens_estimate: int
    lost_in_middle_detected: bool
    warnings: tuple[str, ...]
    chunks: tuple[RetrievedChunkInfo, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "rag_turns": self.rag_turns,
            "total_chunks": self.total_chunks,
            "duplicate_chunks": self.duplicate_chunks,
            "utilized_chunks": self.utilized_chunks,
            "duplicate_ratio": round(self.duplicate_ratio, 4),
            "utilization_ratio": round(self.utilization_ratio, 4),
            "top_utilization": round(self.top_utilization, 4),
            "middle_utilization": round(self.middle_utilization, 4),
            "bottom_utilization": round(self.bottom_utilization, 4),
            "wasted_tokens_estimate": self.wasted_tokens_estimate,
            "lost_in_middle_detected": self.lost_in_middle_detected,
            "warnings": list(self.warnings),
            "chunks": [c.to_dict() for c in self.chunks],
            "passed": self.passed,
        }


def _extract_texts_from_doc_item(item: Any) -> list[str]:
    if isinstance(item, str):
        stripped = item.strip()
        return [stripped] if stripped else []
    if isinstance(item, dict):
        for key in ("text", "content", "snippet", "passage", "body"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                return [val.strip()]
        serialized = json.dumps(item, ensure_ascii=False)
        return [serialized] if serialized else []
    return []


def _chunks_from_tool_payload(raw_val: Any) -> list[str]:
    parsed: Any = raw_val
    if isinstance(raw_val, str):
        stripped = raw_val.strip()
        if not stripped:
            return []
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = stripped
    if isinstance(parsed, list):
        out: list[str] = []
        for elem in parsed:
            out.extend(_extract_texts_from_doc_item(elem))
        return out
    if isinstance(parsed, dict):
        for key in ("results", "documents", "chunks", "matches", "passages", "items"):
            sub = parsed.get(key)
            if isinstance(sub, list):
                out = []
                for elem in sub:
                    out.extend(_extract_texts_from_doc_item(elem))
                if out:
                    return out
        return _extract_texts_from_doc_item(parsed)
    if isinstance(parsed, str):
        paras = [p.strip() for p in parsed.split("\n\n") if p.strip()]
        return paras if len(paras) >= 2 else [parsed]
    return []


def _extract_xml_chunks(text: str) -> list[str]:
    leaf_matches = [m.strip() for m in _XML_LEAF_CHUNK_RE.findall(text) if m.strip()]
    if leaf_matches:
        return leaf_matches
    ctx_blocks = [m.strip() for m in _XML_CTX_RE.findall(text) if m.strip()]
    out: list[str] = []
    for block in ctx_blocks:
        paras = [p.strip() for p in block.split("\n\n") if p.strip()]
        out.extend(paras if len(paras) >= 2 else [block])
    return out


def _extract_retrieved_chunks(req_body: Any) -> list[str]:
    if not isinstance(req_body, dict):
        return []
    chunks: list[str] = []

    raw_docs = req_body.get("documents")
    if isinstance(raw_docs, list):
        for item in raw_docs:
            chunks.extend(_extract_texts_from_doc_item(item))

    for sys_key in ("instructions", "system"):
        sval = req_body.get(sys_key)
        if isinstance(sval, str):
            chunks.extend(_extract_xml_chunks(sval))

    raw_msgs = req_body.get("messages")
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower().strip()
            content = msg.get("content")
            if role == "tool":
                chunks.extend(_chunks_from_tool_payload(content))
            elif role == "user" and isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        chunks.extend(_chunks_from_tool_payload(block.get("content")))
                    elif isinstance(block, dict) and isinstance(block.get("text"), str):
                        chunks.extend(_extract_xml_chunks(block["text"]))
            elif isinstance(content, str):
                chunks.extend(_extract_xml_chunks(content))

    raw_contents = req_body.get("contents")
    if isinstance(raw_contents, list):
        for item in raw_contents:
            if not isinstance(item, dict):
                continue
            parts = item.get("parts")
            if not isinstance(parts, list):
                continue
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if "functionResponse" in part and isinstance(part["functionResponse"], dict):
                    chunks.extend(
                        _chunks_from_tool_payload(part["functionResponse"].get("response"))
                    )
                elif isinstance(part.get("text"), str):
                    chunks.extend(_extract_xml_chunks(part["text"]))

    return [c for c in chunks if c.strip()]


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < 3:
        return {(w,) for w in words}
    return {(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)}


def _jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _content_keywords(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) >= 4 and w not in _STOPWORDS}


def _position_bucket(idx: int, total: int) -> str:
    if total <= 1:
        return "top"
    if total == 2:
        return "top" if idx == 0 else "bottom"
    edge = max(1, total // 3)
    if idx < edge:
        return "top"
    if idx >= total - edge:
        return "bottom"
    return "middle"


def _load_interactions(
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


def audit_rag_context(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    duplicate_jaccard: float = 0.75,
    overlap_threshold: float = 0.15,
    max_duplicate_ratio: float = 0.30,
    min_utilization_ratio: float = 0.20,
    fail_on_lost_in_middle: bool = False,
    encryption_key: str | None = None,
) -> RAGAuditReport:
    """Audit RAG chunk redundancy, answer utilization, and lost-in-the-middle bias."""
    for name, val in (
        ("duplicate_jaccard", duplicate_jaccard),
        ("overlap_threshold", overlap_threshold),
        ("max_duplicate_ratio", max_duplicate_ratio),
        ("min_utilization_ratio", min_utilization_ratio),
    ):
        obj: object = val
        if isinstance(obj, bool) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0].")

    label, interactions = _load_interactions(target, encryption_key=encryption_key)
    chunk_infos: list[RetrievedChunkInfo] = []
    rag_turns = 0

    for t_idx, inter in enumerate(interactions):
        raw_chunks = _extract_retrieved_chunks(inter.request.body)
        if not raw_chunks:
            continue
        rag_turns += 1
        answer_kw = _content_keywords(inter.llm.text or "")
        seen_shingles: list[set[tuple[str, ...]]] = []

        for c_idx, c_text in enumerate(raw_chunks):
            c_shingles = _shingles(c_text)
            is_dup = any(_jaccard(c_shingles, prev) >= duplicate_jaccard for prev in seen_shingles)
            seen_shingles.append(c_shingles)

            c_kw = _content_keywords(c_text)
            overlap = (len(c_kw & answer_kw) / len(c_kw)) if c_kw else 0.0
            utilized = bool(c_kw and overlap >= overlap_threshold)
            tok_est = max(1, (len(c_text.strip()) + 3) // 4)
            bucket = _position_bucket(c_idx, len(raw_chunks))

            chunk_infos.append(
                RetrievedChunkInfo(
                    turn_index=t_idx,
                    chunk_index=c_idx,
                    position_bucket=bucket,
                    token_estimate=tok_est,
                    answer_overlap=round(overlap, 4),
                    is_duplicate=is_dup,
                    utilized=utilized,
                )
            )

    total_chunks = len(chunk_infos)
    dup_chunks = sum(1 for c in chunk_infos if c.is_duplicate)
    util_chunks = sum(1 for c in chunk_infos if c.utilized)
    dup_ratio = (dup_chunks / total_chunks) if total_chunks > 0 else 0.0
    util_ratio = (util_chunks / total_chunks) if total_chunks > 0 else 1.0

    def _bucket_util(bucket_name: str) -> tuple[int, float]:
        items = [c for c in chunk_infos if c.position_bucket == bucket_name]
        if not items:
            return (0, 0.0)
        return (len(items), sum(1 for c in items if c.utilized) / len(items))

    top_n, top_u = _bucket_util("top")
    mid_n, mid_u = _bucket_util("middle")
    bot_n, bot_u = _bucket_util("bottom")

    edge_max = max(top_u if top_n > 0 else 0.0, bot_u if bot_n > 0 else 0.0)
    lost_in_middle = bool(
        mid_n > 0 and edge_max > 0.0 and (mid_u == 0.0 or (mid_u + 0.25 < edge_max))
    )
    wasted_tokens = sum(c.token_estimate for c in chunk_infos if c.is_duplicate or not c.utilized)

    warnings: list[str] = []
    passed = True
    if dup_ratio > max_duplicate_ratio:
        passed = False
        warnings.append(
            f"Duplicate chunk ratio {dup_ratio:.1%} exceeds max {max_duplicate_ratio:.1%}."
        )
    if total_chunks > 0 and util_ratio < min_utilization_ratio:
        passed = False
        warnings.append(
            f"Chunk utilization {util_ratio:.1%} below minimum {min_utilization_ratio:.1%}."
        )
    if lost_in_middle:
        warnings.append(
            f"Lost-in-the-middle pattern: middle utilization {mid_u:.1%} vs "
            f"top {top_u:.1%} / bottom {bot_u:.1%}."
        )
        if fail_on_lost_in_middle:
            passed = False

    return RAGAuditReport(
        target=label,
        rag_turns=rag_turns,
        total_chunks=total_chunks,
        duplicate_chunks=dup_chunks,
        utilized_chunks=util_chunks,
        duplicate_ratio=round(dup_ratio, 4),
        utilization_ratio=round(util_ratio if total_chunks > 0 else 0.0, 4),
        top_utilization=round(top_u, 4),
        middle_utilization=round(mid_u, 4),
        bottom_utilization=round(bot_u, 4),
        wasted_tokens_estimate=wasted_tokens,
        lost_in_middle_detected=lost_in_middle,
        warnings=tuple(warnings),
        chunks=tuple(chunk_infos),
        passed=passed,
    )


def render_rag_audit_text(report: RAGAuditReport) -> str:
    """Render concise plain-text RAG context-utilization audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"RAG Context Audit [{status}]: {report.target}",
        f"RAG Turns: {report.rag_turns} | Chunks: {report.total_chunks} | "
        f"Duplicates: {report.duplicate_chunks} ({report.duplicate_ratio:.1%}) | "
        f"Utilized: {report.utilized_chunks} ({report.utilization_ratio:.1%})",
        f"Buckets (top/mid/bot): {report.top_utilization:.1%} / {report.middle_utilization:.1%} / "
        f"{report.bottom_utilization:.1%} | Wasted Est Tokens: {report.wasted_tokens_estimate}",
    ]
    if report.warnings:
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines) + "\n"


def render_rag_audit_markdown(report: RAGAuditReport) -> str:
    """Render GFM Markdown RAG context audit report."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"## RAG Context Audit (`{report.target}`) — {status}",
        "",
        f"- **RAG Turns / Total Chunks:** {report.rag_turns} / {report.total_chunks}",
        f"- **Duplicate Chunks:** {report.duplicate_chunks} ({report.duplicate_ratio:.1%})",
        f"- **Utilized Chunks:** {report.utilized_chunks} ({report.utilization_ratio:.1%})",
        f"- **Position Utilization (Top / Middle / Bottom):** "
        f"{report.top_utilization:.1%} / {report.middle_utilization:.1%} / "
        f"{report.bottom_utilization:.1%}",
        f"- **Estimated Wasted Tokens:** {report.wasted_tokens_estimate}",
    ]
    if report.warnings:
        lines.extend(["", "### Warnings", ""])
        for w in report.warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def run_rag_audit_cli(
    target: Path,
    *,
    max_duplicate_ratio: float = 0.30,
    min_utilization_ratio: float = 0.20,
    strict: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape rag-audit` CLI subcommand."""
    report = audit_rag_context(
        target,
        max_duplicate_ratio=max_duplicate_ratio,
        min_utilization_ratio=min_utilization_ratio,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_rag_audit_markdown(report)
    else:
        rendered = render_rag_audit_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    if strict and not report.passed:
        return 1
    return 0

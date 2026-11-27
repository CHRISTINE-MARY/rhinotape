"""Embedding vector geometry auditor, cosine similarity helper, and precision compactor."""

from __future__ import annotations

import base64
import copy
import json
import math
import struct
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "EmbeddingAuditIssue",
    "EmbeddingAuditReport",
    "audit_embeddings",
    "compact_cassette_embeddings",
    "cosine_similarity",
    "render_embeddings_markdown",
    "render_embeddings_text",
]


@dataclass(frozen=True)
class EmbeddingAuditIssue:
    """Single vector geometry, normalization, dimension, or collapse anomaly."""

    rule_id: str
    turn_index: int
    vector_index: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "turn_index": self.turn_index,
            "vector_index": self.vector_index,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class EmbeddingAuditReport:
    """Suite-wide embedding vector geometry audit summary."""

    target: str
    vectors_checked: int
    dimensions_seen: tuple[int, ...]
    issues: tuple[EmbeddingAuditIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "vectors_checked": self.vectors_checked,
            "dimensions_seen": list(self.dimensions_seen),
            "issue_count": len(self.issues),
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


@dataclass(frozen=True)
class _ExtractedVector:
    turn_index: int
    vector_index: int
    input_text: str
    values: tuple[float, ...]
    finite: bool
    l2_norm: float


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute exact cosine similarity between two equal-length numeric vectors."""
    if not vec_a and not vec_b:
        return 0.0
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch in cosine_similarity: {len(vec_a)} != {len(vec_b)}."
        )
    dot = 0.0
    na = 0.0
    nb = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        fa = float(a)
        fb = float(b)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return 0.0
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    cos = dot / (math.sqrt(na) * math.sqrt(nb))
    return max(-1.0, min(1.0, cos))


def _decode_embedding_vector(raw: Any) -> tuple[float, ...] | None:
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            decoded = base64.b64decode(stripped, validate=True)
        except Exception:
            return None
        if not decoded or (len(decoded) % 4 != 0):
            return None
        count = len(decoded) // 4
        return tuple(float(v) for v in struct.unpack(f"<{count}f", decoded))

    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        vals: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None
            vals.append(float(item))
        return tuple(vals)

    return None


def _extract_input_texts(inter: Interaction) -> list[str]:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return []
    for key in ("input", "texts", "content"):
        val = body.get(key)
        if val is None:
            continue
        if isinstance(val, str):
            return [val]
        if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
            out: list[str] = []
            for item in val:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, Mapping):
                    out.append(json.dumps(dict(item), sort_keys=True, ensure_ascii=False))
                else:
                    out.append(str(item))
            return out
        if isinstance(val, Mapping):
            return [json.dumps(dict(val), sort_keys=True, ensure_ascii=False)]
    return []


def _extract_turn_vectors(turn_idx: int, inter: Interaction) -> list[_ExtractedVector]:
    resp_body = inter.response.body
    if not isinstance(resp_body, Mapping):
        return []

    raw_vecs: list[tuple[int, Any]] = []
    data_list = resp_body.get("data")
    if isinstance(data_list, Sequence) and not isinstance(data_list, (str, bytes, bytearray)):
        for pos, item in enumerate(data_list):
            if isinstance(item, Mapping) and "embedding" in item:
                v_idx_raw = item.get("index")
                v_idx = (
                    int(v_idx_raw)
                    if isinstance(v_idx_raw, int) and not isinstance(v_idx_raw, bool)
                    else pos
                )
                raw_vecs.append((v_idx, item.get("embedding")))

    cohere_embs = resp_body.get("embeddings")
    if (
        not raw_vecs
        and isinstance(cohere_embs, Sequence)
        and not isinstance(cohere_embs, (str, bytes, bytearray))
    ):
        for pos, item in enumerate(cohere_embs):
            if isinstance(item, Mapping) and "values" in item:
                raw_vecs.append((pos, item.get("values")))
            else:
                raw_vecs.append((pos, item))
    elif not raw_vecs and isinstance(cohere_embs, Mapping):
        for vals in cohere_embs.values():
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes, bytearray)):
                for pos, item in enumerate(vals):
                    raw_vecs.append((pos, item))
                break

    gem_emb = resp_body.get("embedding")
    if not raw_vecs and isinstance(gem_emb, Mapping) and "values" in gem_emb:
        raw_vecs.append((0, gem_emb.get("values")))

    inputs = _extract_input_texts(inter)
    results: list[_ExtractedVector] = []
    for vec_idx, raw_vec in raw_vecs:
        decoded = _decode_embedding_vector(raw_vec)
        if decoded is None:
            decoded = ()
        in_txt = (
            inputs[vec_idx]
            if 0 <= vec_idx < len(inputs)
            else (inputs[0] if len(inputs) == 1 else "")
        )
        finite = bool(decoded) and all(math.isfinite(x) for x in decoded)
        l2 = math.sqrt(sum(x * x for x in decoded)) if finite else 0.0
        results.append(
            _ExtractedVector(
                turn_index=turn_idx,
                vector_index=vec_idx,
                input_text=in_txt,
                values=decoded,
                finite=finite,
                l2_norm=l2,
            )
        )
    return results


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> tuple[str, list[Cassette]]:
    if isinstance(target, Cassette):
        return (str(target.path), [target])
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Embeddings audit target not found: {path}")
    if path.is_file():
        return (str(path), [Cassette.load(path, encryption_key=encryption_key)])
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return (str(path), [Cassette.load(f, encryption_key=encryption_key) for f in files])


def audit_embeddings(
    target: Cassette | Path | str,
    *,
    check_unit_norm: bool = False,
    norm_tolerance: float = 0.02,
    collapse_threshold: float = 0.9999,
    encryption_key: str | bytes | None = None,
) -> EmbeddingAuditReport:
    """Audit embedding dimensions, finite non-zero norms, L2 unit norms, and collapse."""
    nt_obj: object = norm_tolerance
    if isinstance(nt_obj, bool) or not math.isfinite(norm_tolerance) or norm_tolerance < 0.0:
        raise ValueError("norm_tolerance must be finite and >= 0.")
    ct_obj: object = collapse_threshold
    if (
        isinstance(ct_obj, bool)
        or not math.isfinite(collapse_threshold)
        or not (0.0 < collapse_threshold <= 1.0)
    ):
        raise ValueError("collapse_threshold must be finite in (0, 1].")

    target_label, cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    extracted: list[_ExtractedVector] = []
    for cas in cassettes:
        for t_idx, inter in enumerate(cas.interactions):
            extracted.extend(_extract_turn_vectors(t_idx, inter))

    dims_set: set[int] = set()
    primary_dim: int | None = None
    issues: list[EmbeddingAuditIssue] = []
    valid_by_dim: dict[int, list[_ExtractedVector]] = defaultdict(list)

    for vec in extracted:
        dim = len(vec.values)
        if dim > 0:
            dims_set.add(dim)
            if primary_dim is None:
                primary_dim = dim

        if dim == 0 or not vec.finite or vec.l2_norm <= 1e-12:
            issues.append(
                EmbeddingAuditIssue(
                    rule_id="EMB002",
                    turn_index=vec.turn_index,
                    vector_index=vec.vector_index,
                    detail=(
                        "Embedding vector is empty, contains non-finite values, "
                        "or has zero L2 norm."
                    ),
                )
            )
            continue

        if check_unit_norm and abs(vec.l2_norm - 1.0) > norm_tolerance:
            issues.append(
                EmbeddingAuditIssue(
                    rule_id="EMB003",
                    turn_index=vec.turn_index,
                    vector_index=vec.vector_index,
                    detail=(
                        f"Vector L2 norm {vec.l2_norm:.4f} deviates from 1.0 by "
                        f"more than {norm_tolerance}."
                    ),
                )
            )

        valid_by_dim[dim].append(vec)

    if len(dims_set) > 1 and primary_dim is not None:
        for vec in extracted:
            if len(vec.values) > 0 and len(vec.values) != primary_dim:
                issues.append(
                    EmbeddingAuditIssue(
                        rule_id="EMB001",
                        turn_index=vec.turn_index,
                        vector_index=vec.vector_index,
                        detail=(
                            f"Embedding dimension {len(vec.values)} mismatches expected "
                            f"dimension {primary_dim}."
                        ),
                    )
                )

    for _dim, group in valid_by_dim.items():
        capped = group[:250]
        flagged: set[int] = set()
        for i in range(len(capped)):
            vi = capped[i]
            ti = vi.input_text.strip()
            if not ti:
                continue
            for j in range(i + 1, len(capped)):
                if j in flagged:
                    continue
                vj = capped[j]
                tj = vj.input_text.strip()
                if not tj or tj == ti:
                    continue
                sim = cosine_similarity(vi.values, vj.values)
                if sim >= collapse_threshold:
                    flagged.add(j)
                    issues.append(
                        EmbeddingAuditIssue(
                            rule_id="EMB004",
                            turn_index=vj.turn_index,
                            vector_index=vj.vector_index,
                            detail=(
                                f"Embedding collapse detected: distinct inputs have cosine "
                                f"similarity {sim:.6f} >= {collapse_threshold}."
                            ),
                        )
                    )

    return EmbeddingAuditReport(
        target=target_label,
        vectors_checked=len(extracted),
        dimensions_seen=tuple(sorted(dims_set)),
        issues=tuple(issues),
        passed=not issues,
    )


def _compact_raw_vec(raw: Any, *, decimals: int, to_base64_f32: bool) -> Any | None:
    decoded = _decode_embedding_vector(raw)
    if decoded is None or not decoded:
        return None
    if to_base64_f32:
        packed = struct.pack(f"<{len(decoded)}f", *decoded)
        return base64.b64encode(packed).decode("ascii")
    return [round(x, decimals) for x in decoded]


def compact_cassette_embeddings(
    cassette: Cassette,
    *,
    decimals: int = 5,
    to_base64_f32: bool = False,
) -> tuple[Cassette, int]:
    """Return a compacted copy of `cassette` rounding vectors or encoding float32 base64."""
    dec_obj: object = decimals
    if isinstance(dec_obj, bool) or not isinstance(dec_obj, int) or decimals < 0:
        raise ValueError("decimals must be a non-negative integer.")

    compacted_count = 0
    new_interactions: list[Interaction] = []

    for inter in cassette.interactions:
        cloned_inter = copy.deepcopy(inter)
        resp_body = cloned_inter.response.body
        if isinstance(resp_body, dict):
            data_list = resp_body.get("data")
            if isinstance(data_list, list):
                for item in data_list:
                    if isinstance(item, dict) and "embedding" in item:
                        comp = _compact_raw_vec(
                            item["embedding"], decimals=decimals, to_base64_f32=to_base64_f32
                        )
                        if comp is not None:
                            item["embedding"] = comp
                            compacted_count += 1

            cohere_embs = resp_body.get("embeddings")
            if isinstance(cohere_embs, list):
                for idx, item in enumerate(cohere_embs):
                    if isinstance(item, dict) and "values" in item:
                        comp = _compact_raw_vec(
                            item["values"], decimals=decimals, to_base64_f32=to_base64_f32
                        )
                        if comp is not None:
                            item["values"] = comp
                            compacted_count += 1
                    else:
                        comp = _compact_raw_vec(
                            item, decimals=decimals, to_base64_f32=to_base64_f32
                        )
                        if comp is not None:
                            cohere_embs[idx] = comp
                            compacted_count += 1
            elif isinstance(cohere_embs, dict):
                for arr in cohere_embs.values():
                    if isinstance(arr, list):
                        for idx, item in enumerate(arr):
                            comp = _compact_raw_vec(
                                item, decimals=decimals, to_base64_f32=to_base64_f32
                            )
                            if comp is not None:
                                arr[idx] = comp
                                compacted_count += 1

            gem_emb = resp_body.get("embedding")
            if isinstance(gem_emb, dict) and "values" in gem_emb:
                comp = _compact_raw_vec(
                    gem_emb["values"], decimals=decimals, to_base64_f32=to_base64_f32
                )
                if comp is not None:
                    gem_emb["values"] = comp
                    compacted_count += 1

            cloned_inter = replace(
                cloned_inter,
                response=replace(cloned_inter.response, body=resp_body),
            )
        new_interactions.append(cloned_inter)

    new_cas = Cassette(
        path=cassette.path,
        interactions=new_interactions,
        recorded_at=cassette.recorded_at,
        metadata=copy.deepcopy(cassette.metadata),
    )
    return (new_cas, compacted_count)


def render_embeddings_text(report: EmbeddingAuditReport) -> str:
    """Format EmbeddingAuditReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    dims_txt = ", ".join(str(d) for d in report.dimensions_seen) or "none"
    lines = [
        f"Embedding Geometry Audit: {status}",
        f"  Target         : {report.target}",
        f"  Vectors Checked: {report.vectors_checked}",
        f"  Dimensions     : [{dims_txt}]",
        f"  Issues         : {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"  - [{issue.rule_id}] turn {issue.turn_index} vec[{issue.vector_index}]: "
            f"{issue.detail}"
        )
    return "\n".join(lines)


def render_embeddings_markdown(report: EmbeddingAuditReport) -> str:
    """Format EmbeddingAuditReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    dims_txt = ", ".join(str(d) for d in report.dimensions_seen) or "none"
    lines = [
        f"## Embedding Geometry Audit: `{status}`",
        "",
        f"- **Target**: `{report.target}`",
        f"- **Vectors Checked**: {report.vectors_checked}",
        f"- **Dimensions Seen**: `{dims_txt}`",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Rule | Turn | Vector | Detail |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for i in report.issues:
            lines.append(f"| `{i.rule_id}` | {i.turn_index} | {i.vector_index} | {i.detail} |")
    return "\n".join(lines)


def run_embeddings_cli(
    target: Path,
    *,
    check_unit_norm: bool = False,
    compact_output: Path | None = None,
    decimals: int = 5,
    to_base64_f32: bool = False,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Run embedding geometry audit and optional precision compaction via CLI."""
    if compact_output is not None:
        cas = Cassette.load(target, encryption_key=encryption_key)
        compacted, _ = compact_cassette_embeddings(
            cas, decimals=decimals, to_base64_f32=to_base64_f32
        )
        Cassette(
            path=compact_output,
            interactions=compacted.interactions,
            recorded_at=compacted.recorded_at,
            metadata=compacted.metadata,
        ).save(encryption_key=encryption_key)

    report = audit_embeddings(
        target,
        check_unit_norm=check_unit_norm,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_embeddings_markdown(report)
    else:
        rendered = render_embeddings_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if (report.passed or warn_only) else 1

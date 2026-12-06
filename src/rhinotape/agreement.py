"""Inter-rater reliability metrics (Cohen, Fleiss, Krippendorff) and Bradley-Terry Elo engine."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import TapeNotFoundError
from rhinotape.parsers import strip_json_fence

__all__ = [
    "AgreementReport",
    "JudgeItemVerdict",
    "bradley_terry_ratings",
    "cohen_kappa",
    "evaluate_judge_agreement",
    "fleiss_kappa",
    "krippendorff_alpha",
    "render_agreement_markdown",
    "render_agreement_text",
]

RatingValue = str | int | float
_ARENA_A_RE = re.compile(r"\[\[\s*(?:A>>?B|A)\s*\]\]", re.IGNORECASE)
_ARENA_B_RE = re.compile(r"\[\[\s*(?:B>>?A|B)\s*\]\]", re.IGNORECASE)
_ARENA_TIE_RE = re.compile(r"\[\[\s*(?:TIE|A=B)\s*\]\]", re.IGNORECASE)
_PASS_WORD_RE = re.compile(r"\bPASS\b", re.IGNORECASE)
_FAIL_WORD_RE = re.compile(r"\bFAIL\b", re.IGNORECASE)


@dataclass(frozen=True)
class JudgeItemVerdict:
    """Aligned per-item verdicts across judges/raters."""

    item_index: int
    verdicts: dict[str, RatingValue | None]
    unanimous: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize item verdict to a JSON-compatible dict."""
        return {
            "item_index": self.item_index,
            "verdicts": dict(self.verdicts),
            "unanimous": self.unanimous,
        }


@dataclass(frozen=True)
class AgreementReport:
    """Comprehensive inter-rater reliability and pairwise Elo report."""

    items_evaluated: int
    raters: list[str]
    level: str
    raw_agreement: float
    pairwise_cohen_kappa: dict[str, float]
    fleiss_kappa_score: float | None
    krippendorff_alpha_score: float
    interpretation: str
    elo_leaderboard: dict[str, float]
    min_alpha_threshold: float
    passed: bool
    items: list[JudgeItemVerdict]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dict."""
        return {
            "items_evaluated": self.items_evaluated,
            "raters": list(self.raters),
            "level": self.level,
            "raw_agreement": round(self.raw_agreement, 6),
            "pairwise_cohen_kappa": {k: round(v, 6) for k, v in self.pairwise_cohen_kappa.items()},
            "fleiss_kappa_score": (
                round(self.fleiss_kappa_score, 6) if self.fleiss_kappa_score is not None else None
            ),
            "krippendorff_alpha_score": round(self.krippendorff_alpha_score, 6),
            "interpretation": self.interpretation,
            "elo_leaderboard": {k: round(v, 2) for k, v in self.elo_leaderboard.items()},
            "min_alpha_threshold": self.min_alpha_threshold,
            "passed": self.passed,
            "items": [item.to_dict() for item in self.items],
        }


def cohen_kappa(rater_a: Sequence[RatingValue], rater_b: Sequence[RatingValue]) -> float:
    """Compute Cohen's kappa for two raters over aligned non-empty ratings."""
    if len(rater_a) != len(rater_b):
        raise ValueError(f"Rater lengths must match ({len(rater_a)} != {len(rater_b)}).")
    n = len(rater_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's kappa on empty sequences.")

    agree = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a == b)
    p_o = agree / n

    counts_a = Counter(rater_a)
    counts_b = Counter(rater_b)
    categories = set(counts_a) | set(counts_b)
    p_e = sum((counts_a[cat] / n) * (counts_b[cat] / n) for cat in categories)

    if 1.0 - p_e <= 1e-12:
        return 1.0 if p_o >= 1.0 - 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def fleiss_kappa(ratings_matrix: Sequence[Sequence[RatingValue]]) -> float:
    """Compute Fleiss' kappa for N items rated by fixed K >= 2 raters."""
    n = len(ratings_matrix)
    if n == 0:
        raise ValueError("Cannot compute Fleiss' kappa on empty ratings matrix.")
    k = len(ratings_matrix[0])
    if k < 2:
        raise ValueError("Fleiss' kappa requires at least 2 ratings per item.")
    for idx, row in enumerate(ratings_matrix):
        if len(row) != k:
            raise ValueError(
                f"Fleiss' kappa requires uniform rater count {k}; row {idx} has {len(row)}."
            )

    cat_totals: Counter[RatingValue] = Counter()
    p_rows: list[float] = []
    for row in ratings_matrix:
        row_counts = Counter(row)
        cat_totals.update(row_counts)
        sum_sq = sum(cnt * (cnt - 1) for cnt in row_counts.values())
        p_rows.append(sum_sq / (k * (k - 1)))

    p_bar = sum(p_rows) / n
    total_ratings = n * k
    p_e_bar = sum((cnt / total_ratings) ** 2 for cnt in cat_totals.values())

    if 1.0 - p_e_bar <= 1e-12:
        return 1.0 if p_bar >= 1.0 - 1e-12 else 0.0
    return (p_bar - p_e_bar) / (1.0 - p_e_bar)


def _rank_key_for_sort(val: RatingValue) -> tuple[int, float, str]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return (0, float(val), "")
    return (1, 0.0, str(val))


def _difference_squared(
    a: RatingValue,
    b: RatingValue,
    *,
    level: str,
    cat_to_idx: Mapping[RatingValue, int],
    marginals: Mapping[RatingValue, float],
    prefix_marginals: Sequence[float],
) -> float:
    if a == b:
        return 0.0
    if level == "nominal":
        return 1.0
    if level == "interval":
        if isinstance(a, bool) or isinstance(b, bool):
            raise ValueError("Interval Krippendorff alpha does not accept boolean ratings.")
        try:
            diff = float(a) - float(b)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Interval Krippendorff alpha requires numeric ratings, got {a!r}, {b!r}."
            ) from exc
        return diff * diff
    # ordinal: O(1) prefix-summed frequencies between endpoints inclusive minus half endpoints
    ia = cat_to_idx[a]
    ib = cat_to_idx[b]
    lo, hi = (ia, ib) if ia < ib else (ib, ia)
    band_sum = prefix_marginals[hi + 1] - prefix_marginals[lo]
    delta = band_sum - (marginals[a] + marginals[b]) / 2.0
    return delta * delta


def krippendorff_alpha(
    units: Sequence[Sequence[RatingValue | None]],
    *,
    level: str = "nominal",
) -> float:
    """Compute Krippendorff's alpha (nominal, ordinal, or interval) with missing data."""
    norm_level = level.strip().lower()
    if norm_level not in {"nominal", "ordinal", "interval"}:
        raise ValueError(
            f"Unsupported measurement level {level!r}; expected nominal, ordinal, or interval."
        )
    if not units:
        raise ValueError("Cannot compute Krippendorff's alpha on empty units.")

    pairable_units: list[list[RatingValue]] = []
    for unit in units:
        present = [v for v in unit if v is not None]
        if len(present) >= 2:
            pairable_units.append(present)

    if not pairable_units:
        raise ValueError(
            "Krippendorff's alpha requires at least one unit with >= 2 non-None ratings."
        )

    coincidences: dict[tuple[RatingValue, RatingValue], float] = defaultdict(float)
    marginals: dict[RatingValue, float] = defaultdict(float)

    for vals in pairable_units:
        m_u = len(vals)
        weight = 1.0 / (m_u - 1)
        counts = Counter(vals)
        items = list(counts.items())
        for c, cnt_c in items:
            marginals[c] += float(cnt_c)
            for k, cnt_k in items:
                if c != k:
                    coincidences[(c, k)] += (cnt_c * cnt_k) * weight

    n_total = sum(marginals.values())
    if n_total <= 1.0:
        return 1.0

    ordered_cats = sorted(marginals.keys(), key=_rank_key_for_sort)
    cat_to_idx = {cat: idx for idx, cat in enumerate(ordered_cats)}
    prefix_marginals: list[float] = [0.0]
    running = 0.0
    for cat in ordered_cats:
        running += marginals[cat]
        prefix_marginals.append(running)

    d_o_sum = 0.0
    for (c, k), o_ck in coincidences.items():
        if c == k:
            continue
        d_o_sum += o_ck * _difference_squared(
            c,
            k,
            level=norm_level,
            cat_to_idx=cat_to_idx,
            marginals=marginals,
            prefix_marginals=prefix_marginals,
        )
    d_o = d_o_sum / n_total

    if d_o <= 1e-12:
        return 1.0

    d_e_sum = 0.0
    for c in ordered_cats:
        n_c = marginals[c]
        for k in ordered_cats:
            if c == k:
                continue
            d_e_sum += (
                n_c
                * marginals[k]
                * _difference_squared(
                    c,
                    k,
                    level=norm_level,
                    cat_to_idx=cat_to_idx,
                    marginals=marginals,
                    prefix_marginals=prefix_marginals,
                )
            )
    d_e = d_e_sum / (n_total * (n_total - 1.0))

    if d_e <= 1e-12:
        return 0.0
    return 1.0 - (d_o / d_e)


def bradley_terry_ratings(
    matches: Sequence[tuple[str, str, float]],
    *,
    base_elo: float = 1000.0,
    scale: float = 400.0,
    iterations: int = 100,
) -> dict[str, float]:
    """Fit regularized Bradley-Terry pairwise strengths and return sorted Elo ratings."""
    if not matches:
        raise ValueError("Cannot compute Bradley-Terry ratings on empty matches.")
    iter_obj: object = iterations
    if isinstance(iter_obj, bool) or not isinstance(iter_obj, int) or iter_obj < 1:
        raise ValueError("iterations must be a positive integer.")

    models_set: set[str] = set()
    pair_games: dict[tuple[str, str], float] = defaultdict(float)
    wins: dict[str, float] = defaultdict(float)

    for idx, (model_a, model_b, outcome_for_a) in enumerate(matches):
        if model_a == model_b:
            raise ValueError(f"Match {idx} compares model {model_a!r} against itself.")
        out_obj: object = outcome_for_a
        if isinstance(out_obj, bool) or not isinstance(out_obj, (int, float)):
            raise ValueError(f"Match {idx} outcome must be numeric in [0.0, 1.0].")
        score = float(out_obj)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"Match {idx} outcome {score} must be in [0.0, 1.0].")

        models_set.add(model_a)
        models_set.add(model_b)
        pair_games[(model_a, model_b)] += 1.0
        pair_games[(model_b, model_a)] += 1.0
        wins[model_a] += score
        wins[model_b] += 1.0 - score

    models = sorted(models_set)
    strengths: dict[str, float] = {m: 1.0 for m in models}
    prior = 0.05

    for _ in range(iterations):
        next_strengths: dict[str, float] = {}
        for m_i in models:
            numer = wins[m_i] + 0.5 * prior
            denom = prior / (strengths[m_i] + 1.0)
            for m_j in models:
                if m_i == m_j:
                    continue
                n_ij = pair_games.get((m_i, m_j), 0.0)
                if n_ij > 0.0:
                    denom += n_ij / (strengths[m_i] + strengths[m_j])
            next_strengths[m_i] = numer / max(denom, 1e-12)

        mean_log = sum(math.log(v) for v in next_strengths.values()) / len(models)
        norm_factor = math.exp(mean_log)
        for m_i in models:
            strengths[m_i] = next_strengths[m_i] / norm_factor

    ratings = {m: base_elo + scale * math.log10(strengths[m]) for m in models}
    sorted_items = sorted(ratings.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(sorted_items)


def _landis_koch_bucket(score: float) -> str:
    if score >= 0.81:
        return "almost_perfect"
    if score >= 0.61:
        return "substantial"
    if score >= 0.41:
        return "moderate"
    if score >= 0.21:
        return "fair"
    if score >= 0.0:
        return "slight"
    return "poor"


def _extract_verdict_from_text(
    text: str,
    request_body: Any,
) -> tuple[RatingValue | None, tuple[str, str, float] | None]:
    stripped = text.strip()
    if not stripped:
        return (None, None)

    meta_a = ""
    meta_b = ""
    if isinstance(request_body, Mapping):
        req_meta = request_body.get("metadata")
        if isinstance(req_meta, Mapping):
            meta_a = str(req_meta.get("model_a") or "")
            meta_b = str(req_meta.get("model_b") or "")

    pair_match: tuple[str, str, float] | None = None
    unfenced = strip_json_fence(stripped)
    if unfenced.startswith("{"):
        try:
            obj = json.loads(unfenced)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, Mapping):
            verdict_val: Any = None
            for key in ("verdict", "label", "decision", "winner", "rating", "score"):
                if key in obj and obj[key] is not None:
                    verdict_val = obj[key]
                    break
            m_a = str(obj.get("model_a") or meta_a)
            m_b = str(obj.get("model_b") or meta_b)
            raw_winner = str(obj.get("winner") or "").strip()
            if m_a and m_b and m_a != m_b and raw_winner:
                win_l = raw_winner.lower()
                if win_l in {"a", m_a.lower()}:
                    pair_match = (m_a, m_b, 1.0)
                elif win_l in {"b", m_b.lower()}:
                    pair_match = (m_a, m_b, 0.0)
                elif win_l in {"tie", "draw", "a=b"}:
                    pair_match = (m_a, m_b, 0.5)
            if isinstance(verdict_val, bool):
                return ("PASS" if verdict_val else "FAIL", pair_match)
            if isinstance(verdict_val, (int, float)):
                return (verdict_val, pair_match)
            if isinstance(verdict_val, str) and verdict_val.strip():
                return (verdict_val.strip().upper(), pair_match)

    if _ARENA_A_RE.search(stripped):
        if meta_a and meta_b and meta_a != meta_b:
            pair_match = (meta_a, meta_b, 1.0)
        return ("A", pair_match)
    if _ARENA_B_RE.search(stripped):
        if meta_a and meta_b and meta_a != meta_b:
            pair_match = (meta_a, meta_b, 0.0)
        return ("B", pair_match)
    if _ARENA_TIE_RE.search(stripped):
        if meta_a and meta_b and meta_a != meta_b:
            pair_match = (meta_a, meta_b, 0.5)
        return ("TIE", pair_match)

    if _PASS_WORD_RE.search(stripped) and not _FAIL_WORD_RE.search(stripped):
        return ("PASS", pair_match)
    if _FAIL_WORD_RE.search(stripped) and not _PASS_WORD_RE.search(stripped):
        return ("FAIL", pair_match)

    return (stripped.splitlines()[0].strip()[:80], pair_match)


def evaluate_judge_agreement(
    sources: Mapping[str, Cassette | Path | Sequence[RatingValue | None]],
    *,
    level: str = "nominal",
    min_alpha: float = 0.60,
    pairwise_matches: Sequence[tuple[str, str, float]] | None = None,
    warn_only: bool = False,
    encryption_key: str | bytes | None = None,
) -> AgreementReport:
    """Evaluate inter-rater reliability and Bradley-Terry Elo across judge cassettes."""
    if len(sources) < 2:
        raise ValueError("evaluate_judge_agreement requires at least 2 named raters.")
    alpha_obj: object = min_alpha
    if isinstance(alpha_obj, bool) or not isinstance(alpha_obj, (int, float)):
        raise ValueError("min_alpha must be a finite float in [-1.0, 1.0].")
    alpha_thresh = float(alpha_obj)
    if not math.isfinite(alpha_thresh) or alpha_thresh < -1.0 or alpha_thresh > 1.0:
        raise ValueError("min_alpha must be between -1.0 and 1.0.")

    rater_names = list(sources.keys())
    per_rater: dict[str, list[RatingValue | None]] = {}
    collected_matches: list[tuple[str, str, float]] = list(pairwise_matches or ())

    for rater, src in sources.items():
        if isinstance(src, (Cassette, Path)):
            cas = (
                src
                if isinstance(src, Cassette)
                else Cassette.load(src, encryption_key=encryption_key)
            )
            vals: list[RatingValue | None] = []
            for inter in cas.interactions:
                verdict, extracted_match = _extract_verdict_from_text(
                    inter.llm.text or "", inter.request.body
                )
                vals.append(verdict)
                if extracted_match is not None:
                    collected_matches.append(extracted_match)
            per_rater[rater] = vals
        elif isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            per_rater[rater] = list(src)
        else:
            raise TypeError(f"Unsupported source type {type(src).__name__} for rater {rater!r}.")

    max_items = max((len(v) for v in per_rater.values()), default=0)
    if max_items == 0:
        raise ValueError("No items found across rater sources.")

    units: list[list[RatingValue | None]] = []
    item_verdicts: list[JudgeItemVerdict] = []
    comparable_items = 0
    unanimous_items = 0

    for idx in range(max_items):
        row_map: dict[str, RatingValue | None] = {}
        row_vals: list[RatingValue | None] = []
        for rater in rater_names:
            seq = per_rater[rater]
            val = seq[idx] if idx < len(seq) else None
            row_map[rater] = val
            row_vals.append(val)
        units.append(row_vals)
        present = [v for v in row_vals if v is not None]
        is_unanimous = len(present) >= 2 and len(set(present)) == 1
        if len(present) >= 2:
            comparable_items += 1
            if is_unanimous:
                unanimous_items += 1
        item_verdicts.append(
            JudgeItemVerdict(item_index=idx, verdicts=row_map, unanimous=is_unanimous)
        )

    raw_agreement = unanimous_items / comparable_items if comparable_items > 0 else 0.0

    pairwise_kappa: dict[str, float] = {}
    for (i1, r1), (i2, r2) in combinations(enumerate(rater_names), 2):
        seq_a: list[RatingValue] = []
        seq_b: list[RatingValue] = []
        for u in units:
            v1, v2 = u[i1], u[i2]
            if v1 is not None and v2 is not None:
                seq_a.append(v1)
                seq_b.append(v2)
        if seq_a:
            pairwise_kappa[f"{r1} vs {r2}"] = cohen_kappa(seq_a, seq_b)

    complete_rows: list[list[RatingValue]] = [
        [v for v in u if v is not None] for u in units if all(v is not None for v in u)
    ]
    fleiss_val = (
        fleiss_kappa(complete_rows)
        if len(complete_rows) == max_items and len(rater_names) >= 2
        else None
    )

    alpha_val = krippendorff_alpha(units, level=level)
    leaderboard = bradley_terry_ratings(collected_matches) if collected_matches else {}
    passed = True if warn_only else alpha_val >= alpha_thresh

    return AgreementReport(
        items_evaluated=max_items,
        raters=rater_names,
        level=level.strip().lower(),
        raw_agreement=raw_agreement,
        pairwise_cohen_kappa=pairwise_kappa,
        fleiss_kappa_score=fleiss_val,
        krippendorff_alpha_score=alpha_val,
        interpretation=_landis_koch_bucket(alpha_val),
        elo_leaderboard=leaderboard,
        min_alpha_threshold=alpha_thresh,
        passed=passed,
        items=item_verdicts,
    )


def render_agreement_text(report: AgreementReport) -> str:
    """Format AgreementReport as plain text."""
    status = "PASS" if report.passed else "FAIL"
    fleiss_str = (
        f"{report.fleiss_kappa_score:.4f}"
        if report.fleiss_kappa_score is not None
        else "n/a (missing ratings)"
    )
    lines = [
        f"Inter-Rater Reliability Report: {status}",
        f"  Raters            : {', '.join(report.raters)}",
        f"  Items / Level     : {report.items_evaluated} / {report.level}",
        f"  Raw Agreement     : {report.raw_agreement * 100.0:.1f}%",
        f"  Fleiss' Kappa     : {fleiss_str}",
        f"  Krippendorff Alpha: {report.krippendorff_alpha_score:.4f} "
        f"({report.interpretation}, min={report.min_alpha_threshold:.2f})",
    ]
    for pair_label, k_val in report.pairwise_cohen_kappa.items():
        lines.append(f"  Cohen ({pair_label}): {k_val:.4f}")
    if report.elo_leaderboard:
        lines.append("  Bradley-Terry Elo Leaderboard:")
        for model, elo in report.elo_leaderboard.items():
            lines.append(f"    - {model}: {elo:.1f}")
    return "\n".join(lines)


def render_agreement_markdown(report: AgreementReport) -> str:
    """Format AgreementReport as Markdown."""
    status = "PASS" if report.passed else "FAIL"
    fleiss_str = (
        f"`{report.fleiss_kappa_score:.4f}`" if report.fleiss_kappa_score is not None else "`n/a`"
    )
    lines = [
        f"## Inter-Rater Reliability Report: `{status}`",
        "",
        f"- **Raters**: {', '.join(f'`{r}`' for r in report.raters)}",
        f"- **Items / Level**: {report.items_evaluated} / `{report.level}`",
        f"- **Raw Agreement**: {report.raw_agreement * 100.0:.1f}%",
        f"- **Fleiss' Kappa**: {fleiss_str}",
        f"- **Krippendorff's Alpha**: `{report.krippendorff_alpha_score:.4f}` "
        f"(`{report.interpretation}`, threshold `{report.min_alpha_threshold:.2f}`)",
    ]
    if report.pairwise_cohen_kappa:
        lines.extend(["", "| Pair | Cohen's Kappa |", "| --- | ---: |"])
        for pair_label, k_val in report.pairwise_cohen_kappa.items():
            lines.append(f"| `{pair_label}` | {k_val:.4f} |")
    if report.elo_leaderboard:
        lines.extend(["", "| Model | Bradley-Terry Elo |", "| --- | ---: |"])
        for model, elo in report.elo_leaderboard.items():
            lines.append(f"| `{model}` | {elo:.1f} |")
    return "\n".join(lines)


def run_agreement_cli(
    *,
    rater_specs: Sequence[str] | None = None,
    jsonl_path: Path | None = None,
    level: str = "nominal",
    min_alpha: float = 0.60,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute inter-rater reliability and Bradley-Terry Elo analysis via CLI."""
    sources: dict[str, Path | list[RatingValue | None]] = {}
    matches: list[tuple[str, str, float]] = []

    for spec in rater_specs or ():
        if "=" not in spec:
            raise ValueError(f"Invalid --rater {spec!r}: expected NAME=CASSETTE_PATH.")
        name, raw_path = spec.split("=", 1)
        clean_name = name.strip()
        if not clean_name:
            raise ValueError(f"Invalid --rater {spec!r}: empty rater name.")
        path = Path(raw_path.strip())
        if not path.exists():
            raise TapeNotFoundError(f"Rater cassette not found: {path}")
        sources[clean_name] = path

    if jsonl_path is not None:
        if not jsonl_path.exists() or not jsonl_path.is_file():
            raise TapeNotFoundError(f"Ratings JSONL file not found: {jsonl_path}")
        rows_raw: list[dict[str, Any]] = []
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    rows_raw.append(obj)
        all_jsonl_raters: list[str] = sorted(
            {
                str(k)
                for row in rows_raw
                if isinstance(row.get("ratings"), Mapping)
                for k in row["ratings"]
            }
        )
        for rater_name in all_jsonl_raters:
            sources[rater_name] = []
        for row in rows_raw:
            raw_rmap = row.get("ratings")
            rmap: Mapping[str, Any] = raw_rmap if isinstance(raw_rmap, Mapping) else {}
            for rater_name in all_jsonl_raters:
                target_list = sources[rater_name]
                if isinstance(target_list, list):
                    target_list.append(rmap.get(rater_name))
            pw = row.get("pairwise")
            if isinstance(pw, Mapping):
                ma = str(pw.get("model_a") or "")
                mb = str(pw.get("model_b") or "")
                winner = str(pw.get("winner") or "").lower()
                if ma and mb and ma != mb and winner:
                    out_score = (
                        1.0
                        if winner in {"a", ma.lower()}
                        else (0.0 if winner in {"b", mb.lower()} else 0.5)
                    )
                    matches.append((ma, mb, out_score))

    report = evaluate_judge_agreement(
        sources,
        level=level,
        min_alpha=min_alpha,
        pairwise_matches=matches or None,
        warn_only=warn_only,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_agreement_markdown(report)
    else:
        rendered = render_agreement_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = rendered if rendered.endswith("\n") else rendered + "\n"
        output.write_text(payload, encoding="utf-8")
    else:
        print(rendered)

    return 0 if report.passed else 1

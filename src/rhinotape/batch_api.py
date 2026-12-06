"""OpenAI & Anthropic Batch API JSONL exporter and result cassette importer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    RecordedRequest,
    RecordedResponse,
    TapeNotFoundError,
)
from rhinotape.parsers import parse_llm_interaction
from rhinotape.scrubbing import fingerprint_request
from rhinotape.sqlite_store import SQLiteCassetteStore

__all__ = [
    "BatchExportSummary",
    "export_batch_requests",
    "import_openai_batch_jsonl",
]

SUPPORTED_BATCH_FORMATS = ("openai", "anthropic")
_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


@dataclass(frozen=True)
class BatchExportSummary:
    """Cost & volume summary for exported Batch API request JSONL."""

    format: str
    request_count: int
    sync_cost_usd: float
    estimated_batch_cost_usd: float
    estimated_savings_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "request_count": self.request_count,
            "sync_cost_usd": round(self.sync_cost_usd, 8),
            "estimated_batch_cost_usd": round(self.estimated_batch_cost_usd, 8),
            "estimated_savings_usd": round(self.estimated_savings_usd, 8),
        }


def _collect_cassettes(
    target: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    target_path = Path(target)
    if not target_path.exists():
        raise TapeNotFoundError(f"Batch export target not found: {target_path}")
    if target_path.is_file() and target_path.suffix.lower() in _SQLITE_SUFFIXES:
        with SQLiteCassetteStore(target_path, encryption_key=encryption_key) as store:
            return [store.load(k) for k in store.list_keys()]
    if target_path.is_file():
        return [Cassette.load(target_path, encryption_key=encryption_key)]
    return [
        Cassette.load(fpath, encryption_key=encryption_key)
        for fpath in iter_cassette_files(target_path)
    ]


def export_batch_requests(
    target: Cassette | str | Path,
    output_path: str | Path,
    *,
    fmt: str = "openai",
    custom_id_prefix: str = "req",
    encryption_key: str | bytes | None = None,
) -> BatchExportSummary:
    """Export recorded cassette requests as OpenAI or Anthropic Batch API JSONL."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in SUPPORTED_BATCH_FORMATS:
        opts = ", ".join(SUPPORTED_BATCH_FORMATS)
        raise ValueError(f"Unsupported batch format {fmt!r}; expected one of: {opts}")

    cassettes = _collect_cassettes(target, encryption_key=encryption_key)
    out_lines: list[str] = []
    sync_cost = 0.0
    seq = 0

    for cas in cassettes:
        for inter in cas.interactions:
            req_body = inter.request.body
            if not isinstance(req_body, dict):
                continue
            cid = f"{custom_id_prefix}-{seq:05d}"
            seq += 1

            raw_cost = inter.llm.estimated_cost_usd
            if math.isfinite(raw_cost) and raw_cost >= 0.0:
                sync_cost += raw_cost

            if norm_fmt == "openai":
                if "stream" in req_body or "stream_options" in req_body:
                    body_out: dict[str, Any] = {
                        k: v for k, v in req_body.items() if k not in {"stream", "stream_options"}
                    }
                else:
                    body_out = req_body
                url_path = urlsplit(inter.request.url).path or "/v1/chat/completions"
                record: dict[str, Any] = {
                    "custom_id": cid,
                    "method": inter.request.method.upper(),
                    "url": url_path,
                    "body": body_out,
                }
            else:
                if (
                    "stream" in req_body
                    or "stream_options" in req_body
                    or "max_tokens" not in req_body
                ):
                    body_out = {
                        k: v for k, v in req_body.items() if k not in {"stream", "stream_options"}
                    }
                    if "max_tokens" not in body_out:
                        body_out["max_tokens"] = 1024
                else:
                    body_out = req_body
                record = {
                    "custom_id": cid,
                    "params": body_out,
                }
            out_lines.append(json.dumps(record, ensure_ascii=False))

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = ("\n".join(out_lines) + "\n") if out_lines else ""
    dest.write_text(payload, encoding="utf-8")

    batch_cost = round(sync_cost * 0.5, 8)
    savings = round(sync_cost - batch_cost, 8)
    return BatchExportSummary(
        format=norm_fmt,
        request_count=seq,
        sync_cost_usd=round(sync_cost, 8),
        estimated_batch_cost_usd=batch_cost,
        estimated_savings_usd=savings,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or not path.is_file():
        raise TapeNotFoundError(f"Batch JSONL file not found: {path}")
    items: list[dict[str, Any]] = []
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CorruptCassetteError(f"Failed to read batch JSONL {path}: {exc}") from exc

    for lineno, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CorruptCassetteError(
                f"Malformed JSON in {path} line {lineno}: {exc.msg}"
            ) from exc
        if not isinstance(obj, dict):
            raise CorruptCassetteError(f"Expected JSON object in {path} line {lineno}.")
        items.append(obj)
    return items


def import_openai_batch_jsonl(
    requests_jsonl: str | Path,
    results_jsonl: str | Path,
    output_cassette: str | Path | None = None,
) -> Cassette:
    """Rehydrate a replayable rhinotape Cassette from OpenAI Batch input + output JSONL."""
    req_rows = _read_jsonl(Path(requests_jsonl))
    res_rows = _read_jsonl(Path(results_jsonl))

    req_by_id: dict[str, dict[str, Any]] = {}
    for row in req_rows:
        cid = row.get("custom_id")
        if isinstance(cid, str) and cid:
            req_by_id[cid] = row

    interactions: list[Interaction] = []
    for res in res_rows:
        cid = res.get("custom_id")
        if not isinstance(cid, str) or cid not in req_by_id:
            continue
        req_row = req_by_id[cid]
        method = str(req_row.get("method") or "POST").upper()
        raw_url = str(req_row.get("url") or "/v1/chat/completions")
        norm_url = raw_url if raw_url.startswith("/") else f"/{raw_url}"
        full_url = (
            raw_url
            if raw_url.startswith(("http://", "https://"))
            else f"https://api.openai.com{norm_url}"
        )
        req_body = req_row.get("body")

        resp_wrapper = res.get("response")
        if isinstance(resp_wrapper, dict):
            status_code = int(resp_wrapper.get("status_code") or 200)
            resp_body = resp_wrapper.get("body")
        else:
            status_code = 500
            resp_body = res.get("error") or {"error": {"message": "Batch request failed"}}

        fp = fingerprint_request(method, full_url, req_body)
        llm = parse_llm_interaction(
            url=full_url,
            request_body=req_body,
            response_body=resp_body,
            content_type="application/json",
        )
        resp_enc = (
            "json"
            if isinstance(resp_body, (dict, list))
            else "empty"
            if resp_body is None
            else "text"
        )
        interactions.append(
            Interaction(
                request=RecordedRequest(
                    method=method,
                    url=full_url,
                    headers={"content-type": "application/json"},
                    body=req_body,
                    fingerprint=fp,
                    body_encoding="json" if isinstance(req_body, (dict, list)) else "text",
                ),
                response=RecordedResponse(
                    status_code=status_code,
                    headers={"content-type": "application/json"},
                    body=resp_body,
                    body_encoding=resp_enc,
                ),
                latency_ms=0.0,
                llm=llm,
            )
        )

    dest_path = (
        Path(output_cassette) if output_cassette is not None else Path("batch_imported.tape.json")
    )
    cas = Cassette(path=dest_path, interactions=interactions)
    if output_cassette is not None:
        cas.save()
    return cas


def run_batch_cli(
    action: str,
    *,
    target: Path | None = None,
    output: Path | None = None,
    fmt: str = "openai",
    prefix: str = "req",
    requests_jsonl: Path | None = None,
    results_jsonl: Path | None = None,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape batch export|import` CLI subcommands."""
    if action == "export":
        if target is None or output is None:
            raise ValueError("Target and -o/--output are required for `batch export`.")
        summary = export_batch_requests(
            target,
            output,
            fmt=fmt,
            custom_id_prefix=prefix,
            encryption_key=encryption_key,
        )
        if as_json:
            print(json.dumps(summary.to_dict(), indent=2))
        else:
            print(
                f"Exported {summary.request_count} {summary.format} batch request(s) -> {output} "
                f"(est. savings ${summary.estimated_savings_usd:.6f})"
            )
        return 0

    if action == "import":
        if requests_jsonl is None or results_jsonl is None or output is None:
            raise ValueError(
                "requests_jsonl, results_jsonl, and -o/--output are required for `batch import`."
            )
        cas = import_openai_batch_jsonl(requests_jsonl, results_jsonl, output_cassette=output)
        if as_json:
            print(json.dumps(cas.stats(), indent=2))
        else:
            print(f"Imported {len(cas.interactions)} batch interaction(s) -> {output}")
        return 0

    raise ValueError(f"Unknown batch action: {action!r}")

"""Bidirectional evaluation and VCR ecosystem bridges (Promptfoo, LangSmith, Langfuse, VCR.py)."""

from __future__ import annotations

import base64
import http
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.importers import _build_imported_interaction, _get_header_ci
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.parsers import split_sse_chunks
from rhinotape.scrubbing import decode_body_with_encoding

__all__ = [
    "EvalBridgeSummary",
    "SUPPORTED_BRIDGE_FORMATS",
    "export_to_langsmith_jsonl",
    "export_to_promptfoo",
    "export_to_vcrpy",
    "import_from_vcrpy",
    "render_promptfoo_yaml",
]

SUPPORTED_BRIDGE_FORMATS: tuple[str, ...] = (
    "promptfoo",
    "langsmith",
    "langfuse",
    "vcrpy",
)


@dataclass(frozen=True)
class EvalBridgeSummary:
    """Summary of an evaluation/cassette ecosystem export or import operation."""

    format: str
    records_count: int
    source_interactions: int
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to a JSON-compatible dict."""
        return {
            "format": self.format,
            "records_count": self.records_count,
            "source_interactions": self.source_interactions,
            "output_path": self.output_path,
        }


def _coerce_cassettes(
    cassettes: Cassette | Sequence[Cassette] | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(cassettes, Cassette):
        return [cassettes]
    if isinstance(cassettes, (Path, str)):
        path = Path(cassettes)
        if not path.exists():
            raise TapeNotFoundError(f"Bridge target not found: {path}")
        if path.is_file():
            return [Cassette.load(path, encryption_key=encryption_key)]
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        return [Cassette.load(f, encryption_key=encryption_key) for f in files]
    result = list(cassettes)
    for idx, item in enumerate(result):
        if not isinstance(item, Cassette):
            raise TypeError(
                f"Expected Sequence[Cassette], got {type(item).__name__} at index {idx}"
            )
    return result


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    return ""


def _extract_prompt_and_messages(inter: Interaction) -> tuple[str, list[dict[str, Any]]]:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ("", [])

    normalized_messages: list[dict[str, Any]] = []
    system_val = body.get("system")
    if isinstance(system_val, str) and system_val.strip():
        normalized_messages.append({"role": "system", "content": system_val})
    elif isinstance(system_val, list):
        sys_txt = _content_to_text(system_val)
        if sys_txt:
            normalized_messages.append({"role": "system", "content": sys_txt})

    raw_msgs = body.get("messages")
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if isinstance(msg, Mapping):
                role = str(msg.get("role") or "user")
                text = _content_to_text(msg.get("content"))
                normalized_messages.append({"role": role, "content": text})
    elif isinstance(body.get("contents"), list):
        for entry in body["contents"]:
            if isinstance(entry, Mapping):
                role = str(entry.get("role") or "user")
                text = _content_to_text(entry.get("parts"))
                normalized_messages.append({"role": role, "content": text})
    elif isinstance(body.get("input"), str):
        normalized_messages.append({"role": "user", "content": body["input"]})
    elif isinstance(body.get("prompt"), str):
        normalized_messages.append({"role": "user", "content": body["prompt"]})

    latest_user = ""
    for msg in reversed(normalized_messages):
        if msg.get("role") == "user" and str(msg.get("content") or "").strip():
            latest_user = str(msg["content"])
            break
    if not latest_user and normalized_messages:
        latest_user = str(normalized_messages[-1].get("content") or "")

    return (latest_user, normalized_messages)


def export_to_promptfoo(
    cassettes: Cassette | Sequence[Cassette],
    *,
    min_similarity: float = 0.8,
    include_cost_assert: bool = True,
) -> dict[str, Any]:
    """Export LLM cassette turns into a Promptfoo evaluation configuration dict."""
    sim_obj: object = min_similarity
    if (
        isinstance(sim_obj, bool)
        or not isinstance(sim_obj, (int, float))
        or not (0.0 <= float(sim_obj) <= 1.0)
    ):
        raise ValueError("min_similarity must be between 0.0 and 1.0")

    cas_list = _coerce_cassettes(cassettes)
    providers: list[str] = []
    seen_providers: set[str] = set()
    tests: list[dict[str, Any]] = []

    turn_idx = 0
    for cas in cas_list:
        for inter in cas.interactions:
            summary = inter.llm
            prompt_text, _ = _extract_prompt_and_messages(inter)
            reply_text = summary.text or ""
            if not prompt_text and not reply_text and not summary.tool_calls:
                turn_idx += 1
                continue

            prov_name = (
                f"{summary.provider}:{summary.model}"
                if summary.provider != "unknown" and summary.model
                else (summary.model or summary.provider)
            )
            if prov_name and prov_name != "unknown" and prov_name not in seen_providers:
                seen_providers.add(prov_name)
                providers.append(prov_name)

            assertions: list[dict[str, Any]] = []
            stripped_reply = reply_text.strip()
            if stripped_reply.startswith(("{", "[")):
                try:
                    parsed_reply = json.loads(stripped_reply)
                except json.JSONDecodeError:
                    parsed_reply = None
                if isinstance(parsed_reply, (dict, list)):
                    assertions.append({"type": "is-json"})

            if stripped_reply:
                first_line = stripped_reply.splitlines()[0].strip()
                snippet = first_line[:60] if first_line else stripped_reply[:60]
                assertions.append({"type": "icontains", "value": snippet})

            for tc in summary.tool_calls:
                assertions.append({"type": "contains", "value": tc.name})

            if include_cost_assert and summary.estimated_cost_usd > 0.0:
                assertions.append(
                    {
                        "type": "cost",
                        "threshold": round(summary.estimated_cost_usd * 1.5, 6),
                    }
                )

            tests.append(
                {
                    "vars": {"prompt": prompt_text},
                    "assert": assertions,
                    "metadata": {
                        "provider": summary.provider,
                        "model": summary.model,
                        "turn_index": turn_idx,
                        "min_similarity": round(float(sim_obj), 4),
                    },
                }
            )
            turn_idx += 1

    if not providers:
        providers = ["openai:gpt-4o"]

    return {
        "description": "Exported rhinotape evaluation suite",
        "prompts": ["{{prompt}}"],
        "providers": providers,
        "tests": tests,
    }


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return json.dumps(value, allow_nan=False)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    return json.dumps(str(value), ensure_ascii=False)


def _yaml_key(key: str) -> str:
    if key and all(ch.isalnum() or ch in "_-" for ch in key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _emit_yaml_lines(obj: Any, indent: int) -> list[str]:
    prefix = " " * indent
    if isinstance(obj, Mapping):
        if not obj:
            return [f"{prefix}{{}}"]
        lines: list[str] = []
        for k, v in obj.items():
            key_str = _yaml_key(str(k))
            if isinstance(v, Mapping):
                if not v:
                    lines.append(f"{prefix}{key_str}: {{}}")
                else:
                    lines.append(f"{prefix}{key_str}:")
                    lines.extend(_emit_yaml_lines(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{prefix}{key_str}: []")
                else:
                    lines.append(f"{prefix}{key_str}:")
                    lines.extend(_emit_yaml_lines(v, indent + 2))
            else:
                lines.append(f"{prefix}{key_str}: {_yaml_scalar(v)}")
        return lines

    if isinstance(obj, list):
        if not obj:
            return [f"{prefix}[]"]
        lines = []
        for item in obj:
            if isinstance(item, Mapping):
                if not item:
                    lines.append(f"{prefix}- {{}}")
                else:
                    items = list(item.items())
                    first_k, first_v = items[0]
                    first_key_str = _yaml_key(str(first_k))
                    if isinstance(first_v, Mapping) and first_v:
                        lines.append(f"{prefix}- {first_key_str}:")
                        lines.extend(_emit_yaml_lines(first_v, indent + 4))
                    elif isinstance(first_v, list) and first_v:
                        lines.append(f"{prefix}- {first_key_str}:")
                        lines.extend(_emit_yaml_lines(first_v, indent + 4))
                    elif isinstance(first_v, Mapping):
                        lines.append(f"{prefix}- {first_key_str}: {{}}")
                    elif isinstance(first_v, list):
                        lines.append(f"{prefix}- {first_key_str}: []")
                    else:
                        lines.append(f"{prefix}- {first_key_str}: {_yaml_scalar(first_v)}")
                    for rem_k, rem_v in items[1:]:
                        lines.extend(_emit_yaml_lines({rem_k: rem_v}, indent + 2))
            elif isinstance(item, list):
                if not item:
                    lines.append(f"{prefix}- []")
                else:
                    lines.append(f"{prefix}-")
                    lines.extend(_emit_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{prefix}- {_yaml_scalar(item)}")
        return lines

    return [f"{prefix}{_yaml_scalar(obj)}"]


def render_promptfoo_yaml(payload: Mapping[str, Any]) -> str:
    """Serialize a Promptfoo config dict as deterministic valid YAML 1.2."""
    return "\n".join(_emit_yaml_lines(payload, 0)) + "\n"


def export_to_langsmith_jsonl(
    cassettes: Cassette | Sequence[Cassette],
    *,
    dialect: str = "langsmith",
) -> str:
    """Export LLM cassette turns as LangSmith or Langfuse evaluation JSONL."""
    norm_dialect = dialect.strip().lower()
    if norm_dialect not in {"langsmith", "langfuse"}:
        raise ValueError(f"Unsupported dialect {dialect!r}; expected 'langsmith' or 'langfuse'.")

    cas_list = _coerce_cassettes(cassettes)
    lines: list[str] = []
    for cas in cas_list:
        for idx, inter in enumerate(cas.interactions):
            summary = inter.llm
            prompt_text, messages = _extract_prompt_and_messages(inter)
            reply_text = summary.text or ""
            if not prompt_text and not reply_text and not summary.tool_calls:
                continue

            tools_out = [{"name": tc.name, "arguments": tc.arguments} for tc in summary.tool_calls]
            meta = {
                "cassette": str(cas.path),
                "turn_index": idx,
                "provider": summary.provider,
                "model": summary.model,
                "latency_ms": inter.latency_ms,
                "estimated_cost_usd": summary.estimated_cost_usd,
                "input_tokens": summary.usage.input_tokens,
                "output_tokens": summary.usage.output_tokens,
            }
            inputs_obj = {"prompt": prompt_text, "messages": messages}
            outputs_obj = {"output": reply_text, "tool_calls": tools_out}
            if norm_dialect == "langsmith":
                rec: dict[str, Any] = {
                    "inputs": inputs_obj,
                    "outputs": outputs_obj,
                    "metadata": meta,
                }
            else:
                rec = {
                    "input": inputs_obj,
                    "expectedOutput": outputs_obj,
                    "metadata": meta,
                }
            lines.append(json.dumps(rec, ensure_ascii=False))

    return ("\n".join(lines) + "\n") if lines else ""


def _serialize_vcr_request_body(body: Any, body_encoding: str) -> str | None:
    if body is None and body_encoding == "empty":
        return None
    if isinstance(body, (dict, list)):
        return json.dumps(body, ensure_ascii=False)
    return str(body)


def _serialize_vcr_response_body(inter: Interaction) -> str:
    resp = inter.response
    if resp.stream_chunks is not None:
        return "".join(resp.stream_chunks)
    if resp.body is None and resp.body_encoding == "empty":
        return ""
    if isinstance(resp.body, (dict, list)):
        return json.dumps(resp.body, ensure_ascii=False)
    return str(resp.body)


def export_to_vcrpy(cassette: Cassette) -> dict[str, Any]:
    """Export a Cassette to a VCR.py v1-compatible dict."""
    vcr_interactions: list[dict[str, Any]] = []
    for inter in cassette.interactions:
        code = inter.response.status_code
        try:
            phrase = http.HTTPStatus(code).phrase
        except ValueError:
            phrase = ""

        req_headers = {k: [str(v)] for k, v in inter.request.headers.items()}
        resp_headers = {k: [str(v)] for k, v in inter.response.headers.items()}
        vcr_interactions.append(
            {
                "request": {
                    "method": inter.request.method,
                    "uri": inter.request.url,
                    "body": _serialize_vcr_request_body(
                        inter.request.body, inter.request.body_encoding
                    ),
                    "headers": req_headers,
                },
                "response": {
                    "status": {"code": code, "message": phrase},
                    "headers": resp_headers,
                    "body": {"string": _serialize_vcr_response_body(inter)},
                },
            }
        )
    return {"version": 1, "interactions": vcr_interactions}


def _flatten_vcr_headers(raw_headers: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(raw_headers, Mapping):
        return out
    for k, v in raw_headers.items():
        if isinstance(v, list):
            joined = ", ".join(str(x) for x in v)
            out[str(k)] = joined
        elif v is not None:
            out[str(k)] = str(v)
    return out


def _decode_vcr_body(raw_val: Any) -> Any:
    if raw_val is None or raw_val == "":
        return (None, "empty")
    if isinstance(raw_val, (dict, list)):
        return (raw_val, "json")
    if isinstance(raw_val, bytes):
        return decode_body_with_encoding(raw_val)
    if isinstance(raw_val, str):
        return decode_body_with_encoding(raw_val.encode("utf-8"))
    return (str(raw_val), "text")


def import_from_vcrpy(
    raw: str | bytes | Mapping[str, Any],
    *,
    output_path: Path | None = None,
) -> Cassette:
    """Import a VCR.py v1 JSON cassette payload into a rhinotape Cassette."""
    if isinstance(raw, Mapping):
        payload: Any = dict(raw)
    else:
        if isinstance(raw, bytes):
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"VCR cassette bytes are not valid UTF-8: {exc}") from exc
        elif isinstance(raw, str):
            text = raw
        else:
            raise TypeError(f"Expected str, bytes, or Mapping, got {type(raw).__name__}")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid VCR.py JSON payload: {exc}") from exc

    if not isinstance(payload, Mapping):
        raise ValueError("VCR.py cassette root payload must be a mapping.")

    version: object = payload.get("version", 1)
    if isinstance(version, bool) or version != 1:
        raise ValueError(f"Unsupported VCR.py cassette version {version!r}; expected 1.")

    raw_interactions = payload.get("interactions")
    if not isinstance(raw_interactions, list):
        raise ValueError("VCR.py cassette payload missing 'interactions' list.")

    interactions: list[Interaction] = []
    for idx, entry in enumerate(raw_interactions):
        if not isinstance(entry, Mapping):
            raise ValueError(f"VCR interaction at index {idx} must be a mapping.")
        req_obj = entry.get("request")
        resp_obj = entry.get("response")
        if not isinstance(req_obj, Mapping) or not isinstance(resp_obj, Mapping):
            raise ValueError(f"VCR interaction {idx} missing 'request' or 'response' mapping.")

        method = str(req_obj.get("method") or "GET").upper()
        url = str(req_obj.get("uri") or req_obj.get("url") or "")
        if not url:
            raise ValueError(f"VCR interaction {idx} missing request URI.")
        req_headers = _flatten_vcr_headers(req_obj.get("headers"))
        req_body, req_encoding = _decode_vcr_body(req_obj.get("body"))

        status_obj = resp_obj.get("status")
        if isinstance(status_obj, Mapping):
            raw_code = status_obj.get("code", 200)
        elif isinstance(status_obj, int) and not isinstance(status_obj, bool):
            raw_code = status_obj
        else:
            raw_code = 200
        if isinstance(raw_code, bool) or not isinstance(raw_code, int):
            raise ValueError(f"VCR interaction {idx} has invalid status code {raw_code!r}.")

        resp_headers = _flatten_vcr_headers(resp_obj.get("headers"))
        content_type = _get_header_ci(resp_headers, "content-type", "").lower()

        raw_resp_body = resp_obj.get("body")
        stream_chunks: tuple[str, ...] | None = None
        resp_body: Any = None
        resp_encoding = "empty"

        if isinstance(raw_resp_body, Mapping):
            body_text_val = raw_resp_body.get("string")
            if isinstance(body_text_val, bytes):
                body_str = body_text_val.decode("utf-8", errors="replace")
            elif isinstance(body_text_val, str):
                body_str = body_text_val
            elif body_text_val is None and "base64_string" in raw_resp_body:
                b64_raw = str(raw_resp_body["base64_string"])
                decoded_b64 = base64.b64decode(b64_raw)
                resp_body, resp_encoding = decode_body_with_encoding(decoded_b64)
                body_str = ""
            else:
                body_str = "" if body_text_val is None else str(body_text_val)
        elif isinstance(raw_resp_body, str):
            body_str = raw_resp_body
        else:
            body_str = ""

        if "text/event-stream" in content_type and body_str:
            chunks = split_sse_chunks(body_str)
            stream_chunks = tuple(chunks) if chunks else (body_str,)
            resp_encoding = "stream"
        elif body_str and resp_body is None:
            resp_body, resp_encoding = decode_body_with_encoding(body_str.encode("utf-8"))

        interactions.append(
            _build_imported_interaction(
                method=method,
                url=url,
                req_headers=req_headers,
                req_body=req_body,
                req_encoding=req_encoding,
                status_code=raw_code,
                resp_headers=resp_headers,
                resp_body=resp_body,
                resp_encoding=resp_encoding,
                stream_chunks=stream_chunks,
                latency_ms=0.0,
                redact_pii=False,
                custom_pricing=None,
            )
        )

    dest = output_path if output_path is not None else Path("imported.tape.json")
    return Cassette(path=dest, interactions=interactions, metadata={"imported_from": "vcrpy"})


def run_eval_bridge_cli(
    bridge_action: str,
    target: Path,
    *,
    fmt: str = "promptfoo",
    output: Path | None = None,
    min_similarity: float = 0.8,
    include_cost_assert: bool = True,
    as_json: bool = False,
    encryption_key: str | None = None,
) -> int:
    """Execute evaluation ecosystem bridge export/import via CLI."""
    if bridge_action == "export":
        cassettes = _coerce_cassettes(target, encryption_key=encryption_key)
        total_interactions = sum(len(c.interactions) for c in cassettes)
        norm_fmt = fmt.strip().lower()

        if norm_fmt == "promptfoo":
            cfg = export_to_promptfoo(
                cassettes,
                min_similarity=min_similarity,
                include_cost_assert=include_cost_assert,
            )
            rendered = render_promptfoo_yaml(cfg)
            records_count = len(cfg["tests"])
        elif norm_fmt == "promptfoo-json":
            cfg = export_to_promptfoo(
                cassettes,
                min_similarity=min_similarity,
                include_cost_assert=include_cost_assert,
            )
            rendered = json.dumps(cfg, indent=2, ensure_ascii=False)
            records_count = len(cfg["tests"])
        elif norm_fmt in {"langsmith", "langfuse"}:
            rendered = export_to_langsmith_jsonl(cassettes, dialect=norm_fmt)
            records_count = len([ln for ln in rendered.splitlines() if ln.strip()])
        elif norm_fmt == "vcrpy":
            merged_interactions = [i for c in cassettes for i in c.interactions]
            merged = Cassette(path=target, interactions=merged_interactions)
            vcr_dict = export_to_vcrpy(merged)
            rendered = json.dumps(vcr_dict, indent=2, ensure_ascii=False)
            records_count = len(vcr_dict["interactions"])
        else:
            raise ValueError(f"Unsupported export format {fmt!r}")

        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            payload_str = rendered if rendered.endswith("\n") else rendered + "\n"
            output.write_text(payload_str, encoding="utf-8")
            if as_json:
                summary = EvalBridgeSummary(
                    format=norm_fmt,
                    records_count=records_count,
                    source_interactions=total_interactions,
                    output_path=str(output),
                )
                print(json.dumps(summary.to_dict(), indent=2))
            else:
                print(f"Exported {records_count} {norm_fmt} record(s) -> {output}.")
        elif as_json and norm_fmt == "promptfoo":
            cfg_out = export_to_promptfoo(
                cassettes,
                min_similarity=min_similarity,
                include_cost_assert=include_cost_assert,
            )
            print(json.dumps(cfg_out, indent=2, ensure_ascii=False))
        else:
            print(rendered, end="" if rendered.endswith("\n") else "\n")
        return 0

    if bridge_action == "import-vcr":
        if not target.exists() or not target.is_file():
            raise TapeNotFoundError(f"VCR.py cassette file not found: {target}")
        raw_text = target.read_text(encoding="utf-8")
        dest = output if output is not None else target.with_suffix(".tape.json")
        imported = import_from_vcrpy(raw_text, output_path=dest)
        imported.save()
        summary = EvalBridgeSummary(
            format="vcrpy",
            records_count=len(imported.interactions),
            source_interactions=len(imported.interactions),
            output_path=str(dest),
        )
        if as_json:
            print(json.dumps(summary.to_dict(), indent=2))
        else:
            print(f"Imported {len(imported.interactions)} interaction(s) from {target} -> {dest}.")
        return 0

    raise ValueError(f"Unknown eval-bridge action {bridge_action!r}.")

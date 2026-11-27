"""OpenAPI 3.1.0 JSON Schema inference and API contract generator from cassettes."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError

__all__ = [
    "OPENAPI_SPEC_VERSION",
    "generate_openapi_spec",
    "infer_schema_from_samples",
    "render_openapi_json",
]

OPENAPI_SPEC_VERSION = "3.1.0"
_OP_ID_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9]+")


def _sample_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def infer_schema_from_samples(samples: Sequence[Any]) -> dict[str, Any]:
    """Infer an OpenAPI 3.1.0 / JSON Schema Draft 2020-12 object from sample values."""
    if not samples:
        return {}

    by_kind: dict[str, list[Any]] = defaultdict(list)
    for item in samples:
        by_kind[_sample_kind(item)].append(item)

    if "integer" in by_kind and "number" in by_kind:
        by_kind["number"].extend(by_kind.pop("integer"))

    variants: list[dict[str, Any]] = []
    for kind in sorted(by_kind):
        vals = by_kind[kind]
        if kind == "object":
            dict_vals = [v for v in vals if isinstance(v, dict)]
            all_keys = sorted({str(k) for d in dict_vals for k in d})
            key_sets = [{str(k) for k in d} for d in dict_vals]
            required = sorted(set.intersection(*key_sets)) if key_sets else []
            props: dict[str, Any] = {}
            for k in all_keys:
                k_samples = [d[k] for d in dict_vals if k in d]
                props[k] = infer_schema_from_samples(k_samples)
            obj_schema: dict[str, Any] = {"type": "object", "properties": props}
            if required:
                obj_schema["required"] = required
            variants.append(obj_schema)
        elif kind == "array":
            flat_items = [elem for seq in vals if isinstance(seq, list) for elem in seq]
            arr_schema: dict[str, Any] = {"type": "array"}
            if flat_items:
                arr_schema["items"] = infer_schema_from_samples(flat_items)
            variants.append(arr_schema)
        else:
            variants.append({"type": kind})

    if len(variants) == 1:
        return variants[0]
    if all(set(v.keys()) == {"type"} and isinstance(v["type"], str) for v in variants):
        return {"type": [str(v["type"]) for v in variants]}
    return {"anyOf": variants}


def _load_interactions(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    encryption_key: str | None = None,
) -> list[Interaction]:
    if isinstance(target, Cassette):
        return list(target.interactions)
    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.exists():
            raise TapeNotFoundError(f"Cassette target not found: {path}")
        if path.is_file():
            return list(Cassette.load(path, encryption_key=encryption_key).interactions)
        files = sorted(iter_cassette_files(path))
        if not files:
            raise TapeNotFoundError(f"No cassette files found under {path}")
        merged: list[Interaction] = []
        for fpath in files:
            merged.extend(Cassette.load(fpath, encryption_key=encryption_key).interactions)
        return merged
    return list(target)


def _make_operation_id(method: str, path: str) -> str:
    slug = _OP_ID_SANITIZE_RE.sub("_", path.strip("/")).strip("_") or "root"
    return f"{method.lower()}_{slug}"


def generate_openapi_spec(
    target: Cassette | Path | str | Sequence[Interaction],
    *,
    title: str = "Recorded LLM & Agent API",
    version: str = "1.0.0",
    server_url: str | None = None,
    encryption_key: str | None = None,
) -> dict[str, Any]:
    """Synthesize an OpenAPI 3.1.0 specification from recorded HTTP/LLM interactions."""
    interactions = _load_interactions(target, encryption_key=encryption_key)
    servers_seen: list[str] = []
    if server_url:
        servers_seen.append(server_url)

    security_schemes: dict[str, dict[str, Any]] = {}
    grouped: dict[tuple[str, str], list[Interaction]] = defaultdict(list)

    for inter in interactions:
        parsed = urlsplit(inter.request.url)
        if not server_url and parsed.scheme and parsed.netloc:
            origin = f"{parsed.scheme}://{parsed.netloc}"
            if origin not in servers_seen:
                servers_seen.append(origin)
        path_str = parsed.path or "/"
        grouped[(path_str, inter.request.method.lower())].append(inter)

        for hk, hv in inter.request.headers.items():
            low = hk.lower().strip()
            if low == "authorization" and hv.lower().startswith("bearer "):
                security_schemes["bearerAuth"] = {"type": "http", "scheme": "bearer"}
            elif low == "x-api-key":
                security_schemes["apiKeyAuth"] = {
                    "type": "apiKey",
                    "in": "header",
                    "name": "x-api-key",
                }

    paths: dict[str, dict[str, Any]] = {}
    for (path_str, method_low), group in sorted(grouped.items()):
        query_keys = sorted(
            {qk for inter in group for qk in parse_qs(urlsplit(inter.request.url).query).keys()}
        )
        req_json_samples = [
            inter.request.body
            for inter in group
            if inter.request.body is not None and isinstance(inter.request.body, (dict, list))
        ]
        req_text_samples = [
            inter.request.body
            for inter in group
            if inter.request.body is not None and isinstance(inter.request.body, str)
        ]

        op_security: list[dict[str, list[str]]] = []
        for inter in group:
            for hk, hv in inter.request.headers.items():
                low = hk.lower().strip()
                if low == "authorization" and hv.lower().startswith("bearer "):
                    if {"bearerAuth": []} not in op_security:
                        op_security.append({"bearerAuth": []})
                elif low == "x-api-key":
                    if {"apiKeyAuth": []} not in op_security:
                        op_security.append({"apiKeyAuth": []})

        responses: dict[str, dict[str, Any]] = {}
        by_status: dict[str, list[Interaction]] = defaultdict(list)
        for inter in group:
            by_status[str(inter.response.status_code)].append(inter)

        for code_str, resp_group in sorted(by_status.items()):
            content_map: dict[str, dict[str, Any]] = {}
            stream_items = [i for i in resp_group if i.response.stream_chunks is not None]
            json_items = [
                i.response.body
                for i in resp_group
                if i.response.stream_chunks is None and isinstance(i.response.body, (dict, list))
            ]
            text_items = [
                i.response.body
                for i in resp_group
                if i.response.stream_chunks is None and isinstance(i.response.body, str)
            ]
            if stream_items:
                content_map["text/event-stream"] = {"schema": {"type": "string"}}
            if json_items:
                content_map["application/json"] = {"schema": infer_schema_from_samples(json_items)}
            if text_items and not json_items:
                content_map["text/plain"] = {"schema": {"type": "string"}}

            resp_entry: dict[str, Any] = {"description": f"HTTP {code_str} response"}
            if content_map:
                resp_entry["content"] = content_map
            responses[code_str] = resp_entry

        if not responses:
            responses["200"] = {"description": "OK"}

        op_obj: dict[str, Any] = {
            "operationId": _make_operation_id(method_low, path_str),
            "summary": f"{method_low.upper()} {path_str}",
            "responses": responses,
        }
        if query_keys:
            op_obj["parameters"] = [
                {"name": qk, "in": "query", "required": False, "schema": {"type": "string"}}
                for qk in query_keys
            ]
        if req_json_samples:
            op_obj["requestBody"] = {
                "required": True,
                "content": {
                    "application/json": {"schema": infer_schema_from_samples(req_json_samples)}
                },
            }
        elif req_text_samples:
            op_obj["requestBody"] = {
                "required": True,
                "content": {"text/plain": {"schema": {"type": "string"}}},
            }
        if op_security:
            op_obj["security"] = op_security

        paths.setdefault(path_str, {})[method_low] = op_obj

    spec: dict[str, Any] = {
        "openapi": OPENAPI_SPEC_VERSION,
        "info": {"title": title, "version": version},
        "servers": [{"url": u} for u in servers_seen],
        "paths": paths,
    }
    if security_schemes:
        spec["components"] = {"securitySchemes": security_schemes}
    return spec


def render_openapi_json(spec: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize an OpenAPI 3.1.0 specification dictionary to formatted JSON."""
    return json.dumps(spec, indent=indent, ensure_ascii=False) + "\n"


def run_openapi_cli(
    target: Path,
    *,
    title: str = "Recorded LLM & Agent API",
    spec_version: str = "1.0.0",
    server_url: str | None = None,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape openapi` CLI subcommand."""
    spec = generate_openapi_spec(
        target,
        title=title,
        version=spec_version,
        server_url=server_url,
        encryption_key=encryption_key,
    )
    rendered = render_openapi_json(spec)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0

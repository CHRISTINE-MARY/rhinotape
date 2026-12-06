"""Pure-stdlib JSON Schema validator (Draft 2020-12 / Draft-07 / OpenAPI) for LLM outputs."""

from __future__ import annotations

import functools
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from rhinotape.models import CorruptCassetteError, TapeError, TapeNotFoundError

__all__ = [
    "SchemaValidationIssue",
    "extract_declared_response_schema",
    "load_json_schema",
    "validate_json_schema",
]

_MAX_SCHEMA_BYTES = 10 * 1024 * 1024
_MAX_PATTERN_LEN = 2048
_EMAIL_FMT_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_IPV4_FMT_RE = re.compile(
    r"^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$"
)
_UUID_FMT_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_URI_FMT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://\S+$|^[A-Za-z][A-Za-z0-9+.-]*:\S+$")
_DATE_TIME_FMT_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})$"
)


@dataclass(frozen=True)
class SchemaValidationIssue:
    """Single schema constraint violation with JSONPath location and offending keyword."""

    path: str
    keyword: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "keyword": self.keyword, "message": self.message}


def _reject_nonfinite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed in JSON schema")


def load_json_schema(
    schema: dict[str, Any] | bool | str | Path,
    *,
    base_dir: Path | None = None,
) -> dict[str, Any] | bool:
    """Load and validate a JSON Schema from a dict/bool, inline JSON string, or file path."""
    return _load_json_schema(schema, base_dir=base_dir)


def _load_json_schema(
    schema: dict[str, Any] | bool | str | Path,
    *,
    base_dir: Path | None,
    file_cache: dict[Path, dict[str, Any] | bool] | None = None,
) -> dict[str, Any] | bool:
    if isinstance(schema, bool):
        return schema
    if isinstance(schema, dict):
        return schema
    if isinstance(schema, str):
        stripped = schema.strip()
        if not stripped:
            raise ValueError("JSON schema string or path must not be empty.")
        if stripped.startswith("{") or stripped in {"true", "false"}:
            try:
                loaded = json.loads(stripped, parse_constant=_reject_nonfinite_json)
            except (json.JSONDecodeError, ValueError) as exc:
                raise CorruptCassetteError(f"Invalid inline JSON schema: {exc}") from exc
            if not isinstance(loaded, (dict, bool)):
                raise ValueError(
                    f"JSON schema root must be object or bool, got {type(loaded).__name__}"
                )
            return loaded
        raw_path = Path(stripped)
    elif isinstance(schema, Path):
        raw_path = schema
    else:
        raise TypeError(
            f"schema must be a dict, bool, JSON string, or Path, got {type(schema).__name__}"
        )

    target = raw_path if (raw_path.is_absolute() or base_dir is None) else (base_dir / raw_path)
    cache_key = None
    if file_cache is not None:
        try:
            cache_key = target.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            # Keep the loader's usual error handling for unresolved paths.
            pass
        if cache_key is not None and cache_key in file_cache:
            return file_cache[cache_key]

    if not target.exists() or not target.is_file():
        raise TapeNotFoundError(f"JSON schema file not found: {target}")
    try:
        if target.stat().st_size > _MAX_SCHEMA_BYTES:
            raise CorruptCassetteError(
                f"JSON schema {target} exceeds safety size limit ({_MAX_SCHEMA_BYTES} bytes)."
            )
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TapeError(f"Failed to read JSON schema {target}: {exc}") from exc

    try:
        loaded = json.loads(text, parse_constant=_reject_nonfinite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        raise CorruptCassetteError(f"Malformed JSON schema {target}: {exc}") from exc
    if not isinstance(loaded, (dict, bool)):
        raise ValueError(f"JSON schema {target} must be an object or boolean.")
    if file_cache is not None and cache_key is not None:
        file_cache[cache_key] = loaded
    return loaded


def extract_declared_response_schema(request_body: Any) -> dict[str, Any] | None:
    """Extract an inline structured-output JSON Schema from an OpenAI or Gemini request body."""
    if not isinstance(request_body, dict):
        return None

    # 1. OpenAI Chat Completions: response_format.json_schema.schema
    rf = request_body.get("response_format")
    if isinstance(rf, dict) and str(rf.get("type", "")).lower() == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return dict(js["schema"])

    # 2. OpenAI Responses API: text.format.schema (type == "json_schema")
    text_cfg = request_body.get("text")
    if isinstance(text_cfg, dict):
        fmt = text_cfg.get("format")
        if (
            isinstance(fmt, dict)
            and str(fmt.get("type", "")).lower() == "json_schema"
            and isinstance(fmt.get("schema"), dict)
        ):
            return dict(fmt["schema"])

    # 3. Google Gemini / Vertex: generationConfig.responseSchema / response_schema
    for cfg_key in ("generationConfig", "generation_config"):
        gen_cfg = request_body.get(cfg_key)
        if isinstance(gen_cfg, dict):
            for sch_key in ("responseSchema", "response_schema"):
                cand = gen_cfg.get(sch_key)
                if isinstance(cand, dict):
                    return dict(cand)
    return None


def _is_json_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_json_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _matches_type(value: Any, json_type: str) -> bool:
    norm = json_type.strip().lower()
    if norm == "string":
        return isinstance(value, str)
    if norm == "integer":
        return _is_json_int(value)
    if norm == "number":
        return _is_json_number(value)
    if norm == "boolean":
        return isinstance(value, bool)
    if norm == "array":
        return isinstance(value, list)
    if norm == "object":
        return isinstance(value, dict)
    if norm == "null":
        return value is None
    raise ValueError(f"Unsupported JSON Schema type: {json_type!r}")


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if _is_json_number(a) and _is_json_number(b):
        return (
            float(a) == float(b) if isinstance(a, float) or isinstance(b, float) else bool(a == b)
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and bool(a == b)


def _canonical_json_key(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"bool:{value}"
    if _is_json_int(value):
        return f"num:{value}"
    if isinstance(value, float):
        if value.is_integer():
            return f"num:{int(value)}"
        return f"num:{value!r}"
    if isinstance(value, str):
        return f"str:{json.dumps(value)}"
    if isinstance(value, list):
        return "[" + ",".join(_canonical_json_key(v) for v in value) + "]"
    if isinstance(value, dict):
        parts = [f"{json.dumps(k)}:{_canonical_json_key(v)}" for k, v in sorted(value.items())]
        return "{" + ",".join(parts) + "}"
    return f"other:{value!r}"


@functools.lru_cache(maxsize=256)
def _compile_cached_regex(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


def _compile_schema_regex(pattern: str) -> re.Pattern[str]:
    if not isinstance(pattern, str) or len(pattern) > _MAX_SCHEMA_BYTES:
        raise ValueError("JSON schema regex pattern is invalid or empty.")
    if len(pattern) > _MAX_PATTERN_LEN:
        raise ValueError(f"JSON schema regex pattern exceeds {_MAX_PATTERN_LEN} characters.")
    try:
        return _compile_cached_regex(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid regex pattern in JSON schema {pattern!r}: {exc}") from exc


def _resolve_local_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any] | bool:
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        raise ValueError(f"Only local '#/...' JSON Schema $ref pointers are supported, got {ref!r}")
    node: Any = root_schema
    for raw_seg in ref[2:].split("/"):
        seg = unquote(raw_seg).replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and seg in node:
            node = node[seg]
        elif isinstance(node, list) and seg.isdigit() and 0 <= int(seg) < len(node):
            node = node[int(seg)]
        else:
            raise ValueError(f"Unresolvable JSON Schema $ref: {ref!r}")
    if not isinstance(node, (dict, bool)):
        raise ValueError(f"Resolved JSON Schema $ref {ref!r} is not a schema object or boolean.")
    return node


def _check_format(value: str, fmt: str) -> bool:
    norm = fmt.strip().lower()
    if norm == "email":
        return bool(_EMAIL_FMT_RE.match(value))
    if norm == "ipv4":
        return bool(_IPV4_FMT_RE.match(value))
    if norm == "uuid":
        return bool(_UUID_FMT_RE.match(value))
    if norm == "uri":
        return bool(_URI_FMT_RE.match(value))
    if norm == "date-time":
        return bool(_DATE_TIME_FMT_RE.match(value))
    return True


def _validate_node(
    instance: Any,
    schema: dict[str, Any] | bool,
    *,
    root_schema: dict[str, Any],
    path: str,
    depth: int,
    max_depth: int,
    active_refs: frozenset[tuple[int, str]],
    check_formats: bool,
) -> list[SchemaValidationIssue]:
    if depth > max_depth:
        return [
            SchemaValidationIssue(
                path=path,
                keyword="$depth",
                message=f"Validation depth exceeded max_depth={max_depth}.",
            )
        ]

    if schema is True:
        return []
    if schema is False:
        return [
            SchemaValidationIssue(
                path=path,
                keyword="false",
                message="Schema boolean `false` rejects every value.",
            )
        ]

    issues: list[SchemaValidationIssue] = []

    if "$ref" in schema:
        ref = str(schema["$ref"])
        ref_key = (id(instance), ref)
        if ref_key not in active_refs:
            target = _resolve_local_ref(ref, root_schema)
            issues.extend(
                _validate_node(
                    instance,
                    target,
                    root_schema=root_schema,
                    path=path,
                    depth=depth + 1,
                    max_depth=max_depth,
                    active_refs=active_refs | {ref_key},
                    check_formats=check_formats,
                )
            )

    # type + nullable
    if "type" in schema:
        raw_type = schema["type"]
        allowed = [raw_type] if isinstance(raw_type, str) else list(raw_type)
        if schema.get("nullable") is True and "null" not in [t.lower() for t in allowed]:
            allowed.append("null")
        if not any(_matches_type(instance, str(t)) for t in allowed):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="type",
                    message=f"Expected type {allowed!r}, got {type(instance).__name__}.",
                )
            )

    if "const" in schema and not _json_equal(instance, schema["const"]):
        issues.append(
            SchemaValidationIssue(
                path=path,
                keyword="const",
                message=f"Expected constant {schema['const']!r}, got {instance!r}.",
            )
        )

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list):
            raise ValueError("JSON Schema 'enum' must be a list.")
        if not any(_json_equal(instance, opt) for opt in enum_vals):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="enum",
                    message=f"Value {instance!r} is not in enum {enum_vals!r}.",
                )
            )

    # Combinators
    if "allOf" in schema:
        for sub in schema["allOf"]:
            issues.extend(
                _validate_node(
                    instance,
                    sub,
                    root_schema=root_schema,
                    path=path,
                    depth=depth + 1,
                    max_depth=max_depth,
                    active_refs=active_refs,
                    check_formats=check_formats,
                )
            )
    if "anyOf" in schema:
        branches = schema["anyOf"]
        if not any(
            not _validate_node(
                instance,
                sub,
                root_schema=root_schema,
                path=path,
                depth=depth + 1,
                max_depth=max_depth,
                active_refs=active_refs,
                check_formats=check_formats,
            )
            for sub in branches
        ):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="anyOf",
                    message=f"Value does not match any of {len(branches)} anyOf schema branch(es).",
                )
            )
    if "oneOf" in schema:
        branches = schema["oneOf"]
        matched = sum(
            1
            for sub in branches
            if not _validate_node(
                instance,
                sub,
                root_schema=root_schema,
                path=path,
                depth=depth + 1,
                max_depth=max_depth,
                active_refs=active_refs,
                check_formats=check_formats,
            )
        )
        if matched != 1:
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="oneOf",
                    message=f"Expected value to match exactly 1 oneOf schema, matched {matched}.",
                )
            )
    if "not" in schema:
        sub_issues = _validate_node(
            instance,
            schema["not"],
            root_schema=root_schema,
            path=path,
            depth=depth + 1,
            max_depth=max_depth,
            active_refs=active_refs,
            check_formats=check_formats,
        )
        if not sub_issues:
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="not",
                    message="Value must not validate against the 'not' subschema.",
                )
            )

    # String constraints
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="minLength",
                    message=f"String length {len(instance)} < minLength {schema['minLength']}.",
                )
            )
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="maxLength",
                    message=f"String length {len(instance)} > maxLength {schema['maxLength']}.",
                )
            )
        if "pattern" in schema:
            pat = _compile_schema_regex(schema["pattern"])
            if not pat.search(instance):
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="pattern",
                        message=(
                            f"String {instance!r} does not match pattern {schema['pattern']!r}."
                        ),
                    )
                )
        if check_formats and isinstance(schema.get("format"), str):
            fmt_name = schema["format"]
            if not _check_format(instance, fmt_name):
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="format",
                        message=f"String {instance!r} failed format {fmt_name!r}.",
                    )
                )

    # Numeric constraints
    if _is_json_number(instance):
        num = float(instance)
        if "minimum" in schema:
            min_v = float(schema["minimum"])
            excl_min_flag = schema.get("exclusiveMinimum") is True
            if (excl_min_flag and num <= min_v) or (not excl_min_flag and num < min_v):
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="minimum",
                        message=f"Value {instance!r} violates minimum {min_v}.",
                    )
                )
        if "exclusiveMinimum" in schema and _is_json_number(schema["exclusiveMinimum"]):
            emin = float(schema["exclusiveMinimum"])
            if num <= emin:
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="exclusiveMinimum",
                        message=f"Value {instance!r} <= exclusiveMinimum {emin}.",
                    )
                )
        if "maximum" in schema:
            max_v = float(schema["maximum"])
            excl_max_flag = schema.get("exclusiveMaximum") is True
            if (excl_max_flag and num >= max_v) or (not excl_max_flag and num > max_v):
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="maximum",
                        message=f"Value {instance!r} violates maximum {max_v}.",
                    )
                )
        if "exclusiveMaximum" in schema and _is_json_number(schema["exclusiveMaximum"]):
            emax = float(schema["exclusiveMaximum"])
            if num >= emax:
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="exclusiveMaximum",
                        message=f"Value {instance!r} >= exclusiveMaximum {emax}.",
                    )
                )
        if "multipleOf" in schema and _is_json_number(schema["multipleOf"]):
            step = schema["multipleOf"]
            if float(step) > 0:
                try:
                    rem = Decimal(str(instance)) % Decimal(str(step))
                    is_mult = rem == 0
                except (InvalidOperation, ZeroDivisionError):
                    is_mult = False
                if not is_mult:
                    issues.append(
                        SchemaValidationIssue(
                            path=path,
                            keyword="multipleOf",
                            message=f"Value {instance!r} is not a multiple of {step}.",
                        )
                    )

    # Array constraints
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="minItems",
                    message=f"Array length {len(instance)} < minItems {schema['minItems']}.",
                )
            )
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="maxItems",
                    message=f"Array length {len(instance)} > maxItems {schema['maxItems']}.",
                )
            )
        if schema.get("uniqueItems") is True:
            seen_keys: set[str] = set()
            for item in instance:
                ck = _canonical_json_key(item)
                if ck in seen_keys:
                    issues.append(
                        SchemaValidationIssue(
                            path=path,
                            keyword="uniqueItems",
                            message="Array contains duplicate items while uniqueItems=true.",
                        )
                    )
                    break
                seen_keys.add(ck)

        prefix_items = schema.get("prefixItems")
        items_schema = schema.get("items")
        # Support both Draft 2020-12 `prefixItems` and Draft-07 tuple `items: [...]`
        tuple_schemas: list[Any] | None = (
            prefix_items
            if isinstance(prefix_items, list)
            else (items_schema if isinstance(items_schema, list) else None)
        )
        prefix_len = len(tuple_schemas) if tuple_schemas is not None else 0
        if tuple_schemas is not None:
            for idx, sub in enumerate(tuple_schemas):
                if idx < len(instance):
                    issues.extend(
                        _validate_node(
                            instance[idx],
                            sub,
                            root_schema=root_schema,
                            path=f"{path}[{idx}]",
                            depth=depth + 1,
                            max_depth=max_depth,
                            active_refs=active_refs,
                            check_formats=check_formats,
                        )
                    )

        tail_schema: Any = None
        if isinstance(prefix_items, list) and isinstance(items_schema, (dict, bool)):
            tail_schema = items_schema
        elif isinstance(items_schema, list):
            additional_items = schema.get("additionalItems", True)
            if isinstance(additional_items, (dict, bool)):
                tail_schema = additional_items
        elif isinstance(items_schema, (dict, bool)):
            tail_schema = items_schema

        if tail_schema is False:
            for idx in range(prefix_len, len(instance)):
                issues.append(
                    SchemaValidationIssue(
                        path=f"{path}[{idx}]",
                        keyword=("additionalItems" if isinstance(items_schema, list) else "items"),
                        message=f"Additional array item at index {idx} is not allowed.",
                    )
                )
        elif isinstance(tail_schema, dict):
            for idx in range(prefix_len, len(instance)):
                issues.extend(
                    _validate_node(
                        instance[idx],
                        tail_schema,
                        root_schema=root_schema,
                        path=f"{path}[{idx}]",
                        depth=depth + 1,
                        max_depth=max_depth,
                        active_refs=active_refs,
                        check_formats=check_formats,
                    )
                )

    # Object constraints
    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < int(schema["minProperties"]):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="minProperties",
                    message=(
                        f"Object has {len(instance)} property(ies) "
                        f"< minProperties {schema['minProperties']}."
                    ),
                )
            )
        if "maxProperties" in schema and len(instance) > int(schema["maxProperties"]):
            issues.append(
                SchemaValidationIssue(
                    path=path,
                    keyword="maxProperties",
                    message=(
                        f"Object has {len(instance)} property(ies) "
                        f"> maxProperties {schema['maxProperties']}."
                    ),
                )
            )
        for req_key in schema.get("required") or ():
            if req_key not in instance:
                issues.append(
                    SchemaValidationIssue(
                        path=path,
                        keyword="required",
                        message=f"Missing required property {req_key!r}.",
                    )
                )

        raw_props = schema.get("properties")
        props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
        raw_pat_props = schema.get("patternProperties")
        pat_props_raw: dict[str, Any] = raw_pat_props if isinstance(raw_pat_props, dict) else {}
        compiled_pat_props = [
            (_compile_schema_regex(pat), sub) for pat, sub in pat_props_raw.items()
        ]
        add_props = schema.get("additionalProperties", True)

        for key, val in instance.items():
            child_path = f"{path}.{key}"
            matched_prop = False
            if key in props:
                matched_prop = True
                issues.extend(
                    _validate_node(
                        val,
                        props[key],
                        root_schema=root_schema,
                        path=child_path,
                        depth=depth + 1,
                        max_depth=max_depth,
                        active_refs=active_refs,
                        check_formats=check_formats,
                    )
                )
            for pat, sub in compiled_pat_props:
                if pat.search(key):
                    matched_prop = True
                    issues.extend(
                        _validate_node(
                            val,
                            sub,
                            root_schema=root_schema,
                            path=child_path,
                            depth=depth + 1,
                            max_depth=max_depth,
                            active_refs=active_refs,
                            check_formats=check_formats,
                        )
                    )
            if not matched_prop:
                if add_props is False:
                    issues.append(
                        SchemaValidationIssue(
                            path=child_path,
                            keyword="additionalProperties",
                            message=f"Additional property {key!r} is not allowed.",
                        )
                    )
                elif isinstance(add_props, (dict, bool)) and add_props is not True:
                    issues.extend(
                        _validate_node(
                            val,
                            add_props,
                            root_schema=root_schema,
                            path=child_path,
                            depth=depth + 1,
                            max_depth=max_depth,
                            active_refs=active_refs,
                            check_formats=check_formats,
                        )
                    )

    return issues


def validate_json_schema(
    instance: Any,
    schema: dict[str, Any] | bool,
    *,
    max_depth: int = 64,
    check_formats: bool = False,
) -> list[SchemaValidationIssue]:
    """Validate `instance` against JSON Schema Draft 2020-12 / Draft-07 / Gemini schema rules."""
    if not isinstance(schema, (dict, bool)):
        raise TypeError(f"schema must be a dict or bool, got {type(schema).__name__}")
    if isinstance(max_depth, bool) or max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth!r}")
    root_schema = schema if isinstance(schema, dict) else {}
    return _validate_node(
        instance,
        schema,
        root_schema=root_schema,
        path="$",
        depth=0,
        max_depth=max_depth,
        active_refs=frozenset(),
        check_formats=check_formats,
    )

"""Tool schema & OpenAPI 3.x contract validator for LLM tool definitions and invocations."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.jsonschema_validator import load_json_schema, validate_json_schema
from rhinotape.models import TapeNotFoundError

__all__ = [
    "ToolContractIssue",
    "ToolContractReport",
    "render_contracts_markdown",
    "render_contracts_text",
    "validate_tool_contracts",
]

_OPENAPI_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})
_EMPTY_OBJECT_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


def _reject_nonfinite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed in tool arguments.")


@dataclass(frozen=True)
class ToolContractIssue:
    """Contract defect involving declared tool schemas, arguments, or OpenAPI drift."""

    kind: str
    severity: str
    turn_index: int
    tool_name: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "turn_index": self.turn_index,
            "tool_name": self.tool_name,
            "message": self.message,
        }


@dataclass(frozen=True)
class ToolContractReport:
    """Aggregate report of tool schema integrity and OpenAPI contract compliance."""

    path: str
    turns_checked: int
    tools_declared: int
    tool_calls_checked: int
    issues: tuple[ToolContractIssue, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "turns_checked": self.turns_checked,
            "tools_declared": self.tools_declared,
            "tool_calls_checked": self.tool_calls_checked,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _extract_declared_tool_specs(
    body: Any,
) -> list[tuple[str, str, Any]]:
    """Return list of (name, description, schema_obj) extracted from request body."""
    if not isinstance(body, Mapping):
        return []
    specs: list[tuple[str, str, Any]] = []

    raw_tools = body.get("tools")
    if isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes)):
        for item in raw_tools:
            if not isinstance(item, Mapping):
                continue
            fn = item.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                specs.append(
                    (
                        fn["name"].strip(),
                        str(fn.get("description") or ""),
                        fn.get("parameters"),
                    )
                )
            elif isinstance(item.get("name"), str):
                schema = (
                    item.get("parameters") if "parameters" in item else item.get("input_schema")
                )
                specs.append(
                    (
                        item["name"].strip(),
                        str(item.get("description") or ""),
                        schema,
                    )
                )
            fdecls = item.get("functionDeclarations") or item.get("function_declarations")
            if isinstance(fdecls, Sequence) and not isinstance(fdecls, (str, bytes)):
                for decl in fdecls:
                    if isinstance(decl, Mapping) and isinstance(decl.get("name"), str):
                        specs.append(
                            (
                                decl["name"].strip(),
                                str(decl.get("description") or ""),
                                decl.get("parameters"),
                            )
                        )

    raw_funcs = body.get("functions")
    if isinstance(raw_funcs, Sequence) and not isinstance(raw_funcs, (str, bytes)):
        for fn_item in raw_funcs:
            if isinstance(fn_item, Mapping) and isinstance(fn_item.get("name"), str):
                specs.append(
                    (
                        fn_item["name"].strip(),
                        str(fn_item.get("description") or ""),
                        fn_item.get("parameters"),
                    )
                )

    tcfg = body.get("toolConfig")
    if isinstance(tcfg, Mapping):
        b_tools = tcfg.get("tools")
        if isinstance(b_tools, Sequence) and not isinstance(b_tools, (str, bytes)):
            for bt in b_tools:
                if isinstance(bt, Mapping):
                    spec = bt.get("toolSpec")
                    if isinstance(spec, Mapping) and isinstance(spec.get("name"), str):
                        isch = spec.get("inputSchema")
                        json_s = isch.get("json") if isinstance(isch, Mapping) else None
                        specs.append(
                            (
                                spec["name"].strip(),
                                str(spec.get("description") or ""),
                                json_s,
                            )
                        )

    return [(n, d, s) for n, d, s in specs if n]


def _resolve_openapi_ref(node: Any, root: Mapping[str, Any], seen: set[str]) -> Any:
    if not isinstance(node, Mapping) or "$ref" not in node:
        return node
    ref = str(node["$ref"])
    if not ref.startswith("#/") or ref in seen:
        return node
    seen = seen | {ref}
    cur: Any = root
    for part in ref[2:].split("/"):
        unesc = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, Mapping) and unesc in cur:
            cur = cur[unesc]
        else:
            return node
    return _resolve_openapi_ref(cur, root, seen)


def _extract_openapi_operations(spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Build {operationId: expected_object_schema} from an OpenAPI 3.x document."""
    ops: dict[str, dict[str, Any]] = {}
    paths = spec.get("paths")
    if not isinstance(paths, Mapping):
        return ops

    for path_item in paths.values():
        if not isinstance(path_item, Mapping):
            continue
        for method, raw_op in path_item.items():
            if str(method).lower() not in _OPENAPI_METHODS or not isinstance(raw_op, Mapping):
                continue
            op_id = raw_op.get("operationId")
            if not isinstance(op_id, str) or not op_id.strip():
                continue
            merged_props: dict[str, Any] = {}
            merged_required: list[str] = []

            raw_params = raw_op.get("parameters")
            if isinstance(raw_params, Sequence) and not isinstance(raw_params, (str, bytes)):
                for p_raw in raw_params:
                    p_obj = _resolve_openapi_ref(p_raw, spec, set())
                    if not isinstance(p_obj, Mapping):
                        continue
                    pname = p_obj.get("name")
                    if isinstance(pname, str) and pname:
                        psch = _resolve_openapi_ref(p_obj.get("schema", {}), spec, set())
                        merged_props[pname] = dict(psch) if isinstance(psch, Mapping) else {}
                        if p_obj.get("required") is True and pname not in merged_required:
                            merged_required.append(pname)

            req_body = _resolve_openapi_ref(raw_op.get("requestBody"), spec, set())
            if isinstance(req_body, Mapping):
                content = req_body.get("content")
                if isinstance(content, Mapping):
                    app_json = content.get("application/json")
                    if isinstance(app_json, Mapping):
                        bsch = _resolve_openapi_ref(app_json.get("schema"), spec, set())
                        if isinstance(bsch, Mapping):
                            bprops = bsch.get("properties")
                            if isinstance(bprops, Mapping):
                                for pk, pv in bprops.items():
                                    res_pv = _resolve_openapi_ref(pv, spec, set())
                                    merged_props[str(pk)] = (
                                        dict(res_pv) if isinstance(res_pv, Mapping) else {}
                                    )
                            breq = bsch.get("required")
                            if isinstance(breq, list):
                                for rname in breq:
                                    if isinstance(rname, str) and rname not in merged_required:
                                        merged_required.append(rname)

            ops[op_id.strip()] = {
                "type": "object",
                "properties": merged_props,
                "required": merged_required,
            }
    return ops


def _load_openapi_spec(
    openapi_spec: Mapping[str, Any] | str | Path | None,
) -> dict[str, Any] | None:
    if openapi_spec is None:
        return None
    if isinstance(openapi_spec, Mapping):
        return dict(openapi_spec)
    if isinstance(openapi_spec, Path):
        if not openapi_spec.exists():
            raise TapeNotFoundError(f"OpenAPI spec file not found: {openapi_spec}")
        loaded = load_json_schema(openapi_spec)
        if not isinstance(loaded, dict):
            raise ValueError("OpenAPI spec must be a JSON object.")
        return loaded
    stripped = openapi_spec.strip()
    if stripped.startswith("{"):
        parsed = load_json_schema(stripped)
        if not isinstance(parsed, dict):
            raise ValueError("OpenAPI spec must be a JSON object.")
        return parsed
    loaded = load_json_schema(Path(stripped))
    if not isinstance(loaded, dict):
        raise ValueError("OpenAPI spec must be a JSON object.")
    return loaded


def validate_tool_contracts(
    cassette_or_path: Cassette | str | Path,
    *,
    openapi_spec: Mapping[str, Any] | str | Path | None = None,
    require_descriptions: bool = False,
    strict_schema: bool = False,
    encryption_key: str | bytes | None = None,
) -> ToolContractReport:
    """Validate tool schemas, invoked arguments, and optional OpenAPI 3.x alignment."""
    cas = (
        cassette_or_path
        if isinstance(cassette_or_path, Cassette)
        else Cassette.load(cassette_or_path, encryption_key=encryption_key)
    )
    loaded_openapi = _load_openapi_spec(openapi_spec)
    openapi_ops = _extract_openapi_operations(loaded_openapi) if loaded_openapi is not None else {}

    issues: list[ToolContractIssue] = []
    declared_unique: set[str] = set()
    tool_calls_checked = 0
    turns_checked = len(cas.interactions)

    for idx, inter in enumerate(cas.interactions):
        specs = _extract_declared_tool_specs(inter.request.body)
        turn_declared: set[str] = set()
        turn_schemas: dict[str, dict[str, Any] | bool] = {}

        for name, desc, raw_schema in specs:
            declared_unique.add(name)
            if name in turn_declared:
                issues.append(
                    ToolContractIssue(
                        kind="duplicate_declaration",
                        severity="error",
                        turn_index=idx,
                        tool_name=name,
                        message=f"Tool {name!r} declared multiple times in turn {idx}.",
                    )
                )
            turn_declared.add(name)
            if require_descriptions and not desc.strip():
                issues.append(
                    ToolContractIssue(
                        kind="missing_description",
                        severity="error" if strict_schema else "warning",
                        turn_index=idx,
                        tool_name=name,
                        message=f"Tool {name!r} has no description in turn {idx}.",
                    )
                )

            if raw_schema is None:
                turn_schemas.setdefault(name, _EMPTY_OBJECT_SCHEMA)
                continue
            if not isinstance(raw_schema, (dict, bool)):
                issues.append(
                    ToolContractIssue(
                        kind="malformed_tool_schema",
                        severity="error",
                        turn_index=idx,
                        tool_name=name,
                        message=(
                            f"Tool {name!r} schema must be dict/bool, "
                            f"got {type(raw_schema).__name__}."
                        ),
                    )
                )
                continue

            if isinstance(raw_schema, dict):
                turn_schemas[name] = raw_schema
                props = raw_schema.get("properties")
                req_fields = raw_schema.get("required")
                if isinstance(req_fields, list) and isinstance(props, Mapping):
                    unknown_req = [r for r in req_fields if isinstance(r, str) and r not in props]
                    if unknown_req:
                        issues.append(
                            ToolContractIssue(
                                kind="malformed_tool_schema",
                                severity="error",
                                turn_index=idx,
                                tool_name=name,
                                message=(
                                    f"Tool {name!r} required field(s) {unknown_req} "
                                    f"not defined in properties."
                                ),
                            )
                        )

                if name in openapi_ops:
                    op_sch = openapi_ops[name]
                    op_props = op_sch.get("properties", {})
                    op_req = [str(x) for x in op_sch.get("required", ())]
                    tool_props = props if isinstance(props, Mapping) else {}
                    tool_req = (
                        {str(x) for x in req_fields} if isinstance(req_fields, list) else set()
                    )
                    missing_req = [r for r in op_req if r not in tool_req and r not in tool_props]
                    if missing_req:
                        issues.append(
                            ToolContractIssue(
                                kind="openapi_drift",
                                severity="error",
                                turn_index=idx,
                                tool_name=name,
                                message=(
                                    f"Tool {name!r} misses required OpenAPI parameter(s) "
                                    f"{missing_req}."
                                ),
                            )
                        )
                    for pk, pv in tool_props.items():
                        if pk in op_props and isinstance(pv, Mapping):
                            exp_t = str(op_props[pk].get("type") or "").lower()
                            got_t = str(pv.get("type") or "").lower()
                            if exp_t and got_t and exp_t != got_t:
                                issues.append(
                                    ToolContractIssue(
                                        kind="openapi_drift",
                                        severity="error",
                                        turn_index=idx,
                                        tool_name=name,
                                        message=(
                                            f"Tool {name!r} parameter {pk!r} type {got_t!r} "
                                            f"drifts from OpenAPI {exp_t!r}."
                                        ),
                                    )
                                )
            else:
                turn_schemas[name] = raw_schema

        for tc in inter.llm.tool_calls:
            tool_calls_checked += 1
            if turn_declared and tc.name not in turn_declared:
                issues.append(
                    ToolContractIssue(
                        kind="undeclared_tool_call",
                        severity="error",
                        turn_index=idx,
                        tool_name=tc.name,
                        message=f"Invoked tool {tc.name!r} not in turn {idx} declared tools.",
                    )
                )
                continue

            if isinstance(tc.arguments, str):
                try:
                    loaded_args = json.loads(tc.arguments, parse_constant=_reject_nonfinite_json)
                except (json.JSONDecodeError, ValueError) as exc:
                    issues.append(
                        ToolContractIssue(
                            kind="argument_schema_violation",
                            severity="error",
                            turn_index=idx,
                            tool_name=tc.name,
                            message=f"Tool {tc.name!r} arguments are invalid JSON: {exc}",
                        )
                    )
                    continue
                if not isinstance(loaded_args, dict):
                    issues.append(
                        ToolContractIssue(
                            kind="argument_schema_violation",
                            severity="error",
                            turn_index=idx,
                            tool_name=tc.name,
                            message=(
                                f"Tool {tc.name!r} arguments JSON must decode to an object, "
                                f"got {type(loaded_args).__name__}."
                            ),
                        )
                    )
                    continue
                parsed_args: dict[str, Any] = loaded_args
            else:
                parsed_args = tc.arguments

            if tc.name in turn_schemas:
                sch = turn_schemas[tc.name]
                eff_sch: dict[str, Any] | bool = sch
                if strict_schema and isinstance(sch, dict) and "additionalProperties" not in sch:
                    eff_sch = {**sch, "additionalProperties": False}
                try:
                    schema_issues = validate_json_schema(parsed_args, eff_sch)
                except (ValueError, TypeError) as exc:
                    issues.append(
                        ToolContractIssue(
                            kind="malformed_tool_schema",
                            severity="error",
                            turn_index=idx,
                            tool_name=tc.name,
                            message=f"Tool {tc.name!r} has malformed JSON schema: {exc}",
                        )
                    )
                    continue
                for v_iss in schema_issues:
                    issues.append(
                        ToolContractIssue(
                            kind="argument_schema_violation",
                            severity="error",
                            turn_index=idx,
                            tool_name=tc.name,
                            message=f"{tc.name}{v_iss.path}: {v_iss.message}",
                        )
                    )

    passed = not any(iss.severity == "error" for iss in issues)
    return ToolContractReport(
        path=str(cas.path),
        turns_checked=turns_checked,
        tools_declared=len(declared_unique),
        tool_calls_checked=tool_calls_checked,
        issues=tuple(issues),
        passed=passed,
    )


def render_contracts_text(report: ToolContractReport) -> str:
    """Render plain-text summary of a ToolContractReport."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"Tool Contract Validation [{badge}]: {report.path}",
        (
            f"  Turns: {report.turns_checked} | Declared tools: {report.tools_declared} | "
            f"Tool calls checked: {report.tool_calls_checked} | Issues: {len(report.issues)}"
        ),
    ]
    for iss in report.issues:
        lines.append(
            f"    - [{iss.severity.upper()}] turn {iss.turn_index} {iss.tool_name} "
            f"({iss.kind}): {iss.message}"
        )
    return "\n".join(lines)


def _md_escape(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").replace("`", "\\`")


def render_contracts_markdown(report: ToolContractReport) -> str:
    """Render GitHub-Flavored Markdown table for a ToolContractReport."""
    badge = "PASS" if report.passed else "FAIL"
    lines = [
        f"### Tool Contract Report ({badge}): `{_md_escape(report.path)}`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Turns checked | {report.turns_checked} |",
        f"| Declared tools | {report.tools_declared} |",
        f"| Tool calls checked | {report.tool_calls_checked} |",
        f"| Issues | {len(report.issues)} |",
    ]
    if report.issues:
        lines.extend(["", "#### Issues"])
        for iss in report.issues:
            lines.append(
                f"- **{iss.severity.upper()}** `{_md_escape(iss.tool_name)}` "
                f"({iss.kind}, turn {iss.turn_index}): {iss.message}"
            )
    return "\n".join(lines)


def run_contracts_cli(
    target: Path,
    *,
    openapi_spec: Path | None = None,
    require_descriptions: bool = False,
    strict_schema: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape contracts` CLI subcommand."""
    report = validate_tool_contracts(
        target,
        openapi_spec=openapi_spec,
        require_descriptions=require_descriptions,
        strict_schema=strict_schema,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_contracts_markdown(report)
    else:
        rendered = render_contracts_text(report)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0 if report.passed else 1

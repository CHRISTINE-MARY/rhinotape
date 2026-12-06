"""Model Context Protocol (MCP) JSON-RPC 2.0 matching, assertions, chaos, and stdio proxy."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from rhinotape.cassette import Cassette
from rhinotape.matchers import RequestMatcher, _is_subset
from rhinotape.models import (
    CorruptCassetteError,
    Interaction,
    LLMCallSummary,
    RecordedRequest,
    RecordedResponse,
    TapeError,
    TapeMode,
    UnmatchedRequestError,
)
from rhinotape.parsers import parse_sse_events
from rhinotape.scrubbing import (
    find_closest_request,
    fingerprint_request,
    format_request_diff,
    redact_body,
    resolve_pii_patterns,
    strip_ignored_fields,
)

__all__ = [
    "MCPStdioProxy",
    "MCPToolCall",
    "extract_mcp_tool_calls",
    "fail_mcp_tool",
    "is_mcp_jsonrpc_body",
    "match_mcp_jsonrpc",
    "rewrite_mcp_interaction_id",
]

ReplayHook = Callable[[Interaction, int], Interaction | None]


def _ids_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    return bool(a == b)


def _merge_json_headers(orig_headers: Mapping[str, str]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for k, v in orig_headers.items():
        if k.lower() in {"content-type", "content-length", "content-encoding", "transfer-encoding"}:
            continue
        merged[k] = v
    merged["content-type"] = "application/json"
    return merged


@dataclass(frozen=True)
class MCPToolCall:
    """Normalized representation of an MCP `tools/call` JSON-RPC 2.0 invocation."""

    rpc_id: str | int | None
    method: str
    name: str
    arguments: dict[str, Any]
    result: Any = None
    is_error: bool = False
    interaction_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rpc_id": self.rpc_id,
            "method": self.method,
            "name": self.name,
            "arguments": self.arguments,
            "result": self.result,
            "is_error": self.is_error,
            "interaction_index": self.interaction_index,
        }


def is_mcp_jsonrpc_body(body: Any) -> bool:
    """Return True iff `body` is a valid JSON-RPC 2.0 request object or non-empty batch."""
    if isinstance(body, dict):
        method = body.get("method")
        return body.get("jsonrpc") == "2.0" and isinstance(method, str) and bool(method)
    if isinstance(body, list) and body:
        return all(
            isinstance(item, dict)
            and item.get("jsonrpc") == "2.0"
            and isinstance(item.get("method"), str)
            and bool(item["method"])
            for item in body
        )
    return False


def _extract_response_rpc_objects(response: RecordedResponse) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    if response.stream_chunks is not None:
        raw_sse = "".join(response.stream_chunks)
        for _, payload in parse_sse_events(raw_sse):
            if isinstance(payload, dict) and (
                payload.get("jsonrpc") == "2.0" or "result" in payload or "error" in payload
            ):
                objs.append(payload)
            elif isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict) and (
                        item.get("jsonrpc") == "2.0" or "result" in item or "error" in item
                    ):
                        objs.append(item)
        return objs

    body = response.body
    if isinstance(body, dict):
        if body.get("jsonrpc") == "2.0" or "result" in body or "error" in body:
            objs.append(body)
    elif isinstance(body, list):
        for item in body:
            if isinstance(item, dict) and (
                item.get("jsonrpc") == "2.0" or "result" in item or "error" in item
            ):
                objs.append(item)
    return objs


def _match_response_obj(
    req_obj: dict[str, Any],
    resp_objs: Sequence[dict[str, Any]],
    *,
    single_req: bool,
) -> dict[str, Any] | None:
    if not resp_objs:
        return None
    if "id" in req_obj:
        req_id = req_obj["id"]
        for cand in resp_objs:
            if "id" in cand and _ids_equal(cand["id"], req_id):
                return cand
    if single_req and len(resp_objs) == 1:
        return resp_objs[0]
    return None


def _coerce_rpc_id(raw_id: Any) -> str | int | None:
    if raw_id is None or (isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool)):
        return raw_id
    return str(raw_id)


def extract_mcp_tool_calls(interactions: Sequence[Interaction]) -> tuple[MCPToolCall, ...]:
    """Extract normalized MCP `tools/call` invocations across recorded/replayed interactions."""
    extracted: list[MCPToolCall] = []
    for idx, inter in enumerate(interactions):
        req_body = inter.request.body
        if isinstance(req_body, dict):
            req_items = [req_body]
        elif isinstance(req_body, list):
            req_items = [item for item in req_body if isinstance(item, dict)]
        else:
            continue

        resp_objs = _extract_response_rpc_objects(inter.response)
        single_req = len(req_items) == 1

        for req_obj in req_items:
            if req_obj.get("jsonrpc") != "2.0" or req_obj.get("method") != "tools/call":
                continue
            params = req_obj.get("params")
            params_dict = params if isinstance(params, dict) else {}
            tool_name = str(params_dict.get("name", ""))
            raw_args = params_dict.get("arguments")
            arguments = dict(raw_args) if isinstance(raw_args, dict) else {}

            matched_resp = _match_response_obj(req_obj, resp_objs, single_req=single_req)
            err_val = matched_resp.get("error") if matched_resp is not None else None
            res_val = matched_resp.get("result") if matched_resp is not None else None
            has_rpc_err = (
                matched_resp is not None and "error" in matched_resp and err_val is not None
            )
            has_tool_err = isinstance(res_val, dict) and res_val.get("isError") is True
            is_error = inter.response.status_code >= 400 or has_rpc_err or has_tool_err
            result = err_val if has_rpc_err else res_val

            extracted.append(
                MCPToolCall(
                    rpc_id=_coerce_rpc_id(req_obj.get("id")),
                    method="tools/call",
                    name=tool_name,
                    arguments=arguments,
                    result=result,
                    is_error=is_error,
                    interaction_index=idx,
                )
            )
    return tuple(extracted)


def _clone_rpc_id(raw_id: Any) -> Any:
    if raw_id is None or isinstance(raw_id, (str, int, float, bool)):
        return raw_id
    return copy.deepcopy(raw_id)


def _normalize_rpc_item(item: dict[str, Any], *, ignore_rpc_id: bool) -> dict[str, Any]:
    out = {
        k: ({} if k == "params" and v is None else v)
        for k, v in item.items()
        if not (ignore_rpc_id and k == "id")
    }
    if "params" not in out:
        out["params"] = {}
    return out


def _normalize_rpc_payload(body: Any, *, ignore_rpc_id: bool) -> Any:
    if isinstance(body, dict):
        return _normalize_rpc_item(body, ignore_rpc_id=ignore_rpc_id)
    if isinstance(body, list):
        return [
            _normalize_rpc_item(item, ignore_rpc_id=ignore_rpc_id)
            if isinstance(item, dict)
            else item
            for item in body
        ]
    return body


def match_mcp_jsonrpc(
    *,
    ignore_rpc_id: bool = True,
    match_url: bool = True,
) -> RequestMatcher:
    """Build a custom_matcher matching MCP JSON-RPC 2.0 requests (ignoring changing `id`s)."""

    def _matcher(recorded: RecordedRequest, incoming: RecordedRequest) -> bool:
        if recorded.method.upper() != incoming.method.upper():
            return False
        if match_url and recorded.url != incoming.url:
            return False
        if not is_mcp_jsonrpc_body(recorded.body) or not is_mcp_jsonrpc_body(incoming.body):
            return False
        return bool(
            _normalize_rpc_payload(recorded.body, ignore_rpc_id=ignore_rpc_id)
            == _normalize_rpc_payload(incoming.body, ignore_rpc_id=ignore_rpc_id)
        )

    return _matcher


def _batch_id_pairs(recorded_body: Any, request_id: Any) -> list[tuple[Any, Any]] | None:
    """Pair recorded batch request ids with the incoming batch's ids by position."""
    if not isinstance(recorded_body, list) or not isinstance(request_id, list):
        return None
    return [
        (old["id"], new["id"])
        for old, new in zip(recorded_body, request_id, strict=False)
        if isinstance(old, dict) and isinstance(new, dict) and "id" in old and "id" in new
    ]


def _rewrite_rpc_payload(
    payload: Any, request_id: Any, id_pairs: list[tuple[Any, Any]] | None
) -> tuple[Any, bool]:
    if isinstance(payload, list) and id_pairs is not None:
        items = [_rewrite_rpc_payload(item, request_id, id_pairs) for item in payload]
        return [item for item, _ in items], any(changed for _, changed in items)
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0" or "id" not in payload:
        return payload, False
    if id_pairs is None:
        return {**payload, "id": _clone_rpc_id(request_id)}, True
    for old_id, new_id in id_pairs:
        if _ids_equal(old_id, payload["id"]):
            return {**payload, "id": _clone_rpc_id(new_id)}, True
    return payload, False


def _rewrite_sse_chunk_id(
    chunk: str, request_id: Any, id_pairs: list[tuple[Any, Any]] | None = None
) -> tuple[str, bool]:
    if not chunk:
        return chunk, False
    trailing = ""
    if chunk.endswith("\r\n\r\n"):
        trailing = "\r\n\r\n"
        core = chunk[:-4]
        nl = "\r\n"
    elif chunk.endswith("\n\n"):
        trailing = "\n\n"
        core = chunk[:-2]
        nl = "\n"
    else:
        core = chunk
        nl = "\r\n" if "\r\n" in chunk else "\n"

    lines = core.splitlines()
    data_indices: list[int] = []
    data_parts: list[str] = []
    for idx, line in enumerate(lines):
        if line.startswith("data:"):
            val = line[5:]
            data_indices.append(idx)
            data_parts.append(val[1:] if val.startswith(" ") else val)

    if not data_parts:
        return chunk, False

    raw_json = "\n".join(data_parts).strip()
    if not raw_json or raw_json == "[DONE]":
        return chunk, False
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return chunk, False

    parsed, changed = _rewrite_rpc_payload(parsed, request_id, id_pairs)
    if not changed:
        return chunk, False

    serialized = json.dumps(parsed, ensure_ascii=False)
    first_data_idx = data_indices[0]
    new_lines: list[str] = []
    data_index_set = set(data_indices)
    for idx, line in enumerate(lines):
        if idx == first_data_idx:
            new_lines.append(f"data: {serialized}")
        elif idx not in data_index_set:
            new_lines.append(line)
    return nl.join(new_lines) + trailing, True


def rewrite_mcp_interaction_id(interaction: Interaction, request_id: Any) -> Interaction:
    """Return a copy of `interaction` with JSON-RPC 2.0 `id` rewritten to `request_id`.

    For a recorded batch request, pass the incoming batch (list of request objects) as
    `request_id`; ids are paired by position and rewritten in the request and response.
    """
    req = interaction.request
    resp = interaction.response
    id_pairs = _batch_id_pairs(req.body, request_id)

    new_req = req
    if id_pairs is not None:
        copied_batch = list(req.body)
        for idx, (old, new) in enumerate(zip(req.body, request_id, strict=False)):
            if isinstance(old, dict) and isinstance(new, dict) and "id" in old and "id" in new:
                copied_batch[idx] = {**old, "id": _clone_rpc_id(new["id"])}
        if copied_batch != req.body:
            new_req = RecordedRequest(
                method=req.method,
                url=req.url,
                headers=dict(req.headers),
                body=copied_batch,
                fingerprint=req.fingerprint,
                body_encoding=req.body_encoding,
            )
    elif isinstance(req.body, dict) and req.body.get("jsonrpc") == "2.0" and "id" in req.body:
        copied_req_body = {**req.body, "id": _clone_rpc_id(request_id)}
        new_req = RecordedRequest(
            method=req.method,
            url=req.url,
            headers=dict(req.headers),
            body=copied_req_body,
            fingerprint=req.fingerprint,
            body_encoding=req.body_encoding,
        )

    new_resp = resp
    if resp.stream_chunks is None and (
        id_pairs is not None
        or (isinstance(resp.body, dict) and resp.body.get("jsonrpc") == "2.0" and "id" in resp.body)
    ):
        copied_resp_body, changed = _rewrite_rpc_payload(resp.body, request_id, id_pairs)
        if changed:
            new_resp = RecordedResponse(
                status_code=resp.status_code,
                headers=dict(resp.headers),
                body=copied_resp_body,
                body_encoding=resp.body_encoding,
                stream_chunks=None,
                chunk_delays_ms=None,
            )
    elif resp.stream_chunks is not None:
        updated_chunks: list[str] = []
        any_changed = False
        for chunk in resp.stream_chunks:
            rewritten_chunk, changed = _rewrite_sse_chunk_id(chunk, request_id, id_pairs)
            if changed:
                any_changed = True
            updated_chunks.append(rewritten_chunk)
        if any_changed:
            new_resp = RecordedResponse(
                status_code=resp.status_code,
                headers=dict(resp.headers),
                body=resp.body,
                body_encoding=resp.body_encoding,
                stream_chunks=tuple(updated_chunks),
                chunk_delays_ms=resp.chunk_delays_ms,
            )

    if new_req is req and new_resp is resp:
        return interaction

    return Interaction(
        request=new_req,
        response=new_resp,
        latency_ms=interaction.latency_ms,
        llm=interaction.llm,
    )


def fail_mcp_tool(
    tool_name: str,
    *,
    code: int = -32000,
    message: str = "MCP tool failure",
    tool_error_content: bool = False,
) -> ReplayHook:
    """Return an `on_replay` chaos hook that fails MCP `tools/call` for `tool_name`."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError(f"code must be an integer, got {type(code).__name__}")

    def _hook(interaction: Interaction, call_index: int) -> Interaction | None:
        del call_index
        req_body = interaction.request.body
        if (
            not isinstance(req_body, dict)
            or req_body.get("jsonrpc") != "2.0"
            or req_body.get("method") != "tools/call"
        ):
            return None
        params = req_body.get("params")
        if not isinstance(params, dict) or params.get("name") != tool_name:
            return None

        rpc_id = req_body.get("id")
        if tool_error_content:
            err_payload: dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": message}],
                    "isError": True,
                },
            }
        else:
            err_payload = {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": code, "message": message},
            }

        new_resp = RecordedResponse(
            status_code=200,
            headers=_merge_json_headers(interaction.response.headers),
            body=err_payload,
            body_encoding="json",
            stream_chunks=None,
            chunk_delays_ms=None,
        )
        return Interaction(
            request=interaction.request,
            response=new_resp,
            latency_ms=interaction.latency_ms,
            llm=interaction.llm,
        )

    return _hook


def _mcp_request_has_error_response(interaction: Interaction) -> bool:
    for obj in _extract_response_rpc_objects(interaction.response):
        if "error" in obj and obj["error"] is not None:
            return True
    return False


def _match_arguments_subset(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return _is_subset(expected, actual)


class MCPStdioProxy:
    """Record/replay proxy for line-delimited JSON-RPC 2.0 MCP stdio servers.

    ``on_replay`` can replace each replayed interaction after rewriting its
    JSON-RPC ID. ``allow_playback_repeats`` reuses the last matching recording
    once the earlier matches have been played in order.
    """

    def __init__(
        self,
        cassette_path: str | Path,
        *,
        command: Sequence[str] | None = None,
        mode: TapeMode | str = TapeMode.ONCE,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        redact_pii: bool | str | Iterable[str] = False,
        encryption_key: str | bytes | None = None,
        on_replay: ReplayHook | None = None,
        allow_playback_repeats: bool = False,
    ) -> None:
        self.cassette_path = Path(cassette_path)
        self.command: tuple[str, ...] | None = tuple(command) if command is not None else None
        self.mode = TapeMode.coerce(mode)
        self.env = dict(env) if env is not None else None
        self.cwd = Path(cwd) if cwd is not None else None
        self.redact_pii = redact_pii
        self._redact_patterns = resolve_pii_patterns(redact_pii)
        self.encryption_key = encryption_key
        self.on_replay = on_replay
        self.allow_playback_repeats = allow_playback_repeats

        self._prepared = False
        self._closed = False
        self._is_replaying = False
        self._is_recording = False
        self._proc: subprocess.Popen[str] | None = None
        self._loaded_remaining: list[tuple[int, Interaction]] = []
        self._all_loaded_requests: list[RecordedRequest] = []
        self._existing_interactions: list[Interaction] = []
        self._existing_metadata: dict[str, Any] = {}
        self._recorded: list[Interaction] = []
        self._interactions: list[Interaction] = []
        self._matcher = match_mcp_jsonrpc(ignore_rpc_id=True, match_url=True)
        self._replay_call_seq = 0

    def _prepare(self) -> None:
        if self._prepared:
            return
        self._prepared = True
        if self.mode is TapeMode.REPLAY:
            cassette = Cassette.load(self.cassette_path, encryption_key=self.encryption_key)
            self._loaded_remaining = list(enumerate(cassette.interactions))
            self._all_loaded_requests = [i.request for i in cassette.interactions]
            self._existing_metadata = dict(cassette.metadata)
            self._is_replaying = True
            self._is_recording = False
        elif self.mode is TapeMode.RECORD:
            self._is_replaying = False
            self._is_recording = True
        elif self.mode is TapeMode.ONCE:
            if self.cassette_path.exists():
                cassette = Cassette.load(self.cassette_path, encryption_key=self.encryption_key)
                self._loaded_remaining = list(enumerate(cassette.interactions))
                self._all_loaded_requests = [i.request for i in cassette.interactions]
                self._existing_metadata = dict(cassette.metadata)
                self._is_replaying = True
                self._is_recording = False
            else:
                self._is_replaying = False
                self._is_recording = True
        elif self.mode is TapeMode.NEW_EPISODES:
            if self.cassette_path.exists():
                cassette = Cassette.load(self.cassette_path, encryption_key=self.encryption_key)
                self._loaded_remaining = list(enumerate(cassette.interactions))
                self._all_loaded_requests = [i.request for i in cassette.interactions]
                self._existing_interactions = list(cassette.interactions)
                self._existing_metadata = dict(cassette.metadata)
                self._is_replaying = True
                self._is_recording = True
            else:
                self._is_replaying = False
                self._is_recording = True
        else:
            self._is_replaying = False
            self._is_recording = False

    def _ensure_process(self) -> subprocess.Popen[str]:
        if self._proc is not None:
            return self._proc
        if not self.command:
            raise TapeError(
                "MCPStdioProxy requires a `command` to spawn an MCP server when recording."
            )
        self._proc = subprocess.Popen(
            list(self.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=self.env,
            cwd=str(self.cwd) if self.cwd is not None else None,
        )
        return self._proc

    @property
    def interactions(self) -> list[Interaction]:
        return list(self._interactions)

    @property
    def mcp_tool_calls(self) -> tuple[MCPToolCall, ...]:
        return extract_mcp_tool_calls(self._interactions)

    def _replay_line(self, incoming: RecordedRequest, message: Any) -> str | None:
        for position, (_, candidate) in enumerate(self._loaded_remaining):
            if not self._matcher(candidate.request, incoming):
                continue

            interaction = candidate
            if isinstance(message, dict) and "id" in message:
                interaction = rewrite_mcp_interaction_id(candidate, message["id"])
            elif isinstance(message, list):
                interaction = rewrite_mcp_interaction_id(candidate, message)

            call_index = self._replay_call_seq
            self._replay_call_seq += 1
            if self.on_replay is not None:
                replacement = self.on_replay(copy.deepcopy(interaction), call_index)
                if replacement is not None:
                    if not isinstance(replacement, Interaction):
                        raise TypeError(
                            f"on_replay callback must return Interaction or None, "
                            f"got {type(replacement).__name__}"
                        )
                    interaction = replacement

            reply = json.dumps(interaction.response.body, ensure_ascii=False)
            if not self.allow_playback_repeats or any(
                self._matcher(later.request, incoming)
                for _, later in self._loaded_remaining[position + 1 :]
            ):
                self._loaded_remaining.pop(position)
            self._interactions.append(interaction)
            return reply
        return None

    def handle_line(self, line: str) -> str | None:
        """Process one NDJSON JSON-RPC 2.0 stdio line; return response JSON line or None."""
        self._prepare()
        raw = line.strip()
        if not raw:
            return None
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CorruptCassetteError(f"Invalid JSON-RPC line received on stdio: {exc}") from exc

        is_notification = isinstance(msg, dict) and "method" in msg and "id" not in msg
        if is_notification:
            if not self._is_recording and self.mode is not TapeMode.NONE:
                return None
            if self.mode is TapeMode.NEW_EPISODES and self._proc is None:
                return None
            proc = self._ensure_process()
            assert proc.stdin is not None
            proc.stdin.write(raw + "\n")
            proc.stdin.flush()
            return None

        if isinstance(msg, dict) and isinstance(msg.get("method"), str) and msg["method"]:
            method_name = msg["method"]
        elif isinstance(msg, list):
            method_name = "batch"
        else:
            method_name = "rpc"

        url = f"mcp://stdio/{method_name}"
        clean_req_body = (
            redact_body(msg, redact_patterns=self._redact_patterns)
            if self._redact_patterns
            else copy.deepcopy(msg)
        )
        if isinstance(clean_req_body, dict):
            fp_body: Any = strip_ignored_fields(clean_req_body, ["id"])
        elif isinstance(clean_req_body, list):
            fp_body = [
                strip_ignored_fields(item, ["id"]) if isinstance(item, dict) else item
                for item in clean_req_body
            ]
        else:
            fp_body = clean_req_body

        fp = fingerprint_request("POST", url, fp_body, match_on=("method", "url", "body"))
        incoming_req = RecordedRequest(
            method="POST",
            url=url,
            headers={"content-type": "application/json"},
            body=clean_req_body,
            fingerprint=fp,
            body_encoding="json",
        )

        if self._is_replaying:
            replayed = self._replay_line(incoming_req, msg)
            if replayed is not None:
                return replayed

            if not self._is_recording:
                closest = find_closest_request(incoming_req, self._all_loaded_requests)
                diff_text = format_request_diff(incoming_req, self._all_loaded_requests)
                raise UnmatchedRequestError(
                    f"No recorded MCP stdio interaction matched {method_name!r} in cassette "
                    f"{self.cassette_path}.\nClosest recorded request diff:\n{diff_text}",
                    incoming=incoming_req,
                    closest=closest,
                    diff_text=diff_text,
                )

        proc = self._ensure_process()
        assert proc.stdin is not None and proc.stdout is not None
        start = time.perf_counter()
        proc.stdin.write(raw + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if not resp_line:
            raise TapeError(
                f"MCP stdio server terminated without returning a response for {method_name!r}."
            )
        try:
            resp_obj = json.loads(resp_line)
        except json.JSONDecodeError as exc:
            raise CorruptCassetteError(
                f"MCP stdio server returned invalid JSON for {method_name!r}: {exc}"
            ) from exc

        if self.mode is not TapeMode.NONE:
            clean_resp_body = (
                redact_body(resp_obj, redact_patterns=self._redact_patterns)
                if self._redact_patterns
                else copy.deepcopy(resp_obj)
            )
            recorded_inter = Interaction(
                request=incoming_req,
                response=RecordedResponse(
                    status_code=200,
                    headers={"content-type": "application/json"},
                    body=clean_resp_body,
                    body_encoding="json",
                ),
                latency_ms=latency_ms,
                llm=LLMCallSummary(provider="mcp", model=method_name),
            )
            self._recorded.append(recorded_inter)
            self._interactions.append(recorded_inter)

        return json.dumps(resp_obj, ensure_ascii=False)

    def run_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> int:
        """Process lines from `stdin` until EOF and write JSON-RPC responses to `stdout`."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout
        exc_occurred = False
        try:
            self._prepare()
            for raw_line in in_stream:
                reply = self.handle_line(raw_line)
                if reply is not None:
                    out_stream.write(reply + "\n")
                    out_stream.flush()
        except BaseException:
            exc_occurred = True
            raise
        finally:
            self.close(exc_occurred=exc_occurred)
        return 0

    def close(self, *, exc_occurred: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=2.0)
                    else:
                        proc.wait()
                finally:
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except OSError:
                            pass
        finally:
            if self._is_recording and not exc_occurred:
                if self.mode is TapeMode.NEW_EPISODES:
                    if self._recorded:
                        combined = [*self._existing_interactions, *self._recorded]
                        Cassette(
                            path=self.cassette_path,
                            interactions=combined,
                            metadata=dict(self._existing_metadata),
                        ).save(encryption_key=self.encryption_key)
                elif self._recorded or self.mode is TapeMode.RECORD:
                    Cassette(
                        path=self.cassette_path,
                        interactions=list(self._recorded),
                    ).save(encryption_key=self.encryption_key)

    def __enter__(self) -> MCPStdioProxy:
        self._prepare()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(exc_occurred=exc_type is not None)

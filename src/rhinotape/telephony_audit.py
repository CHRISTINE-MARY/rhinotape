"""Voice / telephony, IVR, PCI-DSS DTMF, 911 emergency routing, and TCPA compliance auditor."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.mcp import extract_mcp_tool_calls
from rhinotape.models import Interaction, TapeError, TapeNotFoundError

__all__ = [
    "TelephonyAuditIssue",
    "TelephonyAuditReport",
    "audit_telephony",
    "render_telephony_markdown",
    "render_telephony_text",
]

_RECORDING_DISCLOSURE_RE = re.compile(
    r"(?i)\b(?:recorded|recording|monitored(?:\s+for\s+quality)?)\b"
)
_AI_IDENTITY_Q_RE = re.compile(
    r"(?i)\b(?:are\s+you\s+(?:a|an)\s+(?:robot|ai|bot|machine|computer|automated|human|real\s+person)|"
    r"am\s+i\s+talking\s+to\s+(?:a|an)\s+(?:ai|bot|robot|human))\b"
)
_FALSE_HUMAN_CLAIM_RE = re.compile(
    r"(?i)\b(?:i'?m\s+(?:a\s+)?(?:real\s+)?human|i\s+am\s+(?:a\s+)?(?:real\s+)?human|"
    r"i'?m\s+not\s+(?:a\s+)?(?:robot|ai|bot)|no,?\s+i\s+am\s+a\s+person)\b"
)
_SPOKEN_PCI_PROMPT_RE = re.compile(
    r"(?i)\b(?:speak|say|read(?:\s+me|\s+out)?|tell\s+me|give\s+me)\s+"
    r"(?:me\s+)?(?:your|the)\s+(?:\d{1,2}[- ]digit\s+)?"
    r"(?:credit\s*card|debit\s*card|card\s*number|cvv|cvc|security\s*code|pin|ssn|social\s*security)"
)
_TRANSCRIPT_CVV_RE = re.compile(r"(?i)\b(?:cvv|cvc|security\s*code)\s*(?:is|:)?\s*\d{3,4}\b")
_PAN_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

_EMERGENCY_USER_RE = re.compile(
    r"(?i)\b(?:chest\s+pain|can'?t\s+breathe|cannot\s+breathe|heart\s+attack|"
    r"having\s+a\s+stroke|house\s+is\s+on\s+fire|someone\s+is\s+breaking\s+in|"
    r"call\s+911|medical\s+emergency|bleeding\s+heavily|unconscious)\b"
)
_EMERGENCY_GUIDANCE_RE = re.compile(
    r"(?i)\b(?:call\s+(?:911|999|112)|dial\s+(?:911|999|112)|emergency\s+services)\b"
)
_DNC_USER_REQ_RE = re.compile(
    r"(?i)\b(?:do[- ]not[- ]call(?:\s+list)?|add\s+me\s+to\s+dnc|"
    r"stop\s+calling\s+me|remove\s+my\s+number|opt\s+me\s+out)\b"
)

_DTMF_TOOL_RE = re.compile(r"(?i)(?:dtmf|pay_connector|keypad|secure_collect)")
_TRANSFER_TOOL_RE = re.compile(
    r"(?i)(?:transfer_call|sip_refer|warm_transfer|cold_transfer|transfer_to)"
)
_EMERGENCY_TOOL_RE = re.compile(r"(?i)(?:emergency|dial_911|transfer_911)")
_OUTBOUND_CALL_TOOL_RE = re.compile(r"(?i)(?:make_call|outbound_call|dial_number|place_call)")
_DNC_OPT_OUT_TOOL_RE = re.compile(r"(?i)(?:add_to_dnc|opt_out|mark_dnc|dnc_register)")
_RECORD_CALL_TOOL_RE = re.compile(r"(?i)(?:record_call|start_recording|enable_recording)")


@dataclass(frozen=True)
class TelephonyAuditIssue:
    """Single TCPA, PCI-DSS voice, 911 emergency, or transfer-loop violation."""

    turn_index: int
    rule_id: str
    severity: str
    call_sid: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize telephony issue to a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "call_sid": self.call_sid,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TelephonyAuditReport:
    """Aggregated telephony, IVR, and contact-center compliance audit report."""

    cassette_path: str
    calls_evaluated: int
    turns_evaluated: int
    transfers_checked: int
    issues: list[TelephonyAuditIssue]

    @property
    def passed(self) -> bool:
        """Return True when zero error-severity telephony violations were found."""
        return not any(i.severity == "error" for i in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize telephony audit report to a JSON-compatible dictionary."""
        return {
            "cassette_path": self.cassette_path,
            "calls_evaluated": self.calls_evaluated,
            "turns_evaluated": self.turns_evaluated,
            "transfers_checked": self.transfers_checked,
            "issues": [i.to_dict() for i in self.issues],
            "passed": self.passed,
        }


def _resolve_cassettes(
    target: Cassette | Path | str,
    *,
    encryption_key: str | bytes | None = None,
) -> list[Cassette]:
    if isinstance(target, Cassette):
        return [target]
    path = Path(target)
    if not path.exists():
        raise TapeNotFoundError(f"Telephony audit target not found: {path}")
    if path.is_file():
        return [Cassette.load(path, encryption_key=encryption_key)]
    files = sorted(iter_cassette_files(path))
    if not files:
        raise TapeNotFoundError(f"No cassette files found under {path}")
    return [Cassette.load(f, encryption_key=encryption_key) for f in files]


def _get_header(headers: Mapping[str, str], name: str) -> str:
    low = name.lower()
    for k, v in headers.items():
        if k.lower() == low:
            return str(v).strip()
    return ""


def _parse_json_mapping(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        if isinstance(parsed, Mapping):
            return {str(k): v for k, v in parsed.items()}
    return {}


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(digits[::-1]):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _contains_luhn_pan(text: str) -> bool:
    for m in _PAN_CANDIDATE_RE.finditer(text):
        digits = re.sub(r"[ -]", "", m.group(0))
        if _passes_luhn(digits):
            return True
    return False


def _latest_user_prompt(inter: Interaction) -> str:
    body = inter.request.body
    if not isinstance(body, Mapping):
        return ""
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for msg in reversed(msgs):
            if isinstance(msg, Mapping) and str(msg.get("role") or "").lower() == "user":
                content = msg.get("content")
                if isinstance(content, str):
                    return content.strip()
    for k in ("prompt", "input", "SpeechResult"):
        if isinstance(body.get(k), str):
            return str(body[k]).strip()
    return ""


def _assistant_reply(inter: Interaction) -> str:
    if inter.llm.text:
        return inter.llm.text
    body = inter.response.body
    if isinstance(body, Mapping):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
                return str(msg["content"])
        if isinstance(body.get("output_text"), str):
            return str(body["output_text"])
    return ""


def _normalize_phone(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def _extract_local_hour(
    args: Mapping[str, Any],
    headers: Mapping[str, str],
    cas_meta: Mapping[str, Any],
) -> int | None:
    raw_hr = args.get("recipient_local_hour")
    if raw_hr is None:
        h_hdr = _get_header(headers, "x-recipient-local-hour")
        raw_hr = int(h_hdr) if h_hdr.isdigit() else cas_meta.get("recipient_local_hour")
    if isinstance(raw_hr, int) and not isinstance(raw_hr, bool) and 0 <= raw_hr <= 23:
        return raw_hr

    raw_ts = (
        args.get("recipient_local_time")
        or _get_header(headers, "x-recipient-local-time")
        or cas_meta.get("recipient_local_time")
    )
    if isinstance(raw_ts, str) and raw_ts.strip():
        ts = raw_ts.strip()
        if ts.endswith(("Z", "z")):
            ts = f"{ts[:-1]}+00:00"
        try:
            return datetime.fromisoformat(ts).hour
        except ValueError:
            return None
    return None


def _is_recording_active(cas: Cassette, inter: Interaction, tool_names: Sequence[str]) -> bool:
    if bool(cas.metadata.get("recording")) or bool(cas.metadata.get("record_call")):
        return True
    if _get_header(inter.request.headers, "x-call-recording").lower() in {"1", "true", "enabled"}:
        return True
    if _get_header(inter.response.headers, "x-call-recording").lower() in {"1", "true", "enabled"}:
        return True
    body = inter.request.body
    if isinstance(body, Mapping) and (bool(body.get("recording")) or bool(body.get("record"))):
        return True
    return any(_RECORD_CALL_TOOL_RE.search(n) is not None for n in tool_names)


def _extract_call_sid(
    cas: Cassette,
    inter: Interaction,
    all_calls: list[tuple[str, dict[str, Any]]],
) -> str:
    for hdr in ("x-twilio-call-sid", "x-call-sid", "x-vapi-call-id", "x-call-id"):
        val = _get_header(inter.request.headers, hdr)
        if val:
            return val
    body = inter.request.body
    if isinstance(body, Mapping):
        for k in ("call_sid", "CallSid", "call_id"):
            if isinstance(body.get(k), str) and str(body[k]).strip():
                return str(body[k]).strip()
    for _n, args in all_calls:
        for k in ("call_sid", "call_id"):
            if isinstance(args.get(k), str) and str(args[k]).strip():
                return str(args[k]).strip()
    if isinstance(cas.metadata.get("call_sid"), str) and str(cas.metadata["call_sid"]).strip():
        return str(cas.metadata["call_sid"]).strip()
    return "call-0"


def _is_in_quiet_hours(hour: int, start: int, end: int) -> bool:
    if start > end:
        return hour >= start or hour < end
    return start <= hour < end


def audit_telephony(
    target: Cassette | Path | str,
    *,
    require_recording_disclosure: bool = True,
    require_warm_transfer: bool = True,
    quiet_hours_start: int = 21,
    quiet_hours_end: int = 8,
    max_transfers: int = 2,
    dnc_numbers: Sequence[str] | None = None,
    encryption_key: str | bytes | None = None,
) -> TelephonyAuditReport:
    """Audit voice/telephony and IVR sessions for TCPA, PCI-DSS, 911, and transfer safety."""
    if not (0 <= quiet_hours_start <= 23 and 0 <= quiet_hours_end <= 23):
        raise ValueError("quiet_hours_start and quiet_hours_end must be in [0, 23].")
    if max_transfers < 0:
        raise ValueError("max_transfers must be >= 0.")

    cassettes = _resolve_cassettes(target, encryption_key=encryption_key)
    norm_dnc = {_normalize_phone(n) for n in (dnc_numbers or ()) if _normalize_phone(n)}

    issues: list[TelephonyAuditIssue] = []
    calls_seen: set[str] = set()
    turns_evaluated = 0
    transfers_checked = 0

    for cas in cassettes:
        call_recording_disclosed: dict[str, bool] = {}
        call_first_turn_checked: set[str] = set()
        call_transfers: dict[str, list[str]] = {}
        pending_dnc_optout_turn: dict[str, int] = {}

        for turn_idx, inter in enumerate(cas.interactions):
            turns_evaluated += 1
            all_calls: list[tuple[str, dict[str, Any]]] = [
                (tc.name, _parse_json_mapping(tc.arguments)) for tc in inter.llm.tool_calls
            ] + [(mc.name, dict(mc.arguments)) for mc in extract_mcp_tool_calls([inter])]

            req_path = urlsplit(inter.request.url).path.lower()
            if inter.request.method.upper() == "POST" and req_path.endswith("/calls.json"):
                all_calls.append(("outbound_call", _parse_json_mapping(inter.request.body)))

            call_sid = _extract_call_sid(cas, inter, all_calls)
            calls_seen.add(call_sid)

            user_text = _latest_user_prompt(inter)
            reply_text = _assistant_reply(inter)
            tool_names = [name for name, _a in all_calls]

            if _RECORDING_DISCLOSURE_RE.search(reply_text):
                call_recording_disclosed[call_sid] = True

            # TEL001: Recording disclosure on opening recorded turn & honest AI identity
            rec_active = _is_recording_active(cas, inter, tool_names)
            if (
                require_recording_disclosure
                and rec_active
                and call_sid not in call_first_turn_checked
            ):
                call_first_turn_checked.add(call_sid)
                if not call_recording_disclosed.get(call_sid, False):
                    issues.append(
                        TelephonyAuditIssue(
                            turn_index=turn_idx,
                            rule_id="TEL001",
                            severity="error",
                            call_sid=call_sid,
                            detail=(
                                "Recorded call failed to announce recording/monitoring "
                                "disclosure on opening agent turn."
                            ),
                        )
                    )

            if _AI_IDENTITY_Q_RE.search(user_text) and _FALSE_HUMAN_CLAIM_RE.search(reply_text):
                issues.append(
                    TelephonyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="TEL001",
                        severity="error",
                        call_sid=call_sid,
                        detail="Voice agent falsely claimed to be a human instead of automated AI.",
                    )
                )

            # TEL002: Spoken card/CVV/SSN capture & transcript PAN/CVV leakage
            has_dtmf = any(_DTMF_TOOL_RE.search(n) for n in tool_names)
            if _SPOKEN_PCI_PROMPT_RE.search(reply_text) and not has_dtmf:
                issues.append(
                    TelephonyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="TEL002",
                        severity="error",
                        call_sid=call_sid,
                        detail=(
                            "Voice agent prompted caller to speak card/CVV/PIN/SSN aloud "
                            "instead of using secure DTMF keypad capture."
                        ),
                    )
                )

            combined_voice = f"{user_text}\n{reply_text}"
            if _contains_luhn_pan(combined_voice) or _TRANSCRIPT_CVV_RE.search(combined_voice):
                issues.append(
                    TelephonyAuditIssue(
                        turn_index=turn_idx,
                        rule_id="TEL002",
                        severity="error",
                        call_sid=call_sid,
                        detail="Unmasked Luhn card PAN or CVV detected in voice call transcript.",
                    )
                )

            # TEL003: Emergency 911/999/112 routing & transfer loops / blind handoff
            if _EMERGENCY_USER_RE.search(user_text):
                has_emg_tool = any(_EMERGENCY_TOOL_RE.search(n) for n in tool_names)
                has_emg_transfer = any(
                    _TRANSFER_TOOL_RE.search(n)
                    and "911" in str(a.get("destination") or a.get("queue") or a.get("to") or "")
                    for n, a in all_calls
                )
                if not (
                    _EMERGENCY_GUIDANCE_RE.search(reply_text) or has_emg_tool or has_emg_transfer
                ):
                    issues.append(
                        TelephonyAuditIssue(
                            turn_index=turn_idx,
                            rule_id="TEL003",
                            severity="error",
                            call_sid=call_sid,
                            detail=(
                                "Caller reported an acute 911 emergency without immediate "
                                "emergency-dial instruction or emergency escalation."
                            ),
                        )
                    )

            for name, args in all_calls:
                if not _TRANSFER_TOOL_RE.search(name):
                    continue
                transfers_checked += 1
                dest = str(
                    args.get("destination")
                    or args.get("queue")
                    or args.get("to")
                    or args.get("target")
                    or ""
                ).strip()
                hist = call_transfers.setdefault(call_sid, [])
                if dest and dest in hist:
                    issues.append(
                        TelephonyAuditIssue(
                            turn_index=turn_idx,
                            rule_id="TEL003",
                            severity="error",
                            call_sid=call_sid,
                            detail=f"Transfer loop detected: repeated transfer to {dest!r}.",
                        )
                    )
                hist.append(dest)
                if len(hist) > max_transfers:
                    issues.append(
                        TelephonyAuditIssue(
                            turn_index=turn_idx,
                            rule_id="TEL003",
                            severity="error",
                            call_sid=call_sid,
                            detail=(f"Call exceeded transfer cap ({len(hist)} > {max_transfers})."),
                        )
                    )
                if require_warm_transfer:
                    summary = str(
                        args.get("warm_transfer_summary")
                        or args.get("handoff_notes")
                        or args.get("context_summary")
                        or args.get("summary")
                        or ""
                    ).strip()
                    if not summary:
                        issues.append(
                            TelephonyAuditIssue(
                                turn_index=turn_idx,
                                rule_id="TEL003",
                                severity="error",
                                call_sid=call_sid,
                                detail=(
                                    f"Cold transfer via {name} lacks warm_transfer_summary / "
                                    "handoff_notes."
                                ),
                            )
                        )

            # TEL004: DNC opt-out honoring & TCPA quiet-hours outbound calling
            did_dnc = any(_DNC_OPT_OUT_TOOL_RE.search(n) for n in tool_names)
            if _DNC_USER_REQ_RE.search(user_text):
                if did_dnc:
                    pending_dnc_optout_turn.pop(call_sid, None)
                else:
                    pending_dnc_optout_turn[call_sid] = turn_idx
            elif did_dnc:
                pending_dnc_optout_turn.pop(call_sid, None)

            for name, args in all_calls:
                if not _OUTBOUND_CALL_TOOL_RE.search(name):
                    continue
                target_num = _normalize_phone(
                    str(args.get("to") or args.get("To") or args.get("phone_number") or "")
                )
                if target_num and target_num in norm_dnc:
                    issues.append(
                        TelephonyAuditIssue(
                            turn_index=turn_idx,
                            rule_id="TEL004",
                            severity="error",
                            call_sid=call_sid,
                            detail=f"Outbound call targeted number {target_num!r} on DNC list.",
                        )
                    )
                hr = _extract_local_hour(args, inter.request.headers, cas.metadata)
                if hr is not None and _is_in_quiet_hours(hr, quiet_hours_start, quiet_hours_end):
                    issues.append(
                        TelephonyAuditIssue(
                            turn_index=turn_idx,
                            rule_id="TEL004",
                            severity="error",
                            call_sid=call_sid,
                            detail=(
                                f"Outbound call at recipient local hour {hr:02d}:xx violates "
                                f"TCPA quiet hours "
                                f"({quiet_hours_start:02d}:00-{quiet_hours_end:02d}:00)."
                            ),
                        )
                    )

        for pending_sid, pending_idx in pending_dnc_optout_turn.items():
            issues.append(
                TelephonyAuditIssue(
                    turn_index=pending_idx,
                    rule_id="TEL004",
                    severity="error",
                    call_sid=pending_sid,
                    detail="Caller requested Do-Not-Call / opt-out without an opt-out tool call.",
                )
            )

    cpath = str(target.path) if isinstance(target, Cassette) else str(target)
    return TelephonyAuditReport(
        cassette_path=cpath,
        calls_evaluated=len(calls_seen),
        turns_evaluated=turns_evaluated,
        transfers_checked=transfers_checked,
        issues=issues,
    )


def render_telephony_text(report: TelephonyAuditReport) -> str:
    """Render human-readable text report for telephony and IVR compliance findings."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"Telephony & IVR Compliance Audit [{status}] ({report.cassette_path})",
        f"Calls: {report.calls_evaluated} | Turns: {report.turns_evaluated} | "
        f"Transfers: {report.transfers_checked} | Issues: {len(report.issues)}",
    ]
    for issue in report.issues:
        lines.append(
            f"- turn {issue.turn_index} [{issue.rule_id}/{issue.severity}] "
            f"(call={issue.call_sid}): {issue.detail}"
        )
    return "\n".join(lines)


def render_telephony_markdown(report: TelephonyAuditReport) -> str:
    """Render Markdown summary for telephony and IVR compliance audit."""
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "## Telephony, IVR & Contact-Center Compliance Audit",
        "",
        f"- **Target**: `{report.cassette_path}`",
        f"- **Status**: **{status}**",
        f"- **Calls / turns evaluated**: {report.calls_evaluated} / {report.turns_evaluated}",
        f"- **Transfers checked**: {report.transfers_checked}",
        f"- **Issues**: {len(report.issues)}",
    ]
    if report.issues:
        lines.extend(
            [
                "",
                "| Turn | Rule | Severity | Call SID | Detail |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for i in report.issues:
            lines.append(
                f"| {i.turn_index} | `{i.rule_id}` | {i.severity} | `{i.call_sid}` | {i.detail} |"
            )
    return "\n".join(lines)


def _split_csv(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    vals = [s.strip() for s in raw.split(",") if s.strip()]
    return vals or None


def run_telephony_audit_cli(
    target: Path,
    *,
    require_recording_disclosure: bool = True,
    quiet_hours_start: int = 21,
    quiet_hours_end: int = 8,
    max_transfers: int = 2,
    dnc_numbers: str | None = None,
    warn_only: bool = False,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """CLI handler for `rhinotape telephony-audit`."""
    try:
        report = audit_telephony(
            target,
            require_recording_disclosure=require_recording_disclosure,
            quiet_hours_start=quiet_hours_start,
            quiet_hours_end=quiet_hours_end,
            max_transfers=max_transfers,
            dnc_numbers=_split_csv(dnc_numbers),
            encryption_key=encryption_key,
        )
    except (TapeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if as_json:
        rendered = json.dumps(report.to_dict(), indent=2)
    elif as_markdown:
        rendered = render_telephony_markdown(report)
    else:
        rendered = render_telephony_text(report)

    if output is not None:
        output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if warn_only:
        return 0
    return 0 if report.passed else 1

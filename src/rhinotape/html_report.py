"""Self-contained, XSS-safe interactive HTML trace viewer for rhinotape cassettes."""

from __future__ import annotations

import html
import json
import math
import sys
from collections.abc import Iterable, Sequence
from io import StringIO
from typing import Any

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction

_MAX_SEARCH_CHARS = 2000
# Python <3.13 uses pure-Python _make_iterencode for indent!=None; >=3.13 uses C _json.
_USE_ITERENCODE_PREFIX: bool = sys.hexversion < 0x030D0000
_PLAIN_JSON_SCALARS = frozenset((str, int, float, bool, type(None)))

_BASE_CSS = """
:root { color-scheme: light dark; --bg: #0f172a; --card: #1e293b; --fg: #e2e8f0;
  --muted: #94a3b8; --border: #334155; --accent: #38bdf8; --ok: #22c55e; --err: #ef4444; }
@media (prefers-color-scheme: light) {
  :root { --bg: #f8fafc; --card: #ffffff; --fg: #0f172a; --muted: #475569; --border: #cbd5e1;
    --accent: #0284c7; --ok: #16a34a; --err: #dc2626; }
}
body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--fg);
  margin: 0; padding: 24px; line-height: 1.5; }
.wrap { max-width: 1120px; margin: 0 auto; }
h1 { margin: 0 0 16px; font-size: 1.5rem; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px; margin-bottom: 20px; }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px 16px; }
.kpi .label { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; }
.kpi .val { font-size: 1.35rem; font-weight: 700; margin-top: 4px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  margin-bottom: 12px; padding: 12px 16px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem;
  border: 1px solid var(--border); margin-right: 6px; }
.ok { color: var(--ok); border-color: var(--ok); }
.err { color: var(--err); border-color: var(--err); }
pre { background: rgba(0,0,0,0.2); padding: 10px; border-radius: 6px; overflow-x: auto;
  font-size: 0.82rem; white-space: pre-wrap; word-break: break-word; }
.bar-wrap { height: 6px; background: var(--border); border-radius: 3px; margin: 8px 0; }
.bar { height: 100%; background: var(--accent); border-radius: 3px; }
.controls { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; }
.controls input, .controls select { background: var(--card); color: var(--fg);
  border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 0.9rem; }
"""


_FILTER_JS = """
(function() {
  const q = document.getElementById('tape-search');
  const prov = document.getElementById('tape-provider');
  const st = document.getElementById('tape-status');
  const cards = document.querySelectorAll('.card');
  const summary = document.getElementById('tape-filter-summary');
  const empty = document.getElementById('tape-filter-empty');
  const kpis = ['calls', 'tokens', 'cached-reasoning', 'cost', 'latency']
    .map(name => document.getElementById('tape-kpi-' + name));
  const totals = kpis.map(el => el.textContent);
  const number = new Intl.NumberFormat('en-US');
  function apply() {
    const term = (q.value || '').toLowerCase();
    const p = prov.value;
    const s = st.value;
    let calls = 0, tokens = 0, cached = 0, reasoning = 0, cost = 0, latency = 0;
    cards.forEach(el => {
      const row = el.dataset;
      const okQ = !term || (row.search || '').includes(term);
      const okP = !p || row.provider === p;
      const code = parseInt(row.status || '0', 10);
      const okS = !s || (s === 'ok' ? code < 400 : code >= 400);
      const visible = okQ && okP && okS;
      el.hidden = !visible;
      if (!visible) return;
      calls++;
      tokens += Number(row.tokens);
      cached += Number(row.cached);
      reasoning += Number(row.reasoning);
      cost += Number(row.cost);
      latency += Number(row.latency);
    });
    const filtered = [
      String(calls),
      number.format(tokens),
      number.format(cached) + ' / ' + number.format(reasoning),
      '$' + cost.toFixed(6),
      latency.toFixed(1) + 'ms'
    ];
    const values = calls === cards.length ? totals : filtered;
    kpis.forEach((el, i) => { el.textContent = values[i]; });
    summary.textContent = 'Showing ' + calls + ' of ' + cards.length;
    empty.hidden = calls !== 0 || cards.length === 0;
  }
  q.addEventListener('input', apply);
  prov.addEventListener('change', apply);
  st.addEventListener('change', apply);
})();
"""


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n... [truncated {omitted} chars]"


def _join_chunks_bounded(chunks: tuple[str, ...], max_chars: int) -> str:
    total_len = sum(len(c) for c in chunks)
    if total_len <= max_chars:
        return "".join(chunks)
    collected: list[str] = []
    remaining = max_chars
    for c in chunks:
        if remaining <= 0:
            break
        if len(c) <= remaining:
            collected.append(c)
            remaining -= len(c)
        else:
            collected.append(c[:remaining])
            remaining = 0
    omitted = total_len - max_chars
    return f"{''.join(collected)}\n... [truncated {omitted} chars]"


def _is_plain_json(value: Any, active: set[int]) -> bool:
    """Return True if Python iterencode(indent=2) matches C json.dumps(indent=2)."""
    kind = type(value)
    if kind in _PLAIN_JSON_SCALARS:
        return True
    if kind is dict:
        for key in value:
            if type(key) is not str:
                return False
        children: Iterable[Any] = value.values()
    elif kind is list or kind is tuple:
        children = value
    else:
        return False
    identity = id(value)
    if identity in active:
        return False
    active.add(identity)
    try:
        for child in children:
            if type(child) not in _PLAIN_JSON_SCALARS and not _is_plain_json(child, active):
                return False
        return True
    finally:
        active.remove(identity)


def _fmt_json_prefix(body: Any, max_chars: int) -> str:
    chunks = iter(json.JSONEncoder(indent=2, ensure_ascii=False).iterencode(body))
    remaining = max_chars
    with StringIO() as prefix:
        for chunk in chunks:
            if len(chunk) > remaining:
                prefix.write(chunk[:remaining])
                omitted = len(chunk) - remaining
                del chunk
                omitted += sum(map(len, chunks))
                return f"{prefix.getvalue()}\n... [truncated {omitted} chars]"
            prefix.write(chunk)
            remaining -= len(chunk)
        return prefix.getvalue()


def _fmt_body(body: Any, max_chars: int) -> str:
    if body is None:
        return ""
    if isinstance(body, (dict, list)):
        try:
            if _USE_ITERENCODE_PREFIX or _is_plain_json(body, set()):
                return _fmt_json_prefix(body, max_chars)
        except RecursionError:
            # The accelerated encoder can handle deeper nesting on some Python versions.
            pass
        return _truncate_text(json.dumps(body, indent=2, ensure_ascii=False), max_chars)
    return _truncate_text(str(body), max_chars)


def _render_interaction_card(
    cassette_name: str,
    idx: int,
    inter: Interaction,
    max_latency: float,
    *,
    show_cassette_badge: bool = False,
    max_body_chars: int = 50000,
) -> str:
    status = inter.response.status_code
    status_cls = "ok" if status < 400 else "err"
    safe_lat = (
        inter.latency_ms if (math.isfinite(inter.latency_ms) and inter.latency_ms > 0.0) else 0.0
    )
    if safe_lat > 0.0 and math.isfinite(max_latency) and max_latency > 0.0:
        pct = max(0.0, min(100.0, (safe_lat / max_latency) * 100.0))
    else:
        pct = 0.0
    lat_label = (
        f"{inter.latency_ms:.1f}ms"
        if math.isfinite(inter.latency_ms) and inter.latency_ms >= 0.0
        else "n/a"
    )
    provider = html.escape(inter.llm.provider)
    model = html.escape(inter.llm.model or "-")
    url = html.escape(inter.request.url)
    method = html.escape(inter.request.method)
    cassette_badge = (
        f"<span class='badge'>{html.escape(cassette_name)}</span>" if show_cassette_badge else ""
    )
    stream_badge = "<span class='badge'>SSE</span>" if inter.llm.is_stream else ""
    ttft_badge = (
        f"<span class='badge'>TTFT {inter.llm.ttft_ms:.1f}ms</span>"
        if inter.llm.ttft_ms is not None and math.isfinite(inter.llm.ttft_ms)
        else ""
    )
    tps_badge = (
        f"<span class='badge'>{inter.llm.tokens_per_second:.1f} tok/s</span>"
        if inter.llm.tokens_per_second is not None and math.isfinite(inter.llm.tokens_per_second)
        else ""
    )
    raw_tools = ", ".join(tc.name for tc in inter.llm.tool_calls)

    details: list[str] = []
    if inter.llm.thinking:
        thinking_txt = _truncate_text(inter.llm.thinking, max_body_chars)
        details.append(f"<strong>Thinking</strong><pre>{html.escape(thinking_txt)}</pre>")
    if inter.llm.text:
        resp_txt = _truncate_text(inter.llm.text, max_body_chars)
        details.append(f"<strong>Response Text</strong><pre>{html.escape(resp_txt)}</pre>")
    if inter.llm.tool_calls:
        tc_json = _truncate_text(
            json.dumps([tc.to_dict() for tc in inter.llm.tool_calls], indent=2, ensure_ascii=False),
            max_body_chars,
        )
        details.append(f"<strong>Tool Calls</strong><pre>{html.escape(tc_json)}</pre>")
    req_txt = _fmt_body(inter.request.body, max_body_chars)
    if req_txt:
        details.append(f"<strong>Request Body</strong><pre>{html.escape(req_txt)}</pre>")
    if inter.response.stream_chunks is not None:
        stream_txt = _join_chunks_bounded(inter.response.stream_chunks, max_body_chars)
        details.append(
            f"<strong>Stream ({len(inter.response.stream_chunks)} chunks)</strong>"
            f"<pre>{html.escape(stream_txt)}</pre>"
        )
    else:
        resp_body_txt = _fmt_body(inter.response.body, max_body_chars)
        if resp_body_txt:
            details.append(f"<strong>Response Body</strong><pre>{html.escape(resp_body_txt)}</pre>")

    # Capped per field so a long response cannot push thinking or the prompt out of the index.
    extra_chars = min(max_body_chars, _MAX_SEARCH_CHARS)
    raw_search = " ".join(
        (
            cassette_name,
            inter.llm.provider,
            inter.llm.model or "",
            inter.request.url,
            raw_tools,
            inter.llm.text[:_MAX_SEARCH_CHARS],
            (inter.llm.thinking or "")[:extra_chars],
            req_txt[:extra_chars],
        )
    ).lower()
    search_blob = html.escape(raw_search, quote=True)
    cost_val = inter.llm.estimated_cost_usd if math.isfinite(inter.llm.estimated_cost_usd) else 0.0
    return (
        f"<div class='card' data-provider='{provider}' data-status='{status}' "
        f"data-search='{search_blob}' data-tokens='{inter.llm.usage.total_tokens}' "
        f"data-cached='{inter.llm.usage.cached_input_tokens}' "
        f"data-reasoning='{inter.llm.usage.reasoning_tokens}' "
        f"data-cost='{cost_val}' data-latency='{safe_lat}'>"
        f"<details><summary>"
        f"{cassette_badge}"
        f"<span class='badge {status_cls}'>{status}</span>"
        f"<span class='badge'>{provider}</span>"
        f"<span class='badge'>{model}</span>{stream_badge}{ttft_badge}{tps_badge}"
        f"<strong>[{idx}] {method} {url}</strong> "
        f"<span style='color:var(--muted)'>({lat_label} | "
        f"{inter.llm.usage.total_tokens} tok | ${cost_val:.6f})</span>"
        f"</summary>"
        f"<div class='bar-wrap'><div class='bar' style='width:{pct:.1f}%'></div></div>"
        + "".join(details)
        + "</details></div>"
    )


def render_html_report(
    cassettes: Sequence[Cassette],
    *,
    title: str = "rhinotape Trace",
    max_body_chars: int = 50000,
) -> str:
    """Render one or more cassettes into a self-contained HTML report."""
    if (
        isinstance(max_body_chars, bool)
        or not isinstance(max_body_chars, int)
        or max_body_chars < 0
    ):
        raise ValueError("max_body_chars must be an integer >= 0")
    all_interactions = [
        (c.path.name, idx, inter)
        for c in cassettes
        for idx, inter in enumerate(c.interactions, start=1)
    ]
    total_calls = len(all_interactions)
    total_tokens = sum(inter.llm.usage.total_tokens for _, _, inter in all_interactions)
    total_cached = sum(inter.llm.usage.cached_input_tokens for _, _, inter in all_interactions)
    total_reasoning = sum(inter.llm.usage.reasoning_tokens for _, _, inter in all_interactions)
    total_cost = round(
        sum(
            inter.llm.estimated_cost_usd
            for _, _, inter in all_interactions
            if math.isfinite(inter.llm.estimated_cost_usd)
        ),
        8,
    )
    valid_latencies = [
        inter.latency_ms
        for _, _, inter in all_interactions
        if math.isfinite(inter.latency_ms) and inter.latency_ms > 0.0
    ]
    total_latency = round(sum(valid_latencies), 1)
    max_latency = max(valid_latencies, default=0.0)
    show_cassette_badge = len(cassettes) > 1

    providers = sorted({inter.llm.provider for _, _, inter in all_interactions})
    prov_opts = "".join(
        f"<option value='{html.escape(p, quote=True)}'>{html.escape(p)}</option>" for p in providers
    )
    controls_html = (
        "<div class='controls'>"
        "<input id='tape-search' type='search' placeholder='Filter by model, tool, URL, text...'>"
        f"<select id='tape-provider'><option value=''>All providers</option>{prov_opts}</select>"
        "<select id='tape-status'><option value=''>All statuses</option>"
        "<option value='ok'>2xx/3xx OK</option><option value='err'>4xx/5xx Errors</option></select>"
        "</div>"
    )

    cards_html = "\n".join(
        _render_interaction_card(
            cname,
            idx,
            inter,
            max_latency,
            show_cassette_badge=show_cassette_badge,
            max_body_chars=max_body_chars,
        )
        for cname, idx, inter in all_interactions
    )

    esc_title = html.escape(title)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>{esc_title}</title>",
        f"<style>{_BASE_CSS}</style>",
        "</head><body><div class='wrap'>",
        f"<h1>{esc_title}</h1>",
        "<div class='kpis'>",
        f"<div class='kpi'><div class='label'>Cassettes (total)</div>"
        f"<div class='val'>{len(cassettes)}</div></div>",
        f"<div class='kpi'><div class='label'>Calls</div>"
        f"<div class='val' id='tape-kpi-calls'>{total_calls}</div></div>",
        f"<div class='kpi'><div class='label'>Tokens</div>"
        f"<div class='val' id='tape-kpi-tokens'>{total_tokens:,}</div></div>",
        f"<div class='kpi'><div class='label'>Cached / Reasoning</div>"
        "<div class='val' id='tape-kpi-cached-reasoning'>"
        f"{total_cached:,} / {total_reasoning:,}</div></div>",
        f"<div class='kpi'><div class='label'>Est. Cost</div>"
        f"<div class='val' id='tape-kpi-cost'>${total_cost:.6f}</div></div>",
        f"<div class='kpi'><div class='label'>Total Latency</div>"
        f"<div class='val' id='tape-kpi-latency'>{total_latency:.1f}ms</div></div>",
        "</div>",
        controls_html,
        f"<p id='tape-filter-summary' role='status'>Showing {total_calls} of {total_calls}</p>",
        "<p id='tape-filter-empty' hidden>No interactions match the current filters.</p>",
        cards_html or "<p>No interactions recorded.</p>",
        f"</div><script>{_FILTER_JS}</script></body></html>\n",
    ]
    return "\n".join(parts)

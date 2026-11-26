"""Self-contained zero-CDN dark-mode web console for `rhinotape serve --ui`."""

from __future__ import annotations

import html

_CONSOLE_CSS = """
:root {
  color-scheme: dark;
  --bg: #0b1120;
  --surface: #111827;
  --card: #1e293b;
  --fg: #e2e8f0;
  --muted: #94a3b8;
  --border: #334155;
  --accent: #38bdf8;
  --accent-dim: rgba(56, 189, 248, 0.14);
  --ok: #22c55e;
  --warn: #f59e0b;
  --err: #ef4444;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 20px;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg);
  color: var(--fg);
  font-size: 14px;
  line-height: 1.5;
}
.shell { max-width: 1360px; margin: 0 auto; }
header.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 18px;
  margin-bottom: 16px;
}
.brand { display: flex; align-items: center; gap: 10px; }
.brand h1 { margin: 0; font-size: 1.15rem; font-weight: 700; letter-spacing: -0.01em; }
.kpis { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.kpi {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 12px;
  min-width: 96px;
}
.kpi .lbl { font-size: 0.7rem; text-transform: uppercase; color: var(--muted); }
.kpi .val { font-size: 0.95rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.actions { display: flex; gap: 8px; align-items: center; }
button, select, input, textarea {
  font: inherit;
  color: var(--fg);
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 6px 10px;
}
button {
  cursor: pointer;
  background: var(--card);
  font-weight: 600;
  min-height: 36px;
  padding: 6px 14px;
}
button.primary { background: var(--accent); color: #082f49; border-color: var(--accent); }
button.danger { border-color: var(--err); color: #fca5a5; }
button:hover { filter: brightness(1.08); }
button:focus-visible, select:focus-visible, input:focus-visible, textarea:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.status-banner {
  min-height: 22px;
  margin-bottom: 12px;
  font-size: 0.85rem;
  color: var(--accent);
}
.grid {
  display: grid;
  grid-template-columns: 360px 1fr;
  gap: 16px;
  align-items: start;
}
@media (max-width: 960px) {
  .grid { grid-template-columns: 1fr; }
}
.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  margin-bottom: 16px;
}
.panel h2 {
  margin: 0 0 12px;
  font-size: 0.95rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
}
.field { display: flex; flex-direction: column; gap: 4px; margin-bottom: 10px; }
.field-row { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; }
.field label, .field-row label { font-size: 0.82rem; color: var(--muted); }
.btn-row { display: flex; gap: 8px; margin-top: 8px; }
.stream-list {
  max-height: 300px;
  overflow-y: auto;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--bg);
}
.stream-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  width: 100%;
  text-align: left;
  border: 0;
  border-bottom: 1px solid var(--border);
  border-radius: 0;
  background: transparent;
  padding: 8px 12px;
  font-weight: 500;
}
.stream-row:hover, .stream-row.active { background: var(--accent-dim); }
.pill {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 700;
  border: 1px solid var(--border);
}
.pill.ok { color: var(--ok); border-color: var(--ok); }
.pill.err { color: var(--err); border-color: var(--err); }
.pill.warn { color: var(--warn); border-color: var(--warn); }
.inspector-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-top: 12px;
}
@media (max-width: 800px) {
  .inspector-grid { grid-template-columns: 1fr; }
}
pre.codebox {
  margin: 4px 0 0;
  padding: 10px;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  max-height: 260px;
  overflow: auto;
  font-size: 0.78rem;
  white-space: pre-wrap;
  word-break: break-word;
}
textarea.editor {
  width: 100%;
  min-height: 150px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.8rem;
  resize: vertical;
}
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
"""

_CONSOLE_JS = """
(function() {
  'use strict';

  const el = (id) => document.getElementById(id);
  const state = {
    streamItems: [],
    loadedItems: [],
    selectedStreamIdx: -1
  };

  function setStatus(msg, isError) {
    const banner = el('status-banner');
    banner.textContent = msg;
    banner.style.color = isError ? 'var(--err)' : 'var(--accent)';
  }

  function formatJson(val) {
    if (val === undefined || val === null) {
      return '';
    }
    if (typeof val === 'string') {
      return val;
    }
    try {
      return JSON.stringify(val, null, 2);
    } catch (_err) {
      return String(val);
    }
  }

  async function apiJson(path, opts) {
    const resp = await fetch(path, opts || {});
    const rawText = await resp.text();
    let data = {};
    if (rawText) {
      try {
        data = JSON.parse(rawText);
      } catch (_err) {
        data = {};
      }
    }
    if (!resp.ok) {
      const detail = data.detail || data.error || ('HTTP ' + resp.status);
      throw new Error(String(detail));
    }
    return data;
  }

  async function refreshStats() {
    try {
      const [health, stats] = await Promise.all([
        apiJson('/__tape__/health'),
        apiJson('/__tape__/stats')
      ]);
      el('kpi-mode').textContent = health.mode || '-';
      const calls = (stats.served_requests || 0) + (stats.recorded_interactions || 0);
      el('kpi-calls').textContent = calls + ' / ' + (stats.loaded_interactions || 0);
      el('kpi-tokens').textContent = String(stats.total_tokens || 0);
      const cost = Number(stats.estimated_cost_usd || 0);
      el('kpi-cost').textContent = '$' + cost.toFixed(6);
    } catch (err) {
      setStatus('Stats refresh error: ' + err.message, true);
    }
  }

  function renderStreamList() {
    const container = el('stream-list');
    container.replaceChildren();
    if (state.streamItems.length === 0) {
      const empty = document.createElement('div');
      empty.style.padding = '12px';
      empty.style.color = 'var(--muted)';
      empty.textContent = 'Waiting for requests...';
      container.appendChild(empty);
      return;
    }
    state.streamItems.forEach((item, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'stream-row' + (idx === state.selectedStreamIdx ? ' active' : '');

      const left = document.createElement('span');
      const code = Number(item.status_code || 0);
      const pill = document.createElement('span');
      pill.className = 'pill ' + (code < 400 ? 'ok' : 'err');
      pill.textContent = String(code);
      left.appendChild(pill);

      const label = document.createElement('span');
      label.style.marginLeft = '8px';
      label.textContent = (item.method || 'POST') + ' ' + (item.url || '');
      left.appendChild(label);

      const right = document.createElement('span');
      right.style.color = 'var(--muted)';
      right.style.fontSize = '0.78rem';
      const lat = Number(item.latency_ms || 0).toFixed(1) + 'ms';
      const model = item.model ? (item.model + ' | ') : '';
      right.textContent = model + lat;

      btn.appendChild(left);
      btn.appendChild(right);
      btn.addEventListener('click', () => selectStreamItem(idx));
      container.appendChild(btn);
    });
  }

  function selectStreamItem(idx) {
    state.selectedStreamIdx = idx;
    renderStreamList();
    const item = state.streamItems[idx];
    if (!item) {
      return;
    }
    el('inspect-req').textContent = formatJson({
      method: item.method,
      url: item.url,
      headers: item.request_headers || {},
      body: item.request_body
    });
    el('inspect-resp').textContent = formatJson({
      status_code: item.status_code,
      headers: item.response_headers || {},
      body: item.response_body !== undefined ? item.response_body : item.text,
      stream_chunks: item.stream_chunks || null,
      usage: item.usage || null,
      tool_calls: item.tool_calls || []
    });
  }

  function renderLoadedOptions() {
    const sel = el('patch-index');
    const prev = sel.value;
    sel.replaceChildren();
    if (state.loadedItems.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No loaded interactions';
      sel.appendChild(opt);
      el('patch-status').value = '200';
      el('patch-body').value = '';
      return;
    }
    state.loadedItems.forEach((item, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      const summary = '[' + idx + '] ' + item.method + ' ' + item.url;
      opt.textContent = summary + ' (' + item.status_code + ')';
      sel.appendChild(opt);
    });
    const targetIdx = (prev !== '' && Number(prev) < state.loadedItems.length) ? Number(prev) : 0;
    sel.value = String(targetIdx);
    populatePatchEditor(targetIdx);
  }

  function populatePatchEditor(idx) {
    const item = state.loadedItems[idx];
    if (!item) {
      return;
    }
    el('patch-status').value = String(item.status_code || 200);
    if (item.response_body !== null && item.response_body !== undefined) {
      el('patch-body').value = formatJson(item.response_body);
    } else if (Array.isArray(item.stream_chunks)) {
      el('patch-body').value = item.stream_chunks.join('');
    } else {
      el('patch-body').value = '';
    }
  }

  async function refreshInteractions() {
    try {
      const data = await apiJson('/__tape__/interactions');
      state.loadedItems = Array.isArray(data.loaded) ? data.loaded : [];
      if (state.streamItems.length === 0 && Array.isArray(data.interactions)) {
        state.streamItems = data.interactions.slice().reverse().slice(0, 200);
      }
      renderLoadedOptions();
      renderStreamList();
    } catch (err) {
      setStatus('Failed to load interactions: ' + err.message, true);
    }
  }

  function applyChaosForm(cfg) {
    el('chaos-enabled').checked = Boolean(cfg.enabled);
    const failSel = el('chaos-fail-status');
    const failVal = cfg.fail_status ? String(cfg.fail_status) : '';
    if (failVal && !Array.from(failSel.options).some((o) => o.value === failVal)) {
      const customOpt = document.createElement('option');
      customOpt.value = failVal;
      customOpt.textContent = failVal + ' Custom HTTP Fault';
      failSel.appendChild(customOpt);
    }
    failSel.value = failVal;
    el('chaos-fail-rate').value = cfg.fail_rate !== undefined ? String(cfg.fail_rate) : '1';
    el('chaos-seed').value = (cfg.seed !== null && cfg.seed !== undefined) ? String(cfg.seed) : '';
    el('chaos-latency').value = String(cfg.extra_latency_ms || 0);
    el('chaos-corrupt-json').checked = Boolean(cfg.corrupt_json);
    el('chaos-truncate-chunks').value = (
      cfg.truncate_stream_chunks !== null && cfg.truncate_stream_chunks !== undefined
    ) ? String(cfg.truncate_stream_chunks) : '';
  }

  async function refreshChaos() {
    try {
      const cfg = await apiJson('/__tape__/chaos');
      applyChaosForm(cfg);
    } catch (err) {
      setStatus('Chaos state error: ' + err.message, true);
    }
  }

  el('btn-chaos-apply').addEventListener('click', async () => {
    const rawFailStatus = el('chaos-fail-status').value;
    const rawSeed = el('chaos-seed').value.trim();
    const rawTrunc = el('chaos-truncate-chunks').value.trim();
    const payload = {
      enabled: el('chaos-enabled').checked,
      fail_status: rawFailStatus ? Number(rawFailStatus) : null,
      fail_rate: Number(el('chaos-fail-rate').value || 1),
      seed: rawSeed !== '' ? Number(rawSeed) : null,
      extra_latency_ms: Number(el('chaos-latency').value || 0),
      corrupt_json: el('chaos-corrupt-json').checked,
      truncate_stream_chunks: rawTrunc !== '' ? Number(rawTrunc) : null
    };
    try {
      const updated = await apiJson('/__tape__/chaos', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      applyChaosForm(updated);
      setStatus('Chaos settings updated.', false);
    } catch (err) {
      setStatus('Chaos error: ' + err.message, true);
    }
  });

  el('btn-chaos-disable').addEventListener('click', async () => {
    try {
      const updated = await apiJson('/__tape__/chaos', { method: 'DELETE' });
      applyChaosForm(updated);
      setStatus('Chaos disabled.', false);
    } catch (err) {
      setStatus('Chaos disable error: ' + err.message, true);
    }
  });

  el('patch-index').addEventListener('change', (ev) => {
    const idx = Number(ev.target.value);
    if (!Number.isNaN(idx)) {
      populatePatchEditor(idx);
    }
  });

  el('btn-patch-save').addEventListener('click', async () => {
    const rawIdx = el('patch-index').value;
    if (rawIdx === '') {
      setStatus('No interaction selected to patch.', true);
      return;
    }
    const statusCode = Number(el('patch-status').value);
    const rawText = el('patch-body').value;
    let parsedBody = rawText;
    const trimmed = rawText.trim();
    if (trimmed === '') {
      parsedBody = null;
    } else {
      try {
        parsedBody = JSON.parse(rawText);
      } catch (_err) {
        parsedBody = rawText;
      }
    }
    try {
      await apiJson('/__tape__/interactions/' + rawIdx, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status_code: statusCode, body: parsedBody })
      });
      setStatus('Patched interaction [' + rawIdx + '] in memory.', false);
      await refreshInteractions();
    } catch (err) {
      setStatus('Patch error: ' + err.message, true);
    }
  });

  el('btn-reset').addEventListener('click', async () => {
    try {
      await apiJson('/__tape__/reset', { method: 'POST' });
      state.streamItems = [];
      state.selectedStreamIdx = -1;
      el('inspect-req').textContent = 'Select a stream row to inspect request.';
      el('inspect-resp').textContent = 'Select a stream row to inspect response.';
      await Promise.all([refreshStats(), refreshInteractions()]);
      setStatus('Server replay queues and counters reset.', false);
    } catch (err) {
      setStatus('Reset error: ' + err.message, true);
    }
  });

  el('btn-save').addEventListener('click', async () => {
    try {
      const res = await apiJson('/__tape__/save', { method: 'POST' });
      setStatus('Saved ' + res.interactions + ' interaction(s) to ' + res.path, false);
    } catch (err) {
      setStatus('Save error: ' + err.message, true);
    }
  });

  function connectEvents() {
    const badge = el('sse-status');
    const es = new EventSource('/__tape__/events');
    es.onopen = () => {
      badge.textContent = 'Connected';
      badge.className = 'pill ok';
    };
    es.onerror = () => {
      badge.textContent = 'Reconnecting';
      badge.className = 'pill warn';
    };
    es.addEventListener('interaction', (ev) => {
      try {
        const item = JSON.parse(ev.data);
        state.streamItems.unshift(item);
        if (state.streamItems.length > 200) {
          state.streamItems.pop();
        }
        if (state.selectedStreamIdx >= 0) {
          state.selectedStreamIdx = Math.min(
            state.selectedStreamIdx + 1,
            state.streamItems.length - 1
          );
        }
        renderStreamList();
        if (state.selectedStreamIdx === -1) {
          selectStreamItem(0);
        }
        refreshStats();
      } catch (_err) {
        // Ignore malformed frame
      }
    });
    es.addEventListener('chaos', (ev) => {
      try {
        const payload = JSON.parse(ev.data);
        if (payload && payload.chaos) {
          applyChaosForm(payload.chaos);
        }
      } catch (_err) {
        // Ignore malformed frame
      }
    });
    es.addEventListener('patch', () => {
      refreshInteractions();
    });
    es.addEventListener('reset', () => {
      refreshStats();
      refreshInteractions();
    });
  }

  refreshStats();
  refreshChaos();
  refreshInteractions();
  connectEvents();
})();
"""


def render_live_console_html(*, title: str = "rhinotape Live Console") -> str:
    """Render the self-contained zero-CDN HTML/CSS/JS live control console."""
    esc_title = html.escape(title, quote=True)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{esc_title}</title>\n"
        f"  <style>{_CONSOLE_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '  <div class="shell">\n'
        '    <header class="topbar">\n'
        '      <div class="brand">\n'
        f"        <h1>{esc_title}</h1>\n"
        '        <span id="sse-status" class="pill warn">Connecting</span>\n'
        "      </div>\n"
        '      <div class="kpis">\n'
        '        <div class="kpi"><div class="lbl">Mode</div>'
        '<div id="kpi-mode" class="val">-</div></div>\n'
        '        <div class="kpi"><div class="lbl">Calls</div>'
        '<div id="kpi-calls" class="val">0 / 0</div></div>\n'
        '        <div class="kpi"><div class="lbl">Tokens</div>'
        '<div id="kpi-tokens" class="val">0</div></div>\n'
        '        <div class="kpi"><div class="lbl">Est. Cost</div>'
        '<div id="kpi-cost" class="val">$0.000000</div></div>\n'
        "      </div>\n"
        '      <div class="actions">\n'
        '        <button id="btn-reset" type="button">Reset</button>\n'
        '        <button id="btn-save" type="button" class="primary">Save Cassette</button>\n'
        "      </div>\n"
        "    </header>\n"
        '    <div id="status-banner" class="status-banner" '
        'role="status" aria-live="polite"></div>\n'
        '    <main class="grid">\n'
        "      <section>\n"
        '        <div class="panel">\n'
        "          <h2>Live Chaos Panel</h2>\n"
        '          <div class="field-row">\n'
        '            <input id="chaos-enabled" type="checkbox">\n'
        '            <label for="chaos-enabled">Enable Chaos Fault Injection</label>\n'
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="chaos-fail-status">HTTP Fault Status</label>\n'
        '            <select id="chaos-fail-status">\n'
        '              <option value="">None</option>\n'
        '              <option value="429">429 Too Many Requests (Retry-After)</option>\n'
        '              <option value="500">500 Internal Server Error</option>\n'
        '              <option value="503">503 Service Unavailable</option>\n'
        "            </select>\n"
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="chaos-fail-rate">Fail Rate (0.0 .. 1.0)</label>\n'
        '            <input id="chaos-fail-rate" type="number" min="0" max="1" '
        'step="0.05" value="1">\n'
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="chaos-seed">Deterministic Seed (optional int)</label>\n'
        '            <input id="chaos-seed" type="number" step="1" placeholder="null">\n'
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="chaos-latency">Extra Latency (ms)</label>\n'
        '            <input id="chaos-latency" type="number" min="0" step="10" value="0">\n'
        "          </div>\n"
        '          <div class="field-row">\n'
        '            <input id="chaos-corrupt-json" type="checkbox">\n'
        '            <label for="chaos-corrupt-json">Corrupt JSON Body</label>\n'
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="chaos-truncate-chunks">'
        "Truncate SSE Chunks (optional int)</label>\n"
        '            <input id="chaos-truncate-chunks" type="number" min="0" '
        'step="1" placeholder="null">\n'
        "          </div>\n"
        '          <div class="btn-row">\n'
        '            <button id="btn-chaos-apply" type="button" class="primary">Apply</button>\n'
        '            <button id="btn-chaos-disable" type="button" class="danger">Disable</button>\n'
        "          </div>\n"
        "        </div>\n"
        '        <div class="panel">\n'
        "          <h2>Inline Response Editor</h2>\n"
        '          <div class="field">\n'
        '            <label for="patch-index">Loaded Cassette Interaction</label>\n'
        '            <select id="patch-index"></select>\n'
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="patch-status">Response Status Code</label>\n'
        '            <input id="patch-status" type="number" min="100" max="599" value="200">\n'
        "          </div>\n"
        '          <div class="field">\n'
        '            <label for="patch-body">Response Body (JSON or text)</label>\n'
        '            <textarea id="patch-body" class="editor" spellcheck="false"></textarea>\n'
        "          </div>\n"
        '          <div class="btn-row">\n'
        '            <button id="btn-patch-save" type="button" class="primary">'
        "Patch Interaction</button>\n"
        "          </div>\n"
        "        </div>\n"
        "      </section>\n"
        "      <section>\n"
        '        <div class="panel">\n'
        "          <h2>Live Request / Response Stream</h2>\n"
        '          <div id="stream-list" class="stream-list"></div>\n'
        '          <div class="inspector-grid">\n'
        "            <div>\n"
        "              <strong>Request</strong>\n"
        '              <pre id="inspect-req" class="codebox">'
        "Select a stream row to inspect request.</pre>\n"
        "            </div>\n"
        "            <div>\n"
        "              <strong>Response</strong>\n"
        '              <pre id="inspect-resp" class="codebox">'
        "Select a stream row to inspect response.</pre>\n"
        "            </div>\n"
        "          </div>\n"
        "        </div>\n"
        "      </section>\n"
        "    </main>\n"
        "  </div>\n"
        f"  <script>{_CONSOLE_JS}</script>\n"
        "</body>\n"
        "</html>\n"
    )

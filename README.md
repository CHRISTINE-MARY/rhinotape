<div align="center">

<img src="https://raw.githubusercontent.com/Hoaiduc195/rhinotape/master/assets/logo.jpg" alt="rhinotape rhinoceros logo" width="160" />

# rhinotape

**Deterministic record, replay, and assertion toolkit for LLM HTTP & SSE calls — in Python, `pytest`, and any language or framework.**

Zero API spend in CI · Automatic secret & PII scrubbing · True sync & async SSE streaming · Token, USD cost & tool-call assertions · Single core dependency (`httpx`)

[![PyPI](https://img.shields.io/pypi/v/rhinotape.svg?color=3776AB)](https://pypi.org/project/rhinotape/)
[![CI](https://github.com/Hoaiduc195/rhinotape/actions/workflows/ci.yml/badge.svg)](https://github.com/Hoaiduc195/rhinotape/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12%20|%203.13-3776AB?logo=python&logoColor=white)](https://github.com/Hoaiduc195/rhinotape/blob/master/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](https://github.com/Hoaiduc195/rhinotape/blob/master/LICENSE)
[![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-38bdf8.svg)](https://github.com/Hoaiduc195/rhinotape/blob/master/pyproject.toml)
[![Code style: Ruff](https://img.shields.io/badge/code%20style-ruff-d7ff64.svg)](https://github.com/astral-sh/ruff)
[![Dependencies: 1](https://img.shields.io/badge/runtime%20deps-1%20(httpx)-f59e0b.svg)](https://github.com/Hoaiduc195/rhinotape/blob/master/pyproject.toml)

[Quickstart](#quickstart) · [Why rhinotape?](#why-rhinotape) · [Framework Integrations](#framework--polyglot-integrations) · [Providers](#supported-providers) · [CLI](#cli-power-tools) · [Contributing](#contributing)

</div>

---

## Why `rhinotape`?

Testing LLM applications and AI agents against live APIs is slow, flaky, and expensive. Generic HTTP VCR tools were never designed for Server-Sent Events (SSE), prompt-cache billing, tool-calling sequences, or leaking user PII.

| Capability | Live LLM APIs | Generic HTTP VCR | **`rhinotape`** |
| :--- | :---: | :---: | :---: |
| Offline CI at **$0 cost** | No | Yes | **Yes** |
| True sync & async **SSE / NDJSON streaming** | Yes | Partial | **Yes** |
| **Token, USD cost & prompt-cache** assertions | Manual | No | **Built-in** |
| **Tool-call sequence & argument** assertions | Manual | No | **Built-in** |
| Automatic **API key, query-param & PII** scrubbing | N/A | Manual | **Built-in + CLI verifier** |
| **Chaos / fault injection** (429, 503, truncated SSE) | Hard | No | **Built-in (`chaos.py`)** |
| **Any language / framework** (Node, Go, Rust, FastAPI, Flask) | Yes | Python only | **Yes (`rhinotape run` / `serve` / ASGI / WSGI)** |
| Interactive **HTML trace viewer** & PR cost diffs | External SaaS | No | **Zero-CDN local HTML + CLI** |

```mermaid
flowchart LR
    App["Your App / Agent\n(Python, Node, Go, Rust, curl)"]
    Intercept["rhinotape Interceptor\n(httpx / requests / aiohttp / urllib\nor Local Reverse-Proxy)"]
    Scrub["Secret & PII Scrubber\n+ LLM Parser & Pricing"]
    Tape[(".tape.json / .tape.json.gz\n(Git-friendly Cassette)")]
    Verify["Offline CI Replay\n+ Cost / Token / Tool Assertions\n+ HTML / JSON / JUnit Reports"]

    App --> Intercept
    Intercept -- "Record (once / record / new_episodes)" --> Scrub --> Tape
    Tape -- "Replay (0 ms, $0.00)" --> Intercept
    Intercept --> Verify
```

---

## Installation

```bash
pip install rhinotape
# Optional HTTP / crypto extras (zero extra core bloat):
pip install "rhinotape[requests]"
pip install "rhinotape[aiohttp]"
pip install "rhinotape[crypto]"
# Or with uv:
uv add --dev rhinotape
```

`rhinotape` ships with **one** hard runtime dependency (`httpx>=0.27.0`), full PEP 561 `py.typed` strict typing, and works even without `pytest` installed.

---

## Quickstart

### 1. Zero-Code CLI Wrapper (Any Language or Framework)

Wrap **any** test runner or app (`npm test`, `vitest`, `playwright`, `go test`, `cargo test`, `pytest`, `python app.py`) with zero code changes:

```bash
# First run: spin up ephemeral reverse proxy, record live calls, scrub PII, save cassette
rhinotape run tests/tapes/agent.tape.json \
  --mode once \
  --upstream https://api.openai.com \
  --redact-pii -- npm test

# CI run: strict offline replay with cost & unused-interaction gates ($0 spend)
rhinotape run tests/tapes/agent.tape.json \
  --mode replay \
  --max-cost 0.05 \
  --strict-unused -- npm test
```

To build a synthetic cassette and replay it without credentials or network access,
see the [offline CassetteBuilder example](examples/offline_cassette_builder.py).

### 2. Pytest Fixture & CI Budgets

```python
import pytest
from rhinotape import TapeSession


@pytest.mark.tape(
    name="agent_search",
    redact_pii=["email", "ssn"],
    ignore_localhost=True,
    ignore_fields=["metadata.trace_id"],
)
def test_agent_workflow(rhinotape: TapeSession) -> None:
    result = run_my_agent("Find Python 3.13 release notes")

    rhinotape.assert_tool_sequence(["web_search", "summarize"])
    rhinotape.assert_cost_under(0.01)
    rhinotape.assert_tokens_under(2000)
    assert "3.13" in result
```

```bash
# Strict offline CI replay with terminal table, JSON, and interactive HTML trace viewer:
pytest --tape-mode=replay --tape-report \
       --tape-json-report=tape.json \
       --tape-html-report=trace.html \
       --tape-max-cost=0.50 \
       --tape-strict-unused
```

### Offline eval in CI

From the repository root, after dependencies are installed:

```bash
uv run --offline --no-sync rhinotape eval examples/offline-eval/suite.toml --min-pass-rate 100
```

The [suite](examples/offline-eval/suite.toml) checks that the final response
in a bundled synthetic cassette is a JSON object with a string `answer`.
It makes no provider calls and needs no API keys. The example reports one
passing case; invalid or missing output makes this CI command exit nonzero.
Cassette paths are relative to the suite file. This checks response shape,
not whether the response is factually correct. Reported calls, usage and cost describe
the cassette, not live activity or charges. Use `--format json` for a CI artifact.

### 3. Context Manager, Decorator & Chaos Testing

```python
import httpx
from rhinotape import MemoryCassetteStore, fail_first, tape, use_tape

store = MemoryCassetteStore(compress=True)

with tape(
    "tests/tapes/weather.tape.json",
    mode="once",
    redact_pii=True,
    max_cost_usd=0.05,
    on_replay=fail_first(1, status_code=429),  # test your retry logic offline
) as session:
    resp = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": "Bearer sk-secret"},
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
    )
    session.assert_call_count(1)
    session.assert_cost_under(0.005)


@use_tape("tests/tapes/async_helper.tape.json", mode="once", store=store)
async def fetch_summary(text: str) -> str:
    ...
```

---

## Framework & Polyglot Integrations

`rhinotape` drops cleanly into **any** stack with zero extra dependencies — see the complete copy-paste cookbook in **[docs/integrations.md](https://github.com/Hoaiduc195/rhinotape/blob/master/docs/integrations.md)** and runnable demos in **[examples/framework_integrations.py](https://github.com/Hoaiduc195/rhinotape/blob/master/examples/framework_integrations.py)**.

| Stack / Framework | Integration Surface |
| :--- | :--- |
| **FastAPI / Starlette / Litestar / Django ASGI** | `TapeASGIMiddleware` (pure ASGI 3.0, `X-Tape-Name` routing, `X-Tape-*` headers) |
| **Flask / Django WSGI / Bottle / Falcon** | `TapeWSGIMiddleware` (pure PEP 3333, streaming-safe lifecycle) |
| **OpenAI / Anthropic / Gemini / LangChain / LlamaIndex / PydanticAI** | Auto-intercepts `httpx` or inject via `make_httpx_client(session)` / `make_async_httpx_client(session)` |
| **stdlib `unittest` & Django `TestCase`** | `TapeTestCaseMixin` (auto `setUp`/`tearDown`, failure-aware `save_on_error`) |
| **Celery / Gradio / Streamlit / CLI Workers** | `TapeConfig.from_env()`, `activate_from_env()`, `current_session()` / `require_session()` |
| **`requests` / `aiohttp` / `urllib` / Custom HTTP clients** | Built-in adapters + `handle_generic_request()` bridge (`curl_cffi`, `niquests`, `boto3`) |
| **Node.js / TypeScript / Go / Rust / Playwright / Vitest / Docker** | `rhinotape run` or `rhinotape serve --mode once --upstream ... --cors` + `/__tape__/*` control plane |

```python
from fastapi import FastAPI
from rhinotape import TapeASGIMiddleware, TapeConfig, require_session

app = FastAPI()
app.add_middleware(TapeASGIMiddleware, config=TapeConfig.from_env(), expose_headers=True)

@app.post("/chat")
async def chat():
    session = require_session()
    ...
    return {"tokens": session.total_tokens, "cost_usd": session.total_cost_usd}
```

---

## Supported Providers

| Provider | Endpoints | JSON | SSE / NDJSON | Tool Calls | Thinking / Reasoning | Cache Billing |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **OpenAI** (+ Azure, OpenRouter, DeepSeek, Groq, Together, Fireworks, Mistral/FIM, xAI Grok, Perplexity, Hugging Face) | Chat Completions, Responses API, Embeddings, Audio, Images | Yes | Yes | Yes | Yes | Yes |
| **Anthropic** | Messages API | Yes | Yes | Yes | Yes | Yes (incl. 1.25x write) |
| **Google Gemini / Vertex AI** | `:generateContent`, `:streamGenerateContent` | Yes | Yes | Yes | Yes | Yes |
| **Cohere** | `/v2/chat`, `/v1/chat` | Yes | Yes | Yes | — | — |
| **Ollama** | `/api/chat`, `/api/generate` | Yes | Yes | Yes | Yes | — |
| **AWS Bedrock** | Converse, ConverseStream, InvokeWithResponseStream | Yes | Yes (EventStream) | Yes | Yes | Yes |
| **MCP (JSON-RPC 2.0)** | Streamable HTTP/SSE & stdio (`MCPStdioProxy`) | Yes | Yes | Yes | — | — |

Custom & private model pricing is supported via `custom_pricing={...}` or `RHINOTAPE_PRICING_FILE=pricing.json`.
See the [offline custom pricing guide](docs/custom-pricing.md) for a runnable example.

---

## Key Capabilities

- **Record, Replay & Offline Synthetic TDD:** Modes `once`, `replay`, `record`, `new_episodes`, `none` — with deterministic gzip `.tape.json.gz`, atomic writes, `MAX_CASSETTE_BYTES` zip-bomb guards, pluggable `CassetteStore` (`FileCassetteStore`, `MemoryCassetteStore`), and fluent `CassetteBuilder` to author authentic OpenAI/Anthropic/Gemini JSON & SSE cassettes offline with zero API keys.
- **Automatic Secret & PII Scrubbing:** Redacts API keys, cookies, URL userinfo, sensitive/presigned query params, wildcard headers (`x-secret-*`), URL path patterns, dot-path JSON fields (copy-on-write), regex patterns, and single-pass PII presets (`email`, `phone`, `ssn`, `credit_card`, `ipv4`, `jwt`).
- **Composable Matchers & Semantic Diffs:** Presets (`MATCH_STRICT`, `MATCH_RELAXED`, `MATCH_PATH_AND_BODY`), `ignore_fields`, `ignore_query_params`, `ignore_json_array_order`, `match_headers`, combinators (`match_all`, `match_any`, `match_json_subset`, `match_json_regex`, `match_header_equals`, `match_fuzzy_text`), and semantic JSON key-path diffs on mismatch.
- **27+ Built-in Assertions:** `assert_cost_under`, `assert_max_cost_per_call`, `assert_tokens_under`, `assert_max_tokens_per_call`, `assert_reasoning_tokens_under`, `assert_cached_tokens_at_least`, `assert_cache_hit_rate_at_least`, `assert_json_output`, `assert_text_contains`, `assert_text_matches`, `assert_thinking_present`, `assert_streamed`, `assert_not_streamed`, `assert_status_codes`, `assert_model`, `assert_provider`, `assert_tool_called`, `assert_no_tool_called`, `assert_tool_call_count`, `assert_tool_args`, `assert_tool_sequence`, `assert_no_tool_loop`, `assert_tool_recovery`, `assert_call_count`, `assert_no_errors`, `assert_no_unused_interactions`, `assert_max_latency_ms`.
- **Chaos, Circuit Breakers & Model Lifecycle:** `fail_nth`, `fail_first`, `inject_latency`, `corrupt_json_body`, `truncate_stream`, `chain_replay_hooks`, `replace_response`, concurrency-safe `max_interactions` / `max_cost_usd` guardrails, `compare_cassettes()` A/B migration reports, and `DEPRECATED_MODELS` / `get_deprecation_notice()` lifecycle checks.
- **Enterprise Production Suite (v1.0.0):** Authenticated cassette encryption (`.tape.json.enc` with zero-dependency `stdlib-etm-sha256` or optional `aes-256-gcm` + HMAC-SHA256 signing), AWS Bedrock binary `EventStream` + `botocore` adapter, MCP JSON-RPC 2.0 HTTP & stdio proxy (`MCPStdioProxy`), semantic prompt-drift matchers & auto-healing (`heal=True`), streaming TTFT & tok/s SLA assertions (`assert_ttft_under`, `assert_tps_at_least`, `assert_p95_latency_under`), time-travel session branching (`fork_at`), red-team prompt-injection fuzzing (`fuzz_cassette`), declarative `.toml`/`.json` eval suites (`run_eval_suite`), multi-upstream proxy + live Web UI + SSRF/Bearer auth (`--auto-routes --ui --admin-token`), OASIS SARIF v2.1.0 security verification, HTTP/S3 CAS stores (`HTTPCassetteStore`, `S3CassetteStore`, `TieredCassetteStore`, `tapes.lock.json`), and HAR/OTel/JSONL importers (`import_trace`).

---

## CLI Power Tools

Available via `rhinotape` or `python -m rhinotape`:

```bash
# Inspect, visualize agent trajectories & search cassettes
rhinotape inspect tests/tapes/agent.tape.json --show-bodies --show-thinking
rhinotape inspect tests/tapes/agent.tape.json --graph mermaid
rhinotape summary tests/tapes --group-by dir --max-cost 0.50
rhinotape stats tests/tapes
rhinotape list tests/tapes --sort cost --limit 10
rhinotape search tests/tapes --tool web_search --status 200 --min-cost 0.001
rhinotape pricing --filter claude

# Auto-generate pytest regression tests & run A/B model migration reports
rhinotape gen-test tests/tapes/agent.tape.json -o tests/test_agent_generated.py
rhinotape compare tapes_gpt4o/ tapes_gpt41_mini/ --markdown --min-similarity 0.85 --fail-on-tool-drift
rhinotape compare tapes_gpt4o/ tapes_gpt41_mini/ --json -o artifacts/comparison.json

# CI verification, secret/PII/staleness/deprecation gates & regression diffs
rhinotape verify tests/tapes --check-secrets --check-pii --max-age 30d --warn-deprecated-models
rhinotape replay-check tests/tapes --ignore-fields metadata.trace_id
rhinotape diff baseline/ candidate/ --max-cost-increase-pct 15 --fail-on-tool-change --show-text-diff --markdown

# Maintenance: redact, reparse, Git 3-way merge driver, split, gzip convert, prune
rhinotape redact tests/tapes --pii email,ssn --url-pattern '/tenants/[^/]+' --dry-run
rhinotape reparse tests/tapes
rhinotape merge a.tape.json b.tape.json -o combined.tape.json --on-duplicate keep-newest --sort-by recorded_at
rhinotape merge --git-driver %O %A %B --on-conflict keep-newest
rhinotape split combined.tape.json -o split_dir/
rhinotape convert tests/tapes --to gzip --delete-source
rhinotape prune tests/tapes --tests-dir tests/ --older-than-days 30

# Security, encryption, prompt healing, fuzzing & declarative eval gates
rhinotape verify tests/tapes --check-secrets --check-pii --verify-signatures --format sarif -o rhinotape.sarif
rhinotape encrypt tests/tapes --key-env RHINOTAPE_ENCRYPTION_KEY --delete-source
rhinotape heal tests/tapes --ignore-fields metadata.trace_id
rhinotape eval eval_suite.toml --format markdown --min-pass-rate 100
rhinotape fuzz tests/tapes/agent.tape.json -o tests/fuzz_tapes/
rhinotape fork tests/tapes/agent.tape.json --at 2 -o tests/tapes/branch.tape.json

# Export / import reports (HAR 1.2, OTLP JSON, Batch JSONL, HTML, JUnit), MCP, CAS sync & proxy UI
rhinotape export tests/tapes --format html -o trace.html
rhinotape export tests/tapes --format otel -o traces.otel.json
rhinotape export tests/tapes --format jsonl -o evals.jsonl
rhinotape import capture.har -o tests/tapes/imported.tape.json --llm-only --gen-test tests/test_imported.py
rhinotape mcp-proxy --tape tests/tapes/mcp.tape.json --mode once -- python mcp_server.py
rhinotape push tests/tapes --remote s3://my-bucket/rhinotape-cas
rhinotape pull tests/tapes --remote s3://my-bucket/rhinotape-cas
rhinotape serve tests/tapes/ --auto-routes --mode once --ui --admin-token secret-token
rhinotape run tests/tapes/agent.tape.json --mode replay --max-cost 0.05 -- npm test
```

For `rhinotape eval`, `--base-dir` sets the directory used to resolve relative
cassette and JSON Schema file paths. It defaults to the suite file's directory.
Set `json_check_formats` to `true` in the suite defaults or in a case to enforce
the validator's supported JSON Schema formats.

### Pre-Commit Hook

Block accidental API key or PII leaks in committed cassettes automatically:

```yaml
repos:
  - repo: https://github.com/Hoaiduc195/rhinotape
    rev: v1.0.0
    hooks:
      - id: rhinotape-verify-pii
```

---

## Contributing

Contributions are warmly welcome! Whether you want to add a new LLM provider parser, improve CLI/reporting UX, add framework cookbooks, or tackle a bug:

1. Browse open [**good first issues**](https://github.com/Hoaiduc195/rhinotape/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [**help wanted**](https://github.com/Hoaiduc195/rhinotape/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) tasks.
2. Read **[CONTRIBUTING.md](https://github.com/Hoaiduc195/rhinotape/blob/master/CONTRIBUTING.md)** for the codebase map, design principles, and PR checklist.
3. Run the full offline check suite locally:

```bash
uv sync --extra dev
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy
uv run pytest -v -W error
```

---

## Security & License

- **Security Policy:** See [SECURITY.md](https://github.com/Hoaiduc195/rhinotape/blob/master/SECURITY.md) for responsible disclosure and built-in scrubbing/decompression guarantees.
- **Changelog:** See [CHANGELOG.md](https://github.com/Hoaiduc195/rhinotape/blob/master/CHANGELOG.md).
- **License:** Released under the [MIT License](https://github.com/Hoaiduc195/rhinotape/blob/master/LICENSE).

### Store resource lifetimes

`HTTPCassetteStore`, `S3CassetteStore`, and `TieredCassetteStore` support
`with ... as store:`. HTTP and S3 stores close their internal HTTP client
on normal or exceptional exit without suppressing the body exception.
A tiered store's `close()` (also called on context exit) closes both backends
when they expose `close`, including the remote backend if local cleanup
fails. Repeated tiered cleanup is harmless, and a backend used for both
tiers is closed only once. Use separate store instances if another caller
needs to retain ownership beyond the context.

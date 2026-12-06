# Changelog

## Unreleased

## 1.1.0 - 2026-12-06

### Added
- **Append-Only Streaming JSONL Cassettes (`.tape.jsonl`, `.tape.jsonl.gz`, `.tape.jsonl.enc`, `.tape.jsonl.gz.enc`):** `Cassette.iter_jsonl()` $O(1)$ memory streaming reader, `Cassette.append_jsonl_interactions()` $O(1)$ disk append, and `TapeSession` incremental append support (`3.65x` faster multi-turn sequential saves) (#196).
- **HTTP/1.1 Keep-Alive & Bidirectional RFC 6455 WebSocket Proxy in `TapeReplayServer`:** Upgraded `TapeReplayServer` to `HTTP/1.1` with `TCP_NODELAY` (`10.83x` faster pooled throughput) and non-blocking idle socket shutdown, plus live `ws://` / `wss://` WebSocket passthrough recording with PII scrubbing and offline `.ws.tape.json*` replay (`srv.ws_url`, automatic Ping/Pong) (#197).
- **Production OTel / OpenInference / Langfuse Trace Importer (`rhinotape import-otel`):** Multi-line NDJSON OTLP Collector ingestion, Arize Phoenix / OpenInference (`llm.*`), Langfuse / Traceloop (`gen_ai.prompt.<i>.*`), and OTel GenAI v1.28+ (`gen_ai.input.messages`) message & tool-call extraction, `--llm-only` span filtering, and `--codegen` pytest generation (#198).
- **Cassette Garbage Collection (`rhinotape gc` / `collect_unused_cassettes()`):** Cross-reference `pytest --tape-json-report` manifests and/or test source directories to detect, gate (`--fail-on-unused`), or delete (`--delete`) orphaned cassettes (#198).
- **Sticky PR Comment Upserts & Hardened Composite GitHub Action (`action.yml`):** Added `comment-on-pr: true` + `upsert_github_pr_comment()` idempotent marker updates, hardened `RHINOTAPE_VERSION` against shell injection, and fixed `$GITHUB_STEP_SUMMARY` append behavior (#194).
- **Categorized CLI `--help`:** Grouped `rhinotape --help` into 5 scannable product sections (`Core Record, Replay & Lifecycle`, `Servers, Proxies & Execution`, `Import, Export & Codegen`, `Eval, FinOps & Analytics`, `Security, Safety & Domain Audits`) (#198).
- **Expanded Domain & Security Audit Suite:** Added comprehensive offline audit modules and CLI subcommands across MCP, A2A, RAG, OAuth delegation, SQL, webhooks, sandbox execution, computer-use, realtime audio/WebSocket, FinOps chargeback, SLO burn rates, model cascades, and enterprise infrastructure guardrails.

### Changed
- **12.4× Faster Package Import & Zero-Overhead Pytest Autoload (`__init__.pyi`):** Split static PEP 561 type re-exports into `src/rhinotape/__init__.pyi` and deferred runtime `importlib`/`typing` loading (`import rhinotape` dropped from `13.7 ms` to `1.1 ms`) alongside lazy `pytest11` plugin hook imports (#146, #195).
- **2×–200× Hot-Path Runtime & CLI Optimizations:** Copy-on-write redaction, cached fingerprints & encoded replay responses, pre-compiled regexes, streaming JSONL/SARIF/FinOps/policy scanners, single-subparser CLI construction (`rhinotape --version` / single-command startup `16x` faster), and parallelized test suites (`2x` faster local pytest, `4.5x` faster macOS CI) (#146–#180).

### Fixed
- Expose botocore patching, signing, healing, and extra sensitive header/query settings through `TapeConfig` and its environment bootstrap; resolve per-session `tape_dir` overrides without forwarding them to `TapeSession` (#83).
- Show `n/a` instead of a negative latency on HTML trace viewer cards, and make thinking text and request bodies searchable in the viewer (rest of #71).
- Delegate `CassetteBuilder.save(compress=...)` to `Cassette.save()` so an explicit `compress=True` on an encrypted path such as `x.tape.json.gz.enc` is encrypted and file-locked instead of written as plain gzip (#66).
- Render non-ASCII tool call arguments as UTF-8 in the HTML trace viewer instead of `\uXXXX` escapes, matching the request and response bodies (part of #71).
- Keep one output chunk per input chunk in `redact_stream_chunks()` when a redaction match spans chunk boundaries, instead of re-splitting on blank lines, so NDJSON streams are no longer collapsed and `chunk_delays_ms` stays aligned (#72).
- Rewrite JSON-RPC 2.0 batch request and response ids (JSON bodies and SSE chunks) in `rewrite_mcp_interaction_id()` and in `MCPStdioProxy` replay, instead of replaying the recorded ids (#74).
- Print a clean error and exit 1 for an invalid `--match-on` in `heal` or an unknown `--redact-pii` preset in `mcp-proxy`, `import` and `dataset`, instead of an uncaught `ValueError` traceback (#73).
- Strip single-line Markdown fences around JSON (```` ```json {"ok": true}``` ```` and ```` ```{"ok": true}``` ````) in `assert_json_output()`, the eval runner, rubric and shadow replay, which now share one helper (#69).
- Record response bodies that contain `NaN`, `Infinity` or an overflowing number such as `1e999` as text instead of JSON, so the saved cassette loads and replays the original bytes (#67).
- Return an empty cassette when `import_trace(..., fmt="auto")` or `import_from_jsonl()` gets an empty or whitespace-only trace, instead of reading the current directory as a file (#43).
- Preserve initial Anthropic tool arguments when streaming deltas contain only empty JSON fragments.
- Record a non-SSE JSON object read through `httpx` `client.stream()` / `AsyncClient.stream()` as a JSON body, so token counts, cost, text and tool calls are parsed (#21).

## 1.0.0 - 2026-11-27

### Added
- **Declarative Eval Suite Runner (`rhinotape eval` / `run_eval_suite()`):** Evaluate `.toml` and `.json` suites across recorded cassettes with `text`, `markdown`, `json`, and `junit` outputs plus `--min-pass-rate` CI gating.
- **SSE Streaming Profiler (`ttft_ms`, `tokens_per_second`, `chunk_delays_ms`):** Per-chunk delta timing capture, faithful paced replay, and SLA assertions (`assert_ttft_under`, `assert_tps_at_least`, `assert_p95_latency_under`).
- **Time-Travel Session Forking (`fork_at` / `fork_output` / `rhinotape fork`):** Replay recorded prefix calls offline and branch live recording from call `N` into a dedicated or in-place cassette.
- **Live Proxy Debug Web UI & Control Plane (`rhinotape serve --ui`):** Zero-CDN console (`/__tape__/ui`), live SSE event stream (`/__tape__/events`), chaos toggles (`/__tape__/chaos`), interactive response patching, multi-upstream routing (`--route`, `--auto-routes`), SSRF host allowlists (`allow_header_upstream`), per-request `X-Tape-Name` switching, and `--admin-token` authentication.
- **Red-Team Prompt-Injection Fuzzing (`rhinotape fuzz` / `fuzz_cassette()`):** Built-in injection payloads (`inject_prompt_injection`, `fuzz_tool_arguments`) and security assertions (`assert_no_tool_matching`, `assert_no_secret_in_output`, `assert_no_markdown_exfil`).
- **Cassette Encryption at Rest & HMAC Signing (`.tape.json.enc` / `.tape.json.gz.enc`):** Authenticated encryption (`stdlib-etm-sha256` zero-dep + optional `aes-256-gcm` via `rhinotape[crypto]`), `Cassette.sign()` / `verify_signature()`, `--tape-encrypt`, and `rhinotape encrypt|decrypt|rekey`.
- **Cross-Process Locking, `pytest-xdist` Determinism & SARIF v2.1.0 CI:** Reentrant OS advisory locking (`_filelock.py`), deterministic `(nodeid, cassette)` xdist sorting, `--tape-markdown-report`, `rhinotape verify --format sarif`, and official GitHub `action.yml`.
- **Semantic Prompt Matchers & Auto-Heal (`heal=True` / `rhinotape heal`):** `match_user_messages`, `match_without_system_prompt`, `match_normalized_prompt`, `match_token_jaccard`, runtime cassette self-healing, and offline re-hashing.
- **AWS Bedrock Binary `EventStream` & Optional `botocore` Adapter:** Pure-Python `application/vnd.amazon.eventstream` codec (`eventstream.py`), `ConverseStream` & `invoke-with-response-stream` parsers, Nova/regional pricing normalization, and `wrap_botocore_client()` / `patch_botocore=True`.
- **Model Context Protocol (MCP) Support (`rhinotape.mcp` / `rhinotape mcp-proxy`):** JSON-RPC 2.0 request matching with dynamic `id` rewriting, HTTP/SSE/stdio `tools/call` extraction, `assert_mcp_tool_called`, `assert_mcp_no_errors`, `fail_mcp_tool`, and `MCPStdioProxy`.
- **Remote HTTP/S3 CAS Stores & Lockfile Sync (`cas_store.py`):** `HTTPCassetteStore`, `S3CassetteStore` (pure-stdlib SigV4 + XXE-safe XML pagination), `TieredCassetteStore`, and `rhinotape lock|push|pull` with SHA-256 verification before atomic write.
- **Trace Importers & ASGI Production Sampling (`importers.py` / `TapeASGIMiddleware`):** `rhinotape import` for HAR 1.2 (`--llm-only`, `--gen-test`), OpenTelemetry OTLP JSON, and JSONL (including OpenAI Batch API), plus `TapeASGIMiddleware(..., sample_rate=..., record_only_on_error=True)`.
- **Enterprise Production Showcase (`examples/enterprise_production_suite.py`):** End-to-end offline runnable demonstration of all v1.0.0 capabilities.

### Changed
- Graduated package development status to `5 - Production/Stable` (`v1.0.0`) with `httpx>=0.27.0` preserved as the sole hard runtime dependency.

## 0.5.0 - 2026-11-26

### Added
- **Auto-generate pytest tests (`rhinotape gen-test` / `generate_pytest_code()`):** Turn any recorded `.tape.json(.gz)` cassette into a ready-to-run, `ruff`- and `mypy --strict`-compliant pytest regression test with data-driven call, model, provider, token, cost, streaming, tool-sequence, and text assertions.
- **Model Migration A/B Comparison (`rhinotape compare` / `compare_cassettes()`):** Compare baseline vs. candidate cassettes or directories with cost savings %, latency delta %, tool-call drift detection, normalized output similarity, GFM Markdown PR tables (`--markdown`), strict RFC 8259 JSON (`--json`), and CI gates (`--min-similarity`, `--max-cost-increase-pct`, `--fail-on-tool-drift`).
- **Git 3-way Merge Driver & Enhanced Merge (`rhinotape merge --git-driver` / `Cassette.merge_three_way()`):** Semantic interaction-level 3-way merging for `.tape.json(.gz)` cassettes (including 0-byte Git `%O` add/add ancestors and in-place gzip preservation), plus `--on-duplicate` (`keep-all`, `keep-first`, `keep-last`, `keep-newest`, `error`) and `--sort-by` (`recorded_at`, `latency`, `cost`).
- **Offline Synthetic Cassette Builder (`CassetteBuilder` in `rhinotape.mock`):** Fluent TDD builder producing authentic, parser-verified, replayable OpenAI, Anthropic, and Gemini JSON & SSE streaming cassettes (including tool calls, thinking/reasoning tokens, cache tokens, and HTTP errors) with zero API keys.
- **Agent Loop & Recovery Assertions + Trajectory Graphs:** Added `TapeSession.assert_no_tool_loop()` and `TapeSession.assert_tool_recovery()`, plus `render_ascii_graph()` / `render_mermaid_graph()` wired into `rhinotape inspect --graph [ascii|mermaid]`.
- **Cassette Staleness & Deprecated Model Verification:** Added `DEPRECATED_MODELS` and `get_deprecation_notice()` in `rhinotape.pricing`, wired into `rhinotape verify --max-age <duration> --warn-deprecated-models --fail-on-deprecated-models`.
- **Fuzzy Text Request Matcher & PR Markdown Diffs:** Added `match_fuzzy_text()` in `rhinotape.matchers` and `rhinotape diff --markdown` with collapsible text diffs.
- **OpenTelemetry (OTLP JSON) & Batch JSONL Exports:** Added `rhinotape export --format otel` / `otlp` (#12) and `rhinotape export --format jsonl` (#18) — thanks to `@md1qamar`!

### Changed
- **Copy-on-write scrubbing & single-pass combined PII regex:** Up to 68× faster `strip_ignored_fields` on large multi-turn conversation payloads and faster multi-preset PII redaction in `rhinotape.scrubbing`.

## 0.4.0 - 2026-11-26

### Changed
- **Renamed package to `rhinotape`** (`pip install rhinotape`, `import rhinotape`, `rhinotape` CLI, `rhinotape` / `rhinotape_dir` pytest fixtures, `RHINOTAPE_*` env vars) with new rhinoceros brand logo and redesigned docs.

### Added
- **Zero-code CLI wrapper (`rhinotape run`) & `python -m rhinotape`:** Wrap any test runner or app (`npm test`, `vitest`, `go test`, `cargo test`, `pytest`) against an ephemeral local reverse proxy with automatic provider base-URL injection and `--max-cost` / `--max-tokens` / `--strict-unused` CI gates.
- **Universal Python framework integration layer (`rhinotape.integrations`):** Pure ASGI 3.0 `TapeASGIMiddleware` (FastAPI, Starlette, Litestar, Django ASGI), pure PEP 3333 `TapeWSGIMiddleware` (Flask, Django WSGI, Bottle, Falcon), `TapeConfig.from_env()`, `current_session()` / `require_session()`, `make_httpx_client()` / `make_async_httpx_client()`, `TapeTestCaseMixin`, `activate_tape()` / `activate_from_env()`, and `handle_generic_request()` bridge.
- **Polyglot reverse-proxy & HTTP control plane (`TapeReplayServer`):** Record/replay proxy modes (`once`, `record`, `new_episodes`), CORS support, PII redaction, and `/__tape__/{health,stats,interactions,reset,load,save,assert}` endpoints.

### Fixed
- **Production & security hardening:** Bounded request/response sizes (`max_request_bytes` → HTTP 413, upstream `MAX_CASSETTE_BYTES` cap), bounded chunked decoding, request timeouts, thread-safe concurrent saves & `max_interactions` accounting, strict `NaN`/`Infinity`/`bool` validation across cassettes/models/pricing/assertions, expanded secret & base64 verification in `rhinotape verify`, and Python 3.10–3.13 + Windows cross-platform CLI/signal fixes.

## 0.3.0 - 2026-11-25

### Added
- **Single-source dynamic versioning** via `src/rhinotape/_version.py` (`hatch` dynamic version).
- **Cached input & reasoning token tracking + external pricing files:** `Usage.cached_input_tokens`, `Usage.reasoning_tokens` (OpenAI Chat Completions/Responses & Gemini `thoughtsTokenCount`), `o3`/`o4-mini` pricing, `ModelPrice.cached_input_per_million`, `load_pricing_file()`, and `RHINOTAPE_PRICING_FILE` env var override.
- **Deterministic gzip-compressed cassettes (`.tape.json.gz`):** Transparent load/save with `mtime=0` deterministic headers, bounded decompression safety (`MAX_CASSETTE_BYTES`), and `--tape-compress` / `tape_compress` / `@pytest.mark.tape(compress=...)`.
- **Chaos & fault-injection replay (`on_replay` + `replace_response`):** Inject 429/503 errors, mutated LLM responses, or custom latency on replay across all HTTP adapters without modifying cassettes.
- **`TapeMode.NEW_EPISODES`:** VCR-classic mode that replays existing matches offline while recording and appending only newly added requests (preserving existing `cassette.metadata`).
- **Optional `requests`, `aiohttp`, and stdlib `urllib.request` adapters:** Thread-safe, `contextvars`-isolated interception for `requests` (`rhinotape[requests]`), async `aiohttp` (`rhinotape[aiohttp]`), and opt-in stdlib `urllib.request` (`patch_urllib=True`) with zero new hard runtime dependencies.
- **Extended thinking, OpenAI Embeddings, Cohere v1/v2 & WHATWG SSE hardening:** `LLMCallSummary.thinking` extraction (Anthropic, DeepSeek-R1, Gemini), OpenAI embeddings & Cohere JSON/SSE parsers + pricing, and WHATWG SSE spec compliance (UTF-8 BOM, CRLF, single-space strip, bare fields).
- **Hot-path performance optimizations:** Pre-compiled `redact_patterns`, single-pass pattern-only `redact_body`, mtime/size-cached `RHINOTAPE_PRICING_FILE`, and zero-copy `DEFAULT_PRICING` lookup.
- **Selective header matching & strict unused checks:** `match_headers` whitelist in `fingerprint_request`/`TapeSession` and `--tape-strict-unused` / `tape_strict_unused` pytest enforcement.
- **Expanded assertions & session telemetry:** `assert_text_contains()`, `assert_text_matches()`, `assert_no_tool_called()`, `assert_thinking_present()`, `assert_reasoning_tokens_under()`, `assert_cached_tokens_at_least()`, `assert_model()`, `assert_provider()`, `assert_no_errors()`, `export_summary()`, `last_text`, `last_thinking`, and `all_texts`.
- **Full CI/CD CLI suite & pre-commit hooks:** `rhinotape stats` (per-provider/model cache hit %, cache savings USD, avg/p95 latency), `rhinotape inspect --show-bodies --show-thinking --interaction` + `Cassette.content_hash()`, `rhinotape schema` (Draft 2020-12 JSON Schema), `rhinotape export` (Markdown/CSV/HAR 1.2/HTML/JUnit XML), `rhinotape convert` (gzip ↔ json with `--force`), `rhinotape verify --check-secrets --check-pii`, `.pre-commit-hooks.yaml`, `rhinotape diff` directory comparison, `--show-text-diff` & CI gates, `rhinotape prune`, `rhinotape redact --pii`, `rhinotape summary --group-by dir --max-cost --max-tokens`, `rhinotape search`, `rhinotape list`, `rhinotape pricing`, `rhinotape replay-check`, `rhinotape reparse`, `rhinotape merge`, `rhinotape split`, and `rhinotape serve`.
- **Cassette operations & in-memory / pluggable persistence:** `Cassette.merge()`, `filter()`, `slice()`, `deduplicate()`, `clone()`, `stats()`, `sort_interactions()`, `validate()`, `add_interaction()`, `to_json()`/`from_json()`, `to_bytes()`/`from_bytes()`, `CassetteStore` Protocol, thread-safe `MemoryCassetteStore`, path-traversal-guarded `FileCassetteStore`, and `TapeSession(..., store=...)`.
- **Local HTTP Replay Server & Interactive HTML Trace Viewer:** Stdlib `TapeReplayServer` (`/__tape__/health`, `/__tape__/stats`, SSE streaming, latency pacing, query-param scrubbing on 404s) and zero-CDN, XSS-safe `render_html_report()` wired into `rhinotape export --format html` and `pytest --tape-html-report`.
- **PII Presets, Wildcard Header Scrubbing & URL Path Redaction:** Built-in `PII_EMAIL`, `PII_PHONE`, `PII_SSN`, `PII_CREDIT_CARD`, `PII_IPV4`, `PII_JWT`, `PII_PRESETS`, `resolve_pii_patterns()`, `redact_pii`, `fnmatch` wildcards in `scrub_headers()`, and `redact_url_patterns`.
- **More Providers & Cache-Write Billing:** Mistral FIM (`codestral`/`ministral-*`), xAI Grok (`grok-2`/`grok-3`/`grok-3-mini`), Perplexity (`sonar*`), OpenAI Audio/Image endpoints, Hugging Face router, `ModelPrice.cache_write_per_million` (Anthropic 1.25x), `Usage.cache_creation_tokens`, and `estimate_cache_savings_usd()`.
- **Composable Request Matchers & Chaos Toolkit:** `MATCH_STRICT`, `MATCH_RELAXED`, `MATCH_PATH_AND_BODY`, `ignore_json_array_order`, `match_all`/`match_any`/`match_method`/`match_path`/`match_json_subset`/`match_json_regex`/`match_header_equals`, plus `fail_nth`, `fail_first`, `inject_latency`, `corrupt_json_body`, `truncate_stream`, and `chain_replay_hooks`.
- **Recording Hooks, Live Circuit Breakers & Advanced Assertions:** `on_record`, custom cassette `metadata`, `TapeSession.save()`, `max_interactions`, `max_cost_usd`, `assert_json_output`, `assert_max_cost_per_call`, `assert_max_tokens_per_call`, `assert_streamed`/`assert_not_streamed`, `assert_status_codes`, `assert_tool_call_count`, and `assert_cache_hit_rate_at_least`.
- **Pytest Plugin & Diagnostics UX:** `tape_max_cost`, `tape_max_tokens`, `tape_redact_pii` ini options, `RHINOTAPE_*` env-var fallbacks, `rhinotape_dir` fixture, `--tape-update-stale <days>`, semantic JSON key-path diff summaries in `format_request_diff()`, and structured `UnmatchedRequestError` (`.incoming`, `.closest`, `.diff_text`).
- **Performance & Security Hardening:** Direct dict literals in `to_dict()`, pre-computed `_detect_provider()` lookup tables, cached `compile_sensitive_headers()`, lazy UTF-8 SSE replay encoding, and pre-read `MAX_CASSETTE_BYTES` stat guard in `Cassette.load()`.
- **Trusted Publishing workflow & Community Docs:** `.github/workflows/publish.yml`, `CONTRIBUTING.md`, `SECURITY.md`, and runnable examples in `examples/`.

## 0.2.0 - 2026-11-25

### Added
- **True SSE Streaming support** (sync & async `httpx` streaming record/replay + token/tool-call parsing) for OpenAI Chat Completions, OpenAI Responses API, Anthropic Messages, and Google Gemini (`:streamGenerateContent`).
- **`contextvars`-based `httpx` dispatcher** with reference-counted thread-safe patching for nested sessions and concurrent `asyncio.gather` tasks.
- **Request filtering & flexible matching:** `ignore_hosts`, `ignore_localhost`, `ignore_request`, `ignore_fields` (dot-path + `*` wildcards), `ignore_query_params`, and `allow_playback_repeats`.
- **Actionable `UnmatchedRequestError` diagnostics:** distinguishes exhausted replay queues from unmatched requests and prints a unified diff against the closest recorded request.
- **Atomic cassette writes** (`NamedTemporaryFile` + `os.fsync` + `os.replace`) and safe default `save_on_error=False` so failing tests never overwrite cassettes with partial data.
- **PEP 561 `py.typed` marker**, strict `mypy` verification, `pytester` end-to-end plugin tests, and GitHub Actions CI matrix (Python 3.10–3.13).

### Fixed
- Binary payloads (`base64`) and JSON primitives (`null`, strings) now round-trip faithfully via explicit `body_encoding`.
- Anthropic cache tokens (`cache_creation_input_tokens`, `cache_read_input_tokens`) and Gemini `thoughtsTokenCount` are now included in usage and cost calculations.
- Boundary-safe model pricing prefix matching prevents short prefixes like `gpt-4` from matching `gpt-4o`.
- Parametrized pytest tests with `@pytest.mark.tape(name=...)` no longer collide on cassette filenames.
- `Cassette.load()` wraps malformed JSON and unsupported schema versions in `CorruptCassetteError`.

## 0.1.0 - 2026-11-25

- Initial release with sync/async `httpx` record & replay, secret scrubbing, OpenAI/Anthropic/Gemini JSON parsers, assertions, pytest plugin, and CLI.

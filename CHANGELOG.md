# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.5.1] - 2026-12-28

### Added

- `OllamaDeveloperKit(num_ctx=...)` and `OllamaLLMKit(num_ctx=...)` set the context
  window. Without it the server's default applies, which can use far more memory
  than the model itself.
  `LocalLLMKit` calls accept `num_ctx=` on the Ollama backend.
- `SpendBudget(allow_overshoot=True)` lets one call start while any budget is left, as
  before.

### Changed

- **`SpendBudget` refuses a call whose estimated cost does not fit in what is left.** It
  used to let one call go over the limit. The estimate assumes `max_tokens` is used up, and
  a model without a price is estimated at the dearest known rate.
- **MCP servers hide exception text from clients over HTTP by default.** Pass
  `MCPServerSettings(mask_errors=False)` to send it. stdio servers still send it.
- `MCPClientConfig.timeout` defaults to 60 seconds instead of no limit.
- MCP: a repeated request answered from memory no longer uses the rate limit. A sync tool
  that times out keeps its concurrency slot until its thread returns.
- Ollama and Hugging Face streams and embeddings respect the request timeout (300 seconds
  by default).
- Video pipeline: `arun` with `processing_mode="passive"` and a list of frames fails in the
  `load` stage with `ValueError`, as `run` does. When transcription fails outside safe
  mode, the frame analysis running beside it is cancelled.
- The default Gemini embedding model is now `gemini-embedding-2`, because Google shut
  down `text-embedding-004`. Its vectors have 3,072 dimensions instead of 768 and are
  not compatible with older ones: re-embed stored data.

### Internal

- No function has a cyclomatic complexity above 20, and ruff enforces it (`C901`). The
  27 most complex functions and the HTTP gateway's `create_app` were split; their results
  are unchanged. 29 files lost lint exceptions that they no longer needed.

### Security

- The docs are built on Python 3.13 with `docutils` 0.23.1 or later, which fixes
  CVE-2026-144963 and CVE-2026-144966. Only the `docs` extra is affected.

### Fixed

- `stream`, `astream`, `embed` and `aembed` raised `NotImplementedError` on the OpenAI,
  Ollama and Hugging Face kits, and on the Gemini kit too.
- `GoogleEmbedder` with `gemini-embedding-2` returns one vector per text, and sends the
  task as a text instruction because the model has no task type parameter.
- Importing RactoGateway modules for the first time from several threads could fail with
  `_DeadlockError`. Packages now load their exports on first use, which also makes
  imports faster.
- Budgets: a call without a reported usage is charged its estimate; it was counted as free.
- `FallbackKit` made more calls to a failing kit than `breaker_threshold` allows when the
  kit also retried.
- MCP server: anonymous clients shared idempotency keys, so one could receive another's
  result. Keys are now separate for each client address.
- MCP server: truncated output could be longer than `max_output_chars`, and the log
  contained full exception messages.
- MCP server on SDK 2.x: text printed by a tool reached the stdio client as invalid
  JSON-RPC when the server stopped.
- `MCPSession` reconnected, and lost its server-side state, after any error. It now does so
  only when the connection is lost.
- Streams report cached tokens on OpenAI and Gemini, so `cost_usd` is no longer too high.
- Batch results report `content_filter` and cached tokens.
- `VideoProcessorPipeline.run(store_in_rag=True)` works with `RactoRAG`. It called a method
  that class does not have.
- `PageIndexRAG`: a PDF that could not be read was marked as indexed, so trying again
  returned nothing.
- `RactoRAG.aingest_dir` warns about files it skips, as `ingest_dir` does.
- SQL analyst: `allowed_tables` and `table_docs` hid or missed every table when
  `schema_include_row_counts=True`.
- Ollama: `ChatConfig(extra={"options": {...}})` no longer discards `temperature` and
  `max_tokens`.

## [0.5.0] - 2026-12-27

MCP repair release: every transport is now tested end to end against real
servers, on MCP SDK 1.x and 2.x.

### Fixed

- Tool schemas: a required `x: str | None` accepts `null`; `*args` / `**kwargs` are no
  longer listed as required strings, and the other arguments of such tools are validated.
- Tool and parameter descriptions use the whole docstring (up to 1,024 characters), not
  only the first line. This applies to every kit, not only MCP.
- `MCPClientConfig(transport="streamable-http")` used the SSE client and could
  not talk to a streamable-HTTP server.
- `MCPAgent.arun()` failed every remote tool call with "Cannot call ...
  synchronously from within a running event loop".
- `MCPAgent` dropped the user's question after the first tool call and sent
  empty assistant messages, which some providers reject. Token usage and cost
  now cover every turn, tool arguments are validated, output is capped and
  marked as untrusted, and the kit's own tool loop no longer runs as well.
- The documented `RactoMCPClient(cfg).list_tools_sync()` returned a list that
  `MCPAgent` and the kits cannot use. Use the new `to_registry_sync()`.
- A failed or cancelled connection leaked its server process and could cancel
  unrelated code in the same task. It now closes cleanly and raises
  `ConnectionError` with the real cause.
- Client: third-party schemas with nullable types, unions, non-string enums or
  `$ref` no longer fail or lose their nested structure; `list_tools()` follows
  pagination; images and structured output are no longer silently dropped.
- Server: Pydantic-model parameters arrive as models, `null` is accepted for
  `Optional` parameters, and non-string results are sent as JSON instead of
  Python `repr`.
- Server: a slow sync tool no longer blocks every other request.
- Server: a request resent with the same JSON-RPC id ran the tool again.
- Registering a tool with a parameter type Pydantic cannot describe no longer crashes.
- Server: `print()` in a stdio tool no longer corrupts the protocol (SDK 1.x).
- Server: `version` and `description` are sent to clients, and an SSE client
  disconnecting no longer logs a `TypeError`.
- Registering a `@tool` function under another name no longer renames it in
  other registries; nested model fields named `title` stay in tool schemas.

### Added

- `RactoMCPServer.run("streamable-http")` and
  `get_asgi_app("streamable-http")` (endpoint `/mcp`).
- `MCPClientConfig(headers=..., timeout=...)`; without `headers` the client could
  not reach a token-protected `RactoMCPServer`.
- `to_registry_sync()` on `RactoMCPClient` and `MCPMultiClient`,
  `MCPToolResult.structured_content`, `MCPAgent(tool_timeout=30)`, `MCPToolError`.
- Support for MCP SDK 2.x (`mcp>=1.30,<3`).
- `@server.tool`, `@server.resource("orders://{id}")` and `@server.prompt`; client
  methods `read_resource`, `list_resources`, `get_prompt` and `list_prompts`.
- `MCPContext`: tools can see the session, the authenticated user, remembered
  state and how many calls the caller has made, and can report progress.
- `auth_tokens={token: user}` and `token_verifier=` for per-user authentication.
- `idempotency_key=` on `call_tool()`: a retry returns the first result, also on a
  new connection.
- `MCPSession`: a persistent connection for sync code and `MCPAgent`.
- `scripts/sync_version.py`: `_version.py` is the only file to edit for a release.
- `MCPServerSettings`: timeout, concurrency, rate limit, output cap, error masking
  and stateless HTTP. `GET /health` on the HTTP transports.

### Changed

- Remote tools called through a registry raise `MCPToolError` when the tool
  reports an error. They used to return the error text as a normal result.
- `MCPAgent.arun()` limits each tool call to 30 seconds by default.
- Dependency caps raised after the full suite passed on the new majors:
  `huggingface_hub<3`, `pandas<4`, `pypdf<8`, `plotly<8`, `rapidfuzz<5`,
  `imagehash<6`. `kafka-python` 3 and `pymilvus` 3 stay excluded until they are
  tested against a live broker and server.

## [0.4.3] - 2026-12-15

Closes the known gaps left after 0.4.2: budget accounting against real usage,
one unknown-price policy, a shared retry budget, a sliding-window rate
limiter, a vector index for the semantic cache, row-generator blocking in the
SQL guard, an Aadhaar type, a hardened core with stability and deprecation
policies, and supply-chain gates (bandit, pip-audit, strict mypy everywhere,
coverage gates, SBOMs, Sigstore signatures, build provenance).

### Security

- **SQL guard blocks unbounded row generators.** `generate_series`,
  `generate_subscripts`, `GENERATE_ARRAY`, ClickHouse `numbers()` /
  `system.numbers`, `range()` and similar are rejected in the select list and
  as table functions in `FROM`; string amplifiers (`repeat`, `lpad`, `rpad`,
  `space`, `replicate`) need a constant length of at most 10,000. Opt in with
  `SQLAnalystPipeline(allow_set_returning_sql=True)`. The lexical guard blocks
  the generator names even without sqlglot.
- **SQL guard accepts SQLAlchemy dialect names.** `ReadOnlySQLGuard.check(sql,
  dialect="postgresql")` used to make the syntax-tree check fail to parse and
  silently fall back to the lexical check. (`SQLAnalystPipeline` already
  converted the name and was not affected.)
- **Aadhaar Virtual IDs** (16 digits, Verhoeff-checked) are redacted by
  `PIIRedactor` (`AADHAAR_VID`), and `RactoMailKit` treats Aadhaar numbers as
  sensitive.
- The Ollama helpers refuse non-http(s) base URLs before calling `urlopen`.
- Wheels and sdists exclude `*.bak` / `*.orig` / `*.rej` files.

### Added

- `UnknownPricePolicy` (`"max_known"` default, `"fixed"`, `"reject"`): the one
  rule for pricing a model missing from the price table, used by the budget
  estimate, settlement and `record()`. `pricing.price_of()`,
  `pricing.enforced_cost()`.
- `SpendBudget`: settles against actual token usage
  (`settle(res, cost, model=..., usage=...)`), caps in-flight reservations per
  user (`max_in_flight=16` by default for per-user budgets,
  `TooManyInFlightError`) and expires unsettled holds (`hold_ttl_seconds=900`).
  New `held()`, `in_flight()`, `cost_of()`.
- `ractogateway.identifiers`: `verhoeff_valid`, `verhoeff_check_digit`,
  `luhn_valid`, `iban_valid`, `is_valid_aadhaar`, `is_valid_aadhaar_vid`,
  `mask_aadhaar`, and the `Aadhaar` / `AadhaarNumber` Pydantic type (validated,
  serialised masked unless `context={"reveal_pii": True}`).
- `RetryBudget` and `FallbackKit(retry_budget=...)`: every retry layer in one
  request (fallback chain, per-kit `RetryPolicy`, stream retries) draws from
  one shared budget; `resilience.retry_budget()` context manager.
- `RedisRateLimiter` sliding-window log (default): `RateLimitConfig(
  window_seconds=60, algorithm="sliding" | "fixed")`, Redis server time,
  Redis-Cluster-safe keys.
- `SemanticCache(index="auto" | "numpy" | "faiss" | "python" | factory)`:
  per-scope vector index (about 0.2 ms vs 53 ms per lookup at 5,000 × 256).
- `RactoGatewayDeprecationWarning` and a written versioning and deprecation
  policy (`docs/guide/versioning.md`).
- The **hardened core** (`ractogateway._core.CORE_MODULES`): Pydantic-only
  imports (tested), 85% branch-coverage gate (`scripts/check_core_coverage.py`),
  public API snapshot (`tests/test_public_api.py`).
- Tests: provider contract tests against the real OpenAI, Anthropic, Google,
  Bedrock, Ollama and Hugging Face SDKs over mock transports; hypothesis
  property / fuzz tests (checksums, redaction, SQL guard, budget and retry
  budget under concurrency); chaos tests with random provider faults; an
  exception-policy test. 2,293 tests; core coverage 88.6%, package 76.2%.
- CI: bandit (medium+), pip-audit (core with no ignores; extras with a
  reviewed list), strict mypy with no per-module exemptions, a latest-SDK
  contract job, the core coverage gate.
- Releases: GitHub build-provenance attestations, CycloneDX SBOMs (core and
  all extras) and Sigstore signatures attached to each GitHub release.
- `GOVERNANCE.md`, `MAINTAINERS.md`, `ADOPTERS.md`, `.github/CODEOWNERS`.

### Changed

- `RedisRateLimiter` uses a sliding window by default. Counters live under new
  keys, so limits start fresh after the upgrade; `algorithm="fixed"` keeps the
  old behaviour.
- Telemetry reports the cost of a model with no price as unknown:
  `SpanRecord.cost_usd` is `None` and the `llm.cost_usd` span attribute and
  cost metric are omitted (they used to record `0.0`).
- Provider SDK caps raised after contract tests passed: `openai<4`,
  `google-genai<4`, `anthropic<3`, `sentence-transformers<7`, `redis<9`,
  `opencv-python<6`.
- The six developer kits share client caching, adapter pooling and
  `embed()` / `aembed()` through `KitPlumbingMixin` and
  `EmbeddingPipelineMixin` (kit code 2,706 → 2,149 lines).
- Broad `except Exception` handlers cut from 162 to 104; each remaining one
  states its reason (ruff `BLE` is enabled).
- Coverage ratchet raised to 75% (whole package).

### Fixed

- Gemini tool calling: function declarations are wrapped in a `Tool`
  (`{"function_declarations": [...]}`) as the SDK requires.
- Ollama and Hugging Face kits no longer pass `native_thinking`,
  `thinking_budget` or `reasoning_effort` through to the SDK (`TypeError`).
- Anthropic SDK 2.x: arguments the installed SDK does not accept are sent in
  `extra_body` instead of raising (`adapters._sdk_compat.fit_to_signature`).
- Pipelines (`list_classifier`, `sql_analyst`, `video_processor`) now pass
  strict mypy (they were exempt); `ClassifierResult.as_enum()` and the
  video transcribers gained correct types.

### Deprecated

- `SpendBudget(unknown_cost_usd=x)` → `SpendBudget(unknown_price=UnknownPricePolicy("fixed", x))`;
  `SpendBudget(strict_unknown_price=True)` → `SpendBudget(unknown_price="reject")`.
  Both still work and warn; removal in 0.6.0.

### Not done in this release (needs people, not code)

An independent external security review, a second maintainer, named
production users and a defect-free period are tracked in `GOVERNANCE.md`.

## [0.4.2] - 2026-12-13

Fixes every finding of the 0.4.0 deep audit (ids F-xx) except the package split (F-22,
a release decision). Regression tests: `tests/test_audit_regressions.py`,
`TestServerHardening` in `tests/test_gateway_server.py`, plus new suites for kit streaming,
the list classifier, the JSON-schema validator, Redis helpers, truncation and the Celery
worker.

### Security

- **SQL guard parses the SQL (F-15).** With `sqlglot` (now in the `pipelines-sql*` extras)
  `ReadOnlySQLGuard` checks the syntax tree for the engine's dialect: no write/DDL nodes,
  system catalogs, introspection functions (`version()`, `current_setting()`, `pg_*`,
  `lo_*`), recursive CTEs (`allow_recursive_sql=True` to permit) or more than one join
  without `ON`/`USING`. Ordinary queries the keyword denylist used to reject
  (`REPLACE(...)`, columns named `comment` / `release` / `lock`) now run. Without sqlglot
  the lexical guard applies unchanged.
- **Statement timeout (F-15).** `SQLAnalystPipeline(statement_timeout_s=30)` sets a
  database-side deadline (PostgreSQL `statement_timeout`, MySQL `MAX_EXECUTION_TIME`,
  SQLite progress-handler abort).
- **Native tool messages (F-12).** After auto-executed tools, results go back as each
  provider's own tool-result messages (OpenAI / Hugging Face `tool` role, Ollama `tool`,
  Anthropic `tool_result`, Gemini `function_response`, Bedrock `toolResult`) instead of a
  synthetic user message. The provider's raw assistant turn is replayed verbatim where
  available, preserving thinking blocks and thought signatures. Every result is prefixed
  as untrusted data. Custom adapters without `supports_native_tool_messages` keep the
  delimited synthetic message.

- **Cache isolation (F-01, F-02).** Exact and semantic caches key on a fingerprint of the
  whole request (history, tools, attachments, response model, every generation parameter,
  `extra`) plus the new `ChatConfig.cache_namespace`. Requests with history, tools or
  attachments are not cached unless a namespace is set. The semantic cache only compares
  queries inside the same scope. `ChatConfig.use_cache=False` bypasses caching per call.
- **Gateway server (F-09, F-25).** `allow_any_model` now defaults to `False`. With API keys
  set, client identity comes from the key, never from the body's `user`. New
  `max_body_bytes` (413), `request_timeout_s` (504) and `max_requests_per_minute` (429).
  `serve()` / `ractogateway serve` refuse a non-loopback host without keys
  (`--allow-unauthenticated` to override). Upstream 5xx error text is no longer returned to
  clients; embeddings check capability explicitly and validate `dimensions`.
- **Guardrails (F-16).** `PIIRedactor` adds Indian phone, Aadhaar (Verhoeff-checked), PAN,
  passport, UPI ids and obfuscated emails. `PromptInjectionGuard` scans after NFKC,
  zero-width stripping, leetspeak folding and base64 decoding, and knows more phrasings
  (German, French, Spanish). Both are documented as best-effort.
- **Tools (F-11, F-12).** Arguments are validated against the function signature before the
  call (`ToolRegistry.validate_arguments`, `ToolArgumentError`). Tool output is fed back
  inside a block labelled as untrusted data.

### Fixed

- Cache hits return a copy with `cache_hit=True`, `cost_usd=0.0`, `provider_calls=0`; stored
  entries cannot be mutated by callers and budgets are not charged twice (F-03, F-28).
- `usage`, `cost_usd` and the new `provider_calls` sum every validation retry and tool turn
  (F-05).
- Validation retries resend attachments, reasoning settings and `extra`, and the
  correction turn includes the original request (F-21).
- `SpendBudget.reserve()` / `settle()` / `release()`: `GuardedKit` holds an estimate while a
  call is in flight, so concurrent callers cannot all pass the check (F-06). Unknown model
  prices fail closed: `unknown_cost_usd=` or the reserved estimate is charged, with a
  warning; `strict_unknown_price=True` refuses such calls (F-07). Streams are charged too.
- Provider SDK clients are reused (one sync client, one async client per event loop) with an
  explicit timeout (300 s, `RACTOGATEWAY_REQUEST_TIMEOUT`); SDK retries are disabled when a
  `RetryPolicy` owns retries (F-08).
- `achat()` no longer blocks the event loop: semantic-cache embedding/search and sync tools
  run in worker threads; independent tool calls run concurrently with a per-tool timeout
  and output cap (F-10).
- Tool JSON schemas keep `enum` (Literal), `items` (list), `anyOf` (Union), `format`
  (datetime), value types (dict) and nested models (F-11).
- `FallbackKit` falls back only on provider failures (timeouts, connection errors, 429, 5xx,
  auth) and has a per-kit circuit breaker (`breaker_threshold`, `breaker_cooldown`) (F-13).
- `RedisRateLimiter` check-and-consume is one atomic Lua script; Redis classes reuse one
  client; docs now say "fixed window" (F-14, F-27).
- `RetryPolicy` no longer retries 409/425 by default and honours `Retry-After` up to
  `max_retry_after` (120 s) instead of clamping it to `max_delay` (F-24).
- Coverage is measured on the whole package (was `ractogateway._models` only); optional
  Google tests skip when the extra is missing (F-17).

### Changed

- **Structured output no longer invents data by default (F-04).** When required fields
  stay missing after all retries, `ResponseModelValidationError` is raised.
  `ChatConfig(allow_autofill=True)` restores placeholders for str / list / dict fields only
  (never numbers or booleans) and lists them in `LLMResponse.autofilled_fields`.
- **One chat and streaming pipeline (F-18, F-19).** The six developer kits share
  `chat()`, `achat()`, `stream()`, `astream()`, `_resolve_prompt()` and `_resolve_model()`
  from `ractogateway._chat_pipeline.ChatPipelineMixin`; a kit implements only its SDK
  event loop (`_stream_events` / `_astream_events`). Kit code shrank from 5,840 to 2,706
  lines (plus a 587-line shared pipeline) and no kit method on the chat/stream path is
  above complexity C. Streams record telemetry once, after usage is known (OpenAI's
  usage arrives in a trailing event).
- Complexity hot spots split into single-purpose helpers with unchanged behaviour:
  `validate_json_schema` (CC 58 → 13), `PolicyCompliance._score` (43), `check_layout`
  (42), `ListClassifierPipeline` response parsing (41), the SQL AST guard.
- New `LLMResponse` fields: `cache_hit`, `provider_calls`, `autofilled_fields`.

### Added

- **Price table maintenance (F-23).** `pricing.PRICING_AS_OF`, a one-time staleness warning
  after 120 days, `RACTOGATEWAY_PRICE_TABLE=/path/prices.json` (or YAML) process-wide
  overrides, `load_price_table()` and `active_cost_table()`. Telemetry and budgets use
  the same effective table.
- `SECURITY.md` (private disclosure via GitHub), `CONTRIBUTING.md` (checks and review
  rules) and a Dependabot configuration.

### Fixed (also)

- Silent `except: pass` handlers in the agent, classifier, SQL-analyst and video pipelines
  now log (warning for cache / memory / audit failures, debug for expected fallbacks)
  (F-20).
- `RactoCeleryWorker` returned `LLMResponse.model_dump()` including the provider SDK
  object, which a JSON broker cannot serialise; it now excludes `raw`. Tasks retry only
  transient errors (timeouts, 429, 5xx), not bad requests.

### Dependencies

- **Pinecone:** the `rag-pinecone` extra now installs `pinecone>=6.0,<12` instead of the
  deprecated `pinecone-client` (renamed upstream; its last release, 6.0.0, is only a
  deprecation notice). Run `pip uninstall pinecone-client` before upgrading: the two
  packages conflict. `PineconeStore` code is unchanged; new `tests/test_pinecone_store.py`
  checks its calls against the installed SDK's signatures.
- **Qdrant:** `QdrantStore.search()` raised `AttributeError` with any current
  `qdrant-client` (the client removed `search`; fresh installs got 1.20). It now uses
  `query_points`, and `rag-qdrant` requires `qdrant-client>=1.10`. New
  `tests/test_qdrant_store.py` runs the store end to end against Qdrant's in-memory mode.
- The `server` extra requires `starlette>=1.3.1` (was `>=0.40`): older releases have Host
  header, path and form-limit advisories (PYSEC-2026-161, -248, -249, -2280, -2281).
- `pip-audit` of a full development install: 32 vulnerable packages before this release,
  2 after (`chromadb` server-side issues and `orjson`, a transitive dependency; neither has
  a fixed release yet). On Python 3.10, Pillow 13 is not available, so the image / OCR
  extras stay on Pillow 12.3 there.
- GitHub Actions updated to the latest majors: `actions/checkout@v7`,
  `actions/setup-python@v7`, `actions/upload-artifact@v7`, `softprops/action-gh-release@v3`.

### Documentation

- New page **What's new in 0.4.2** (`docs/guide/whats_new_0_4_2.md`): a one-table upgrade
  checklist plus a plain-language before/after for each change.
- Guides rewritten for 0.4.2 behaviour: caching (`cache_namespace`, what is never cached,
  what a hit looks like), tools (validation, native tool messages, untrusted output),
  gateway (retry table, fallback breaker, budgets step by step, price overrides, server
  defaults), developer kits (`provider_calls`, `cache_hit`, `allow_autofill`), Redis
  (fixed-window rate limiter, atomic).
- Fixed doc examples that did not match the API: `SemanticCache(embedder=, threshold=)`
  → `embed_fn=`, `similarity_threshold=`; `ChromaStore(persist_directory=)` → `path=`;
  `PGVectorStore(connection_string=)` → `dsn=`; `RactoPrompt(system=)`; the Kafka stream
  example; `PageIndexRAG(kit=)` → `llm_kit=`; `RactoRAG.add_documents` → `ingest`;
  `.vectors[0].vector` → `.embedding`.
- New `tests/test_docs.py`: every Python example in `README.md` and `docs/` must parse, and
  its imports, module attributes and keyword arguments must exist in the code.
- The Sphinx build had 54 warnings, so Read the Docs (`fail_on_warning: true`) failed:
  autodoc's type-comment pass rewrote `pydantic.BaseModel.__annotations__`, which made every
  `ractogateway.evaluation` module fail to import. Fixed in `docs/conf.py`; the build is
  now warning-free, and a new CI `docs` job runs it with `-W`.
- `pyproject.toml`: the `docs` extra now requires Sphinx 8.1+ (what `docs/conf.py` uses);
  `pytest-cov` is in `dev`; the sdist ships `CHANGELOG.md`, `SECURITY.md` and
  `CONTRIBUTING.md`; new `Security` project URL.

## [0.4.0] - 2026-11-30

### Added

- **Gateway core** (guide: `docs/guide/gateway.md`).
  - `get_kit("provider/model")`, `rg.chat()` / `rg.achat()`: one string picks the kit. Presets for OpenAI-compatible providers: Groq, Mistral, DeepSeek, xAI, OpenRouter, Together, Fireworks, Perplexity, Cerebras, plus Azure OpenAI (v1 API).
  - `RetryPolicy`: exponential backoff with jitter and `Retry-After` support. Every kit takes `retry=`; retries wrap each provider call, so tool loops never re-run tools.
  - `FallbackKit`: an ordered chain of kits (or model strings) that acts as one kit, for chat, streams (before the first chunk) and embeddings. Raises `AllProvidersFailedError` when every kit fails.
  - `LLMResponse.cost_usd` and `LLMResponse.model` on every response. Pricing moved to the core module `ractogateway.pricing`, with cache-read / cache-write rates; `telemetry` re-exports it unchanged.
  - `ChatConfig(prompt_caching=True)`: Anthropic cache breakpoints (system prompt and tools) and Bedrock cache points. Every provider reports `usage["cache_read_tokens"]` / `usage["cache_write_tokens"]`.
  - `ractogateway.guardrails`: `GuardedKit` with `PIIRedactor`, `PromptInjectionGuard`, `KeywordGuard`, `RegexGuard`, `MaxLengthGuard`, `JSONOutputGuard`, `CustomGuard`. Blocks raise `GuardrailViolation`.
  - `SpendBudget`: per-user or global USD limits over a rolling window; raises `BudgetExceededError`.
  - New errors: `RactoGatewayRateLimitError` (with `retry_after`) and `RactoGatewayConnectionError`, both subclasses of `RactoGatewayAPIError`.
- **OpenAI-compatible HTTP gateway** (`ractogateway.server`, extra `[server]`): `/v1/chat/completions` (JSON and SSE streaming), `/v1/embeddings`, `/v1/models`, `/health`. Model aliases, fallback chains, bearer-key auth, retries, guardrails and per-client budgets, from CLI flags or a JSON / YAML config.
- **CLI**: `ractogateway chat | serve | providers | version`, also `python -m ractogateway`.
- **Agents**: `make_agent_tool()` for supervisor / specialist handoffs; `checkpoint_store=` with `run_id=` and `resume()` / `aresume()` for durable runs (`InMemoryCheckpointStore`, `FileCheckpointStore`).
- **Telemetry**: spans carry OpenTelemetry GenAI semantic-convention attributes (`gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.usage.*`, `error.type`) and are named `"{operation} {model}"`. The `llm.*` attributes remain.
- **Tests**: a contract suite runs the same checks on all six kits (`tests/test_kits_contract.py`), plus tests for the new gateway, server, CLI and agent features.

- **`ractogateway.ractosearch`**: embedded, Meilisearch-style search.
  - Typo-tolerant full-text search (Damerau distance, prefix search) with Meilisearch filter syntax: ranges, `IN`, `EXISTS`, `IS NULL` / `IS EMPTY`, `CONTAINS`, `STARTS WITH`, `_geoRadius` and `_geoBoundingBox`.
  - Facets with distribution and stats, sorting including `_geoPoint`, and highlighting.
  - Bucket-sort ranking using the rules `words → typo → proximity → attribute → sort → exactness`.
  - Filter-first vector search, plus hybrid search with weighted or RRF fusion.
  - Multilingual tokenisation: combining marks are kept, CJK and Thai text is split into bigrams, and diacritics are folded.
  - Embedding cache keyed by template text, and JSON save / load.
  - Roaring bitmaps via `pyroaring`, with a pure-Python fallback. New extra: `[search]`.
- **`ractogateway.evaluation`**: evaluation framework.
  - Golden-dataset loader that accepts any file or string: JSON, JSONL, CSV, TSV, YAML, XLSX, Parquet, Markdown, TXT, BEIR folders and DataFrames. It maps field aliases from Ragas, DeepEval, TruLens and LangSmith.
  - `evaluate` / `aevaluate` produce an `EvaluationReport` with bootstrap and Wilson confidence intervals and paired run comparison.
  - `LLMJudge` works with any kit or a plain callable.
  - Five metric families:
    - `rag_evaluation`: Ragas 0.4 metrics, TruLens groundedness, the full RAGChecker suite, citation accuracy, and metrics that need no LLM.
    - `retrieval_evaluation`: hit, recall, precision, MRR, MAP, nDCG and R-precision, plus a `RetrieverEvaluator` that runs your retriever and records latency.
    - `ingestion_evaluation`: parsing / OCR, chunking, embedding and self-retrievability checks, plus a synthetic test-set generator.
    - `agent_evaluation`: trajectory matching, tool-call metrics, policy checks, judged metrics, and pass@k / pass^k reliability runs.
    - `llm_evaluation`: G-Eval, rubric and pairwise judging (with position-bias checks), judge calibration, safety, schema compliance, summarisation, and BLEU / ROUGE / chrF / METEOR.
  - New extra: `[evaluation]`.
- **Multilingual and local embedders** in `rag.embedders`.
  - Local: `SentenceTransformerEmbedder`, `HuggingFaceLocalEmbedder` (mean / cls / last-token pooling), `FastEmbedEmbedder`, `OllamaEmbedder`, plus `download_embedding_model` for offline use.
  - Hosted: `HuggingFaceInferenceEmbedder`, `CohereEmbedder`, `JinaEmbedder`, `MistralEmbedder`, `BedrockEmbedder`.
  - Presets via `get_multilingual_embedder()`.
  - `BaseEmbedder` gains `embed_query` / `aembed_query`, so query prefixes and input types are applied automatically.
  - New extras: `[rag-local-embed]`, `[rag-hf-embed]`, `[rag-fastembed]`, `[rag-cohere]`, `[rag-http-embed]`, `[rag-embed-all]`.

### Changed

- Anthropic `usage["prompt_tokens"]` now counts all input, including cache-read and cache-write tokens, matching OpenAI and Gemini. Without prompt caching the numbers are unchanged.
- OpenTelemetry span names changed from `llm.chat` / `llm.embed` to `chat <model>` / `embeddings <model>`, as the GenAI conventions specify. The old name is kept in the `llm.span_name` attribute; in-memory `SpanRecord` names are unchanged.
- HTTP 429 errors (including Bedrock `ThrottlingException`) now raise `RactoGatewayRateLimitError`, a subclass of `RactoGatewayAPIError`.

### Fixed

- `RecursiveChunker` (RactoRAG's default chunker) produced wrong `start_char` / `end_char` offsets for most chunks, and its overlaps started mid-word. It dropped separators and re-joined pieces with spaces, so chunk text no longer matched the document. Chunks are now exact slices of the document, and overlaps align to piece boundaries. The new ingestion evaluator caught this.
- `GoogleEmbedder.aembed` called a non-existent `genai.AsyncClient`. It now uses `client.aio.models.embed_content`.
- `RactoRAG.retrieve` / `aretrieve` now embed the query with `embed_query`, so asymmetric models (E5, Cohere, Voyage, Gemini) are queried correctly.

## [0.3.0] - 2026-11-29

### Added

- **Amazon Bedrock kit** (`ractogateway.bedrock_developer_kit`, `pip install ractogateway[bedrock]`): `BedrockDeveloperKit` / `Chat` on the Bedrock **Converse API** — one interface for Nova, Claude, Llama, Mistral, Cohere, DeepSeek and more. `chat`/`achat`/`stream`/`astream`/`embed`/`aembed`, tool use (+ `auto_execute_tools`), images/documents/video, reasoning output, Guardrails (`guardrail_config`), prompt caching (`extra={"prompt_caching": True}`), cross-region inference profiles and ARNs, Titan & Cohere embeddings, and the full middleware stack (caches, router, truncation, tracing, metrics). History is sanitised for Converse's strict turn rules.
- **Claude on Bedrock / Vertex AI / Foundry**: `AnthropicDeveloperKit(platform="bedrock" | "vertex" | "foundry", client_kwargs={...})`.
- **Editable `RactoPrompt`**: `add_constraint(s)`, `drop_constraint(s)` (list indexing, negatives, or by text), `pop_constraint`, `replace_constraint`, `set_constraints`, `has_constraint`; `update(**fields)` (atomic, fully validated); `set_role`/`update_role`, `append_role`, `set_aim`, `append_aim`, `set_tone`, `set_context`/`append_context`/`clear_context`, `set_output_format`/`set_output` (format string or Pydantic class), `set_anti_hallucination`, `add_example`/`drop_example`; conditional `when=` on every edit; copy-returning `with_constraint`, `without_constraint`, `with_updates`, `copy_prompt`; `lock()`/`unlock()` with `PromptLockedError`.
- `ChatConfig.reasoning_effort` (`minimal`…`max`) mapped per provider (Anthropic `output_config.effort`, OpenAI `reasoning_effort`, Gemini 3 `thinking_level`).

### Fixed

- Anthropic: current models (Claude Opus/Sonnet 4.6+, Claude 5, Fable) now get adaptive thinking and no `temperature`/`top_p`/`top_k`, which those models reject with HTTP 400. `budget_tokens` is clamped to the API limits on older models. `refusal` stop reason maps to `CONTENT_FILTER`.
- Anthropic streaming: `prompt_tokens` was always 0 (input tokens arrive in `message_start`).
- OpenAI: o-series / GPT-5+ models use `max_completion_tokens` and omit `temperature`; malformed tool-call JSON no longer crashes the response.
- Gemini: `native_thinking` never returned thoughts (`include_thoughts` was missing); Gemini 3+ uses `thinking_level` instead of `thinking_budget`.
- Chain-of-thought is idempotent (no duplicated constraint).
- Pricing/context lookups accept Bedrock/Vertex-decorated model IDs; corrected Claude Opus 4.6 and Haiku 4.5 prices; added current Claude, GPT-5.4/5.5 and Nova entries.

### Security

- **Critical — RCE in SQL analyst pandas/polars step**: LLM-generated code ran under `exec()` with `getattr`/`type` available and no attribute filtering (`().__class__.__base__.__subclasses__()` → `os.system`; `pd.read_pickle(url)`; `df.to_csv(path)`). Code is now AST-validated (no imports, dunder/private names, frame attributes, file/network I/O methods, `eval`/`query`, `.format`, `while`) and the builtins allowlist no longer includes `getattr`/`hasattr`/`type`.
- **Critical — SQL read-only guard bypasses**: `COPY … TO PROGRAM`, `ATTACH`, `SELECT … INTO OUTFILE`, `DO $$…$$`, stacked statements, dangerous functions (`pg_read_file`, `query_to_xml`, `dblink`, `pg_sleep`, …) and MySQL/Postgres string-escaping differentials. Rewritten guard: single statement, `SELECT`/`WITH`/`VALUES` only, dual-dialect lexing; plus database-enforced read-only transactions (PostgreSQL, MySQL/MariaDB, SQLite).
- **High — SQL analyst RBAC bypass**: `allowed_tables` / `blocked_columns` / `mask_columns` were only applied to the schema shown to the LLM. They are now enforced on the generated SQL (`SQLAccessPolicy`), blocked columns are stripped from `SELECT *` results, and masked-column aliasing / whole-row conversions are rejected.
- **High — SSRF**: agent `http_get` tool and video URL downloads could reach loopback/private/cloud-metadata addresses (incl. via redirects) with unbounded response size. Now validated per redirect hop and size-capped (`RACTOGATEWAY_ALLOW_PRIVATE_URLS=1` to opt in).
- **High — SQL injection in `PGVectorStore` filters** (keys interpolated via `repr()`); keys are now bound parameters and table/distance are validated.
- **High — Milvus expression injection** in `search(filters=…)` and `delete(ids)` (an id could turn a delete into delete-all); literals are now escaped and field names validated.
- **High — unauthenticated MCP SSE server on `0.0.0.0`**: now binds `127.0.0.1` by default, supports bearer-token auth (`auth_token=` / `RACTOGATEWAY_MCP_TOKEN`), validates Host/Origin (DNS rebinding), and refuses non-loopback binds without a token unless `allow_unauthenticated=True`.
- **Medium — insecure deserialization**: `FAISSStore.load()` unpickled the chunk file; chunks are now stored as JSON and legacy pickles require `allow_pickle=True`.
- **Medium — symlink escape in `ingest_dir`** (RactoRAG and PageIndexRAG); files resolving outside the root are skipped.
- **Medium — identifier injection in schema sampling** queries (table/column names from the DB are now dialect-quoted).
- **Low — Prometheus exporter bound to all interfaces**; now `addr="127.0.0.1"` by default.
- Red-team round 2 fixes:
  - `max_rows` bypass: a `LIMIT` inside a subquery, string or comment suppressed the row cap. Only a top-level trailing LIMIT now counts, and rows are capped client-side with `fetchmany`.
  - Sandbox memory/CPU DoS: huge constants, constant-folded powers/products, and dynamic sequence repetition are rejected.
  - Numpy escape hatches (`tofile`, `dump`, `tobytes`, `ctypes`, `fromfile`, ...) were added to the forbidden attributes.
  - `TABLE x` (PostgreSQL) bypassed `allowed_tables`; it is now rejected and also tracked inside UNION.
  - The video loader routed any URL *containing* `youtube.com` to yt-dlp, skipping the SSRF checks; routing now matches the URL host.

### Changed

- **Breaking (security defaults)**: `RactoMCPServer.run("sse")` defaults to `host="127.0.0.1"`; `PrometheusExporter` defaults to `addr="127.0.0.1"`; `FAISSStore.load()` refuses legacy pickle files without `allow_pickle=True`; the SQL analyst rejects queries that touch tables outside `allowed_tables`.
- Bedrock: automatic fallbacks for models without system-prompt or tool-streaming support; new `generate_image()` (Nova Canvas, Titan Image, Stability), `rerank()` (Cohere / Amazon Rerank), `list_models()` (foundation models + inference profiles); Titan v1/multimodal and Cohere Embed v4 embedding bodies.
- Default Anthropic model is now `claude-opus-5-5` (router fallback `claude-haiku-5-5`).
- Security: raised dependency floors/caps that blocked vulnerability fixes found by `pip-audit` — `pillow>=13.0`, `pypdf>=6.21.4`, `starlette>=1.3.1` (mcp-sse), `mcp>=1.30`, `nltk>=3.10.4`, `pytest>=9.0.3`; `anthropic` range widened to `>=0.80,<2.0`.

## [0.2.2] - 2026-03-07 (not published to PyPI — shipped as part of 0.3.0)

### Added

- **AgentPipeline — 5 production upgrades** (`ractogateway.pipelines.agent`):
  - **Parallel tool execution**: LLM can now emit `{"tool_calls": [...]}` to run multiple independent tools simultaneously. Sync path uses `ThreadPoolExecutor` (controlled by `max_parallel_tools`); async path uses `asyncio.gather`.
  - **State-aware memory**: Each transcript now includes a "PRIOR TOOL RESULTS" memo so the LLM avoids redundant calls. Deduplication key is `tool_name(sorted_json_input)`.
  - **Graceful retries**: New `tool_retries` constructor param passed to `ToolExecutor` — failing tools are retried transparently before the error is reported to the LLM.
  - **Dynamic step scaling**: New built-in `request_more_steps(additional, reason)` tool; loop uses a mutable `step_cap`; capped by `max_step_extension` (default `0`, opt-in).
  - **Structured output validation**: `run(response_format=MyModel)` / `arun(response_format=MyModel)` parse the final answer into a Pydantic model stored in `AgentResult.parsed_output`; falls back to a single LLM correction call on parse failure.
- **AgentPipeline — per-stage error isolation** for `VideoProcessorPipeline` (`StageError` model with `stage`, `error_type`, `message`, `traceback`; `result.stage_errors` list; `result.has_errors` / `result.is_failed` properties).
- **Promptless kit usage**: All five developer kits (`OpenAI`, `Google`, `Anthropic`, `HuggingFace`, `Ollama`) now work without a `RactoPrompt`. Calling `kit.chat(ChatConfig(user_message=...))` without a prompt or `default_prompt` automatically applies a sensible built-in assistant prompt instead of raising `ValueError`.

### Changed

- `AgentPipeline._parse_response` return type changed from `tuple[str | None, str, dict]` to `tuple[str | None, list[tuple[str, dict]]]` to support parallel calls.
- `AgentPipeline._run_loop` / `_arun_loop` converted from `for` to `while` loops with mutable `step_cap` to enable dynamic step extension.
- Helper logic extracted into `_filter_calls`, `_exec_sync`, `_exec_async`, `_apply_results` private methods for readability and branch-count compliance.
- `_build_system_prompt` extra-rules injection renumbered to rule 9 (was 7).
- Version bumped to `0.2.2`.

### Fixed

- `ValueError: No prompt in ChatConfig and no default_prompt on the kit` — kits now return a default prompt instead of raising, enabling bare `kit.chat(ChatConfig(user_message=...))` usage across all providers.
- `LLMResponse.content` (not `.text`) used correctly in `AgentPipeline` loop — fixes `AttributeError` that prevented the agent from running.
- `_build_system_prompt` `extra_rules` numbering corrected (rule 9, not 7).

---

## [0.2.1] - 2026-03-05

### Added

- **PageIndexRAG (vectorless RAG)** in `ractogateway.rag.page_index`: BM25 ranking + keyword decision index for page-level retrieval without embeddings or a vector database.
- **Native thinking support** across provider adapters via `ChatConfig.native_thinking` and `ChatConfig.thinking_budget`, including reasoning deltas in streaming (`StreamDelta.thinking`, `StreamChunk.accumulated_thinking`) and `LLMResponse.thinking` for supported providers.
- **VideoProcessor pipeline** in `ractogateway.pipelines.video_processor` with frame extraction/deduplication, transcription backends, frame analysis, summarization, optional RAG storage, and sync/async APIs.
- **Agent pipeline** in `ractogateway.pipelines.agent` with ReAct loop, pluggable tools, built-in `finish`/RAG/SQL/HTTP/memory tool factories, and sync/async execution.
- **Test coverage** for the new pipelines: `tests/test_video_processor.py` and `tests/test_agent_pipeline.py`.
- API and user-guide docs for PageIndexRAG, native thinking, video pipeline, and agent pipeline.

### Changed

- Export surface updated to expose new pipelines and RAG modules from `ractogateway.pipelines` and `ractogateway.rag`.
- Package version source remains centralized in `src/ractogateway/_version.py`, now set to `0.2.1`.
- Documentation and API reference navigation expanded for new pipeline and RAG pages.

### Fixed

- `GatewayMetricsMiddleware` metric description text updated for clearer Prometheus metric semantics.
- Formatting corrections in PageIndexRAG documentation pages.

---

## [0.1.4] — 2026-02-24

### Fixed

- **mypy strict** — `history_turns` in all three developer kits (`OpenAIDeveloperKit`,
  `GoogleDeveloperKit`, `AnthropicDeveloperKit`) now correctly typed as
  `list[ChatTurn] | None` instead of `list[dict[str, str]] | None`, eliminating
  18 `[arg-type]` errors. `m.role.value` is used in place of `m.role` so the
  string literal matches `ChatTurn.role: Literal["system","user","assistant"]`.
- Removed stale `# type: ignore[return-value]` comment from `adapters/base.py`
  that mypy flagged as `[unused-ignore]`.
- Removed redundant `# noqa: PLC0415` from `adapters/google_kit.py` (rule
  already globally suppressed in `pyproject.toml`).

### Changed

- Version bumped from `0.1.3` to `0.1.4` in `pyproject.toml`, `__init__.py`,
  `docs/conf.py`, and `README.md` badge.
- User guide (`docs/guide/userguide.md`) encoding artifacts corrected:
  em-dashes (`—`) and degree symbol (`°`) in the Tool Calling section restored
  from corrupted `?` characters; output code block re-labelled `text` instead
  of `json` to fix Sphinx highlighting warning.

---

## [0.1.3] — 2026-02-22

### Added

- **OpenAI Structured Outputs support** (`ractogateway.adapters._openai_schema`):
  - `sanitize_for_openai(schema)` — recursively strips all keywords rejected by the
    OpenAI `json_schema` response format (`default`, `title`, `minimum`, `maximum`,
    `minLength`, `maxLength`, `pattern`, `format`, `minItems`, `maxItems`, etc.) and
    enforces strict-mode invariants (`additionalProperties: false`, all properties
    listed in `required`) throughout the schema tree including `$defs`.
  - `validate_schema_for_openai(schema, model_name)` — early sanity check that raises
    a descriptive `ValueError` for constructs that cannot be auto-fixed (`not`,
    `if/then/else`, `allOf`, unsupported primitive types) *before* any API call is made.
  - `build_response_format(model)` — validates, sanitises, and returns the
    `{"type": "json_schema", "json_schema": {"name": ..., "schema": ..., "strict": True}}`
    dict ready to pass as `response_format` to OpenAI Chat Completions.
- **41 unit tests** in `tests/test_openai_schema.py` covering keyword stripping,
  strict-mode enforcement, `Optional` field handling, nested models, early validation
  errors, and `build_response_format` output.

### Changed

- `OpenAILLMKit._build_request` now automatically sets `response_format` via
  `build_response_format` whenever `prompt.output_format` is a Pydantic `BaseModel`
  subclass. Users can override by passing `response_format=...` in `kwargs`.
- `_schema_from_model` in `ractogateway.prompts.engine` now strips the same
  Pydantic-generated noise keywords from prompt-embedded schemas (previously only
  `title` was removed).
- Version bumped from `0.1.2` to `0.1.3` in `pyproject.toml`, `__init__.py`, and
  `docs/conf.py` (docs was incorrectly pinned to `0.1.1`).

---

## [0.1.1] — 2026-02-19

### Added

- **RAG pipeline** — full `ractogateway.rag` subsystem:
  - File readers: `TextReader`, `PdfReader`, `WordReader`, `SpreadsheetReader`, `ImageReader`, `HtmlReader`, `FileReaderRegistry`
  - Chunkers: `FixedChunker`, `RecursiveChunker`, `SentenceChunker`, `SemanticChunker`
  - Text processors: `TextCleaner`, `Lemmatizer`, `ProcessingPipeline`
  - Embedders: `OpenAIEmbedder`, `GoogleEmbedder`, `VoyageEmbedder`
  - Vector stores: `InMemoryVectorStore`, `ChromaStore`, `FAISSStore`, `PineconeStore`, `QdrantStore`, `WeaviateStore`, `MilvusStore`, `PGVectorStore`
  - `RactoRAG` main pipeline class
  - RAG install extras: `[rag]`, `[rag-all]`, `[rag-pdf]`, `[rag-word]`, `[rag-excel]`, `[rag-image]`, `[rag-nlp]`, `[rag-chroma]`, `[rag-faiss]`, `[rag-pinecone]`, `[rag-qdrant]`, `[rag-weaviate]`, `[rag-milvus]`, `[rag-pgvector]`, `[rag-voyage]`
- **Fine-tuning pipeline** — `ractogateway.finetune` subsystem:
  - `RactoDataset` with validation and JSONL export
  - `OpenAIFineTuner` — dataset upload and job management
  - `GeminiFineTuner` — single-turn text-pair fine-tuning
  - `AnthropicFineTuner` stub
- **`RactoFile`** — file attachment support in `RactoPrompt` for multimodal inputs
- **Short aliases** for `Chat` classes in each developer kit (`__init__.py` re-exports)
- **CI/CD workflows** — `python-app.yml` (tests) and `python-publish.yml` (PyPI publish)

### Changed

- Version bumped from `0.1.0` to `0.1.1` in `pyproject.toml` and `src/ractogateway/__init__.py`
- Developer kit `__init__.py` files updated with usage examples and cleaner public API surface
- Refactored top-level imports across all kits for consistency
- Updated linting rules in `pyproject.toml` (`PLC0415`, `PLR0913` ignores formalised)

---

## [0.1.0] — 2026-02-18

### Added

- Initial release of **RactoGateway** — a unified, production-ready AI SDK
- **RACTO Prompt Engine** (`ractogateway.prompts.engine`):
  - `RactoPrompt` — structured prompt with role, task, context, constraints, and `output_format`
  - Anti-hallucination guardrails built into every prompt
- **Developer Kits** with sync and async parity:
  - `OpenAIDeveloperKit` — chat, streaming, embeddings, tool calling
  - `GoogleDeveloperKit` — chat, streaming, embeddings, tool calling
  - `AnthropicDeveloperKit` — chat, streaming, tool calling
- **Adapter layer** (`ractogateway.adapters`):
  - `BaseLLMAdapter` abstract base class
  - `OpenAILLMKit`, `GoogleLLMKit`, `AnthropicLLMKit` provider adapters
- **Tool Registry** (`ractogateway.tools.registry`):
  - `@tool` decorator for registering callable tools
  - `ToolRegistry` for managing and passing tools to LLMs
- **Gateway runner** (`ractogateway.gateway`) — low-level provider-agnostic execution layer
- **Pydantic models** (`ractogateway._models`): `ChatResponse`, `EmbeddingResponse`, `StreamChunk`
- `py.typed` marker — full PEP 561 type information
- Install extras: `[openai]`, `[google]`, `[anthropic]`, `[all]`
- Apache 2.0 license

---

[Unreleased]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.4.0...v0.4.2
[0.4.0]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.4...v0.2.1
[0.1.4]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.1...v0.1.3
[0.1.1]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/IAMPathak2702/RactoGateway/releases/tag/v0.1.0

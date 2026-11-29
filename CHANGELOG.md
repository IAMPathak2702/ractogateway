# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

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
- **Critical — SQL read-only guard bypasses**: `COPY … TO PROGRAM`, `ATTACH`, `SELECT … INTO OUTFILE`, `DO $$…$$`, stacked statements, dangerous functions (`pg_read_file`, `query_to_xml`, `dblink`, `pg_sleep`, …) and MySQL/Postgres string-escaping differentials. Rewritten guard: single statement, `SELECT`/`WITH`/`VALUES`/`TABLE` only, dual-dialect lexing; plus database-enforced read-only transactions (PostgreSQL, MySQL/MariaDB, SQLite).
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

[0.2.1]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.4...v0.2.1
[0.1.4]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.1...v0.1.3
[0.1.1]: https://github.com/IAMPathak2702/RactoGateway/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/IAMPathak2702/RactoGateway/releases/tag/v0.1.0

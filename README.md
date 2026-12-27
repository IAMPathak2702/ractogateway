# RactoGateway

**One Python package for all production-grade LLM solutions.**

RactoGateway is a unified AI SDK that gives you a single, clean interface to OpenAI, Google Gemini, Anthropic Claude, Amazon Bedrock, Ollama (local), and HuggingFace. It includes anti-hallucination prompting, strict Pydantic validation, streaming, tool calling, embeddings, fine-tuning, RAG, prebuilt workflows, and production operations in one package. No more provider lock-in. No more inconsistent response formats. No more fragile glue code.

[![PyPI version](https://img.shields.io/pypi/v/ractogateway.svg)](https://pypi.org/project/ractogateway/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Documentation](https://img.shields.io/badge/docs-GitHub-green.svg)](https://github.com/IAMPathak2702/RactoGateway)

---

## What's New in 0.5.1

A repair release.

- **Streaming and embeddings work on every kit** that has them; several raised `NotImplementedError`.
- **Gemini embeddings use `gemini-embedding-2`**, because Google shut down `text-embedding-004`. Embed stored data again.
- **`SpendBudget` holds its limit**: a call whose estimated cost does not fit is refused.
- **Ollama `num_ctx=`** caps the context window, and with it the memory a model takes.
- **Safer MCP servers**: exception text stays on the server over HTTP, and anonymous callers at different addresses no longer share idempotency keys.

Upgrading from 0.5.0? Read [docs/guide/whats_new_0_5_1.md](docs/guide/whats_new_0_5_1.md).

## What's New in 0.5.0

The MCP release, tested end to end against real servers on MCP SDK 1.x and 2.x.

- **Every transport works**: `streamable-http` client and server, auth headers, timeouts, clean connection errors.
- **Servers remember callers**: `MCPContext` gives tools the session, user, stored state and call count; `MCPSession` keeps one connection open.
- **Requests run once**: resent requests return the first result; `idempotency_key=` makes retries safe.
- **Decorators**: `@server.tool`, `@server.resource`, `@server.prompt`.
- **Production settings**: per-user tokens, rate limits, timeouts, concurrency caps, `/health`, stateless mode.

Upgrading from 0.4.3? Read [docs/guide/whats_new_0_5_0.md](docs/guide/whats_new_0_5_0.md).

## What's New in 0.4.3

A hardening release that closes the known gaps.

- **Budgets settle against real usage** with one `UnknownPricePolicy` for unpriced models, a per-user in-flight cap (`TooManyInFlightError`) and hold expiry.
- **One retry budget per request** shared by `FallbackKit`, each kit's `RetryPolicy` and stream retries (`retry_budget=`).
- **Sliding-window `RedisRateLimiter`** (no minute-boundary bursts) and a **vector index for `SemanticCache`** (0.2 ms vs 53 ms per lookup at 5,000 entries).
- **SQL guard blocks row generators** (`generate_series`, `numbers()`, `repeat('x', 1e9)` ...); **`AadhaarNumber`** Pydantic type and Aadhaar VID redaction.
- **Hardened core**: Pydantic-only, 88.6% branch coverage (gate 85%; whole package 76.2%), public-API snapshot, strict mypy with no exemptions, bandit and pip-audit in CI, provider contract tests against the real SDKs, property and chaos tests. [Versioning and deprecation policy](docs/guide/versioning.md).
- **Verifiable releases**: Sigstore signatures, GitHub build provenance and CycloneDX SBOMs on every release.

Upgrading from 0.4.2? Read [docs/guide/whats_new_0_4_3.md](docs/guide/whats_new_0_4_3.md).

## What's New in 0.4.2

A stability and safety release: the library now does what the docs always said.

- **Caches keep users apart**: keys cover the whole request plus `ChatConfig(cache_namespace=...)`; hits are marked `cache_hit=True` with `cost_usd=0.0`.
- **Honest costs**: `usage` and `cost_usd` add up every retry and tool turn; `response.provider_calls` counts them. Update prices without a release via `RACTOGATEWAY_PRICE_TABLE`.
- **No made-up values**: structured output raises `ResponseModelValidationError` instead of filling `0` / `False`; `allow_autofill=True` opts back in for text fields.
- **Budgets hold under load** (reserve then settle) and unpriced models are no longer free.
- **Safer tools**: arguments validated, results sent as native tool messages labelled untrusted, async tools run in parallel with timeouts.
- **Locked-down HTTP gateway**: configured aliases only, refuses a public bind without `--api-key`, body/time/rate limits.
- **SQL analyst** parses SQL with `sqlglot` and sets a database-side timeout.
- **Fallback** only on provider failures, with a circuit breaker; Indian PII and obfuscated injection patterns in guardrails.

Upgrading from 0.4.0? Read [docs/guide/whats_new_0_4_2.md](docs/guide/whats_new_0_4_2.md) (one-table checklist).

## What's New in 0.4.0

- **One-string models**: `rg.chat("anthropic/claude-sonnet-5-5", "Hi")` or `rg.get_kit("groq/llama-3.3-70b-versatile")`, with presets for Groq, Mistral, DeepSeek, xAI, OpenRouter, Together, Fireworks, Perplexity, Cerebras and Azure OpenAI.
- **Reliability**: `RetryPolicy` on every kit (429 / 5xx / timeouts, honours `Retry-After`) and `FallbackKit` across providers.
- **Cost**: `response.cost_usd` on every call, `ChatConfig(prompt_caching=True)`, and `SpendBudget` limits per user.
- **Guardrails**: `GuardedKit` with PII redaction and prompt-injection blocking.
- **OpenAI-compatible proxy and CLI**: `ractogateway serve` and `ractogateway chat` (extra `[server]`).
- **Agents**: multi-agent handoffs (`make_agent_tool`) and resumable runs (`checkpoint_store=`, `resume()`).
- Also: RactoSearch (embedded search), the evaluation framework and multilingual embedders.

See [Gateway](#gateway-retries-fallback-cost-guardrails-and-the-http-proxy) and [docs/guide/gateway.md](docs/guide/gateway.md).

## What's New in 0.3.0

- **Amazon Bedrock kit**: `from ractogateway import bedrock_developer_kit as bedrock`. One interface for Nova, Claude, Llama, Mistral, Cohere, DeepSeek and more, with tools, attachments, Guardrails, prompt caching, embeddings, image generation, reranking and `list_models()`. See [Amazon Bedrock](#amazon-bedrock).
- **Claude on Bedrock, Vertex AI and Foundry**: `claude.Chat(platform="bedrock" | "vertex" | "foundry")`.
- **Editable prompts**: `prompt.add_constraint(...)`, `prompt.drop_constraint(2)`, `set_role`, `set_output_format(MyModel)`, conditional `when=`, copy-returning `with_*()` and `lock()`. See [Editing Prompts](#editing-prompts-new-in-030).
- **One reasoning setting**: `ChatConfig(reasoning_effort="high")`, mapped to each provider's own parameter.
- **Current-model support**: adaptive thinking for Claude 4.6+/5.x, GPT-5 / o-series request shaping, Gemini 3 `thinking_level`. Default Claude model: `claude-opus-5-5`.
- **Security hardening**: SQL analyst, generated-code sandbox, SSRF, MCP auth, vector-store injection and FAISS deserialization fixes. Some defaults changed; read [docs/guide/security.md](docs/guide/security.md) before upgrading.

Full details: [CHANGELOG.md](CHANGELOG.md).

**Using an AI coding assistant?** Point it at [`src/ractogateway/AGENTS.md`](src/ractogateway/AGENTS.md) (shipped in the package) or https://ractogateway.readthedocs.io/llms-full.txt for correct usage patterns.

---

## Table of Contents

- [What's New in 0.5.0](#whats-new-in-050)
- [What's New in 0.4.3](#whats-new-in-043)
- [What's New in 0.4.2](#whats-new-in-042)
- [What's New in 0.4.0](#whats-new-in-040)
- [What's New in 0.3.0](#whats-new-in-030)
- [Why RactoGateway?](#why-ractogateway)
  - [Use-Case Map](#use-case-map)
  - [Why It Stands Different](#why-it-stands-different)
  - [Platform Architecture](#platform-architecture)
  - [End-to-End Delivery Pipeline](#end-to-end-delivery-pipeline)
- [Installation](#installation)
- [5-Line Quick Start](#5-line-quick-start)
- [Gateway: Retries, Fallback, Cost, Guardrails and the HTTP Proxy](#gateway-retries-fallback-cost-guardrails-and-the-http-proxy)
- [RACTO Prompt Engine](#racto-prompt-engine)
  - [Editing Prompts (new in 0.3.0)](#editing-prompts-new-in-030)
- [Developer Kits](#developer-kits)
  - [Amazon Bedrock](#amazon-bedrock)
  - [Ollama — Run Any Model Locally, Zero API Key](#ollama--run-any-model-locally-zero-api-key)
  - [HuggingFace — Cloud Inference API + Local TGI / vLLM](#huggingface--cloud-inference-api--local-tgi--vllm)
- [Streaming](#streaming)
- [Async Support](#async-support)
- [Embeddings](#embeddings)
- [Tool Calling](#tool-calling)
- [Validated Response Models](#validated-response-models)
- [Multi-turn Conversations](#multi-turn-conversations)
- [Chain of Thoughts](#chain-of-thoughts)
- [Multimodal Attachments — Images & Files](#multimodal-attachments)
- [Low-Level Gateway](#low-level-gateway)
- [Switching Providers](#switching-providers)
- [Fine-Tuning](#fine-tuning)
- [RAG — Retrieval-Augmented Generation](#rag)
  - [PageIndexRAG — Vectorless BM25 RAG](#pageindexrag--vectorless-bm25-rag)
- [Prebuilt Pipelines](#prebuilt-pipelines)
  - [SQLAnalystPipeline](#sqlanalystpipeline)
  - [ListClassifierPipeline](#listclassifierpipeline)
  - [VideoProcessorPipeline](#videoprocessorpipeline)
  - [RactoMailKit](#ractomailkit)
  - [AgentPipeline](#agentpipeline)
- [Performance & Cost Optimization](#performance--cost-optimization)
  - [Exact-Match Cache](#exact-match-cache)
  - [Semantic Cache](#semantic-cache)
  - [Cost-Aware Routing](#cost-aware-routing)
  - [Token Truncation](#token-truncation)
  - [Batch Processing](#batch-processing)
  - [Combining All Optimizations](#combining-all-optimizations)
- [MCP (Model Context Protocol)](#mcp-model-context-protocol)
- [Redis Infrastructure](#redis-infrastructure)
  - [RedisExactCache — Distributed Response Cache](#redisexactcache--distributed-response-cache)
  - [RedisRateLimiter — Fleet-Wide Rate Limiting](#redisratelimiter--fleet-wide-rate-limiting)
  - [RedisChatMemory — Sliding-Window Conversation History](#redischatmemory--sliding-window-conversation-history)
  - [Production Pattern — Combining Redis Utilities](#production-pattern--combining-redis-utilities)
- [Celery Task Queue](#celery-task-queue)
  - [Never-Fail LLM Generation](#never-fail-llm-generation)
  - [Background Document Ingestion](#background-document-ingestion)
  - [Parallel Batch Inference](#parallel-batch-inference)
  - [RetryConfig — Exponential Backoff Policy](#retryconfig--exponential-backoff-policy)
- [Environment Variables](#environment-variables)

---

## Why RactoGateway?

Every LLM provider has a different SDK, different request format, different response structure, and different tool-calling schema. Building production AI applications means writing glue code, parsing deeply nested objects, and manually stripping markdown fences from JSON responses.

RactoGateway solves this by providing:

- **RACTO Prompt Engine** — a structured prompt framework (Role, Aim, Constraints, Tone, Output) that compiles into optimized, anti-hallucination system prompts
- **Five Developer Kits** — `gpt` (OpenAI), `gemini` (Google), `claude` (Anthropic), `local` (Ollama), and `hf` (HuggingFace) — each with `chat()`, `achat()`, `stream()`, `astream()`, `embed()`, and `aembed()`
- **Strict Pydantic models** for every input and output — no raw dicts anywhere
- **Automatic JSON parsing** — responses are cleaned of markdown fences and auto-parsed
- **Unified tool calling** — define tools once as Python functions, use them with any provider
- **Streaming with typed chunks** — every `StreamChunk` has `.delta.text`, `.accumulated_text`, `.is_final`, `.usage`
- **Chain of Thoughts** — `ChatConfig(chain_of_thought=True)` injects step-by-step reasoning into the system prompt across all five provider kits
- **RAG pipeline** — ingest files, embed, store, retrieve, and generate answers with one class
- **PageIndexRAG** — vectorless, page-level BM25 RAG; no embedding API, no vector store — pure Python decision-tree + Okapi BM25 retrieval
- **Four prebuilt pipelines** — SQL analytics, list classification, agentic tool loops, and video intelligence workflows with sync/async APIs
- **RactoMailKit** — grounded email intelligence with references, saved searches, memory, and V8 DAG helpers
- **Low-level Gateway** — wraps any adapter for direct prompt execution without `ChatConfig`
- **Exact-match cache** — SHA-256 LRU cache eliminates duplicate API calls with zero latency
- **Semantic cache** — cosine-similarity cache returns cached answers for semantically equivalent queries
- **Cost-aware routing** — `model="auto"` dynamically picks the cheapest model that can handle the request
- **Token truncation** — automatically trims conversation history before hitting context limits
- **Batch processing** — submit thousands of tasks at ~50 % cost via OpenAI & Anthropic Batch APIs
- **Redis distributed cache** — drop-in `RedisExactCache` shares the response cache across all servers in a fleet
- **Redis rate limiter** — fleet-wide token-budget enforcement per user ID, safe across concurrent processes
- **Redis chat memory** — sliding-window conversation history backed by Redis Lists, survives rolling deployments
- **Celery task queue** — background generation, retry-safe workflows, and parallel inference across worker nodes
- **Gateway layer (0.4.0)** — `"provider/model"` strings, retries, cross-provider fallback, `cost_usd` on every response, prompt caching, guardrails, spend budgets, an OpenAI-compatible HTTP proxy and a CLI

### Use-Case Map

RactoGateway is designed to cover the full lifecycle from prototype to production.  
These are the most common real-world use cases and the built-in modules used for each:

| Use case | What teams usually struggle with | How RactoGateway solves it |
| --- | --- | --- |
| Build a production chatbot/API endpoint | Different SDKs, request formats, and response parsing rules | Use one `ChatConfig` + one `LLMResponse` shape across OpenAI, Gemini, and Claude |
| Return strict JSON for backend automation | Models wrap JSON in markdown fences or drift from schema | `RactoPrompt(output_format=YourModel)` embeds JSON Schema and auto-cleans/parses JSON |
| Add tool calling to business workflows | Provider-specific function-calling payloads and parsing | Register Python functions once with `ToolRegistry`; execute tool calls through a unified interface |
| Add streaming UX in web/mobile apps | Different stream event formats per provider | Consume typed `StreamChunk` objects (`delta`, `accumulated_text`, `is_final`, `usage`) |
| Build retrieval-augmented assistants (RAG) | Integrating readers, chunkers, embedders, stores, and retrieval prompts | `RactoRAG` handles ingest -> embed -> store -> retrieve -> generate with pluggable components |
| Search and reason over mailbox history | Email threads are fragmented, noisy, and hard to cite | `RactoMailKit` adds grounded search, saved searches, memory, and typed references |
| Analyze PDFs/images alongside text prompts | Multimodal payload formats vary by provider | `RactoFile` + `to_messages(provider=...)` translates content blocks automatically |
| Keep costs predictable at scale | Duplicate requests, overpowered model usage, token overruns | Exact cache, semantic cache, cost-aware routing (`model="auto"`), and token truncation |
| Run resilient background AI jobs | Long-running tasks fail in request threads | `RactoCeleryWorker` supports retries, async ingestion, and parallel fan-out |
| Operate across many app servers | In-memory cache/memory/rate limits do not scale horizontally | Redis modules provide distributed cache, fleet-wide limiter, and shared chat memory |
| Plug into MCP ecosystems | Extra glue to expose or consume tool servers | Built-in MCP server/client/multi-client + agent loop for stdio/SSE flows |
| Fine-tune and ship provider-specific models | Data formatting and job lifecycle management differ by platform | Unified dataset APIs plus provider adapters for OpenAI, Gemini, and Anthropic fine-tuning |

### Why It Stands Different

Most libraries solve one layer (only chat calls, only RAG, or only prompting).  
RactoGateway is different because it combines provider abstraction, strict typing, and production infrastructure in one package.

| Dimension | Typical approach | RactoGateway approach | Practical impact |
| --- | --- | --- | --- |
| Provider support | Rebuild code when switching SDKs | Same mental model across OpenAI, Gemini, Claude | Easier migration and multi-provider strategy |
| Prompt reliability | Ad-hoc strings scattered across code | Structured RACTO prompt model with guardrails | More consistent outputs and fewer hallucinations |
| Output safety | Manual `json.loads` and fragile parsing | Typed response models + automatic JSON cleanup | Less runtime parsing failure in APIs/jobs |
| Tool integration | Vendor-specific tool schemas | Single `ToolRegistry` and normalized `ToolCallResult` | Faster implementation of tool-based assistants |
| End-to-end RAG | Stitch multiple libraries together | One orchestrator with swappable readers/stores/embedders | Shorter path from idea to working RAG |
| Scale and operations | Teams bolt infra on later | Redis, Celery, batching, routing, and caching are first-class | Better cost, reliability, and throughput from day one |
| Extensibility | Hard to mix low-level and high-level APIs | High-level kits plus low-level gateway in the same architecture | Use simple APIs first, drop lower only where needed |

### Platform Architecture

RactoGateway is designed as one composable stack rather than disconnected helper utilities:

| Layer | Primary modules | Responsibilities |
| --- | --- | --- |
| Prompt + guardrails | `RactoPrompt`, `RactoFile` | Role/aim/constraints/tone/output control, anti-hallucination defaults, multimodal message composition |
| Provider abstraction | `openai_developer_kit`, `google_developer_kit`, `anthropic_developer_kit`, `ollama_developer_kit`, `huggingface_developer_kit` | Unified chat/stream/embed APIs across cloud and local providers |
| Tool runtime | `ToolRegistry`, `tool`, runtime adapters | Register Python callables once and execute tool calls through a normalized interface |
| Output safety | `response_model`, strict validation | Parse and validate model output into typed Pydantic objects |
| Retrieval | `RactoRAG`, `PageIndexRAG`, readers/chunkers/embedders/stores | Document ingestion, indexing, retrieval, and grounded answer generation |
| Mail intelligence | `ractogateway.mail` | Multi-connector email sync, grounded search, citations, memory, and V8 DAG helpers |
| Turn-key workflows | `pipelines` package | SQL analyst, list classifier, video processor, and ReAct-style agent pipelines |
| Cost + throughput | `cache`, `routing`, `truncation`, `batch` | Cache hits, auto model routing, context trimming, and bulk provider jobs |
| Ops + scale | `redis`, `celery`, `kafka`, `mcp`, `telemetry` | Distributed cache/memory/rate limits, background workers, event transport, MCP interoperability, observability |

### End-to-End Delivery Pipeline

A typical production flow with RactoGateway looks like this:

1. Define behavior with `RactoPrompt` and optional output schema (`BaseModel`).
2. Select provider at runtime using any developer kit without changing business logic.
3. Execute request with typed config (`ChatConfig`, `EmbeddingConfig`) and optional streaming.
4. Run tools when needed through `ToolRegistry` (uniform across providers).
5. Ground answers with retrieval (`RactoRAG` or `PageIndexRAG`) when your use case depends on private docs.
6. Promote common business tasks to a prebuilt workflow (`SQLAnalystPipeline`, `ListClassifierPipeline`, `VideoProcessorPipeline`, `RactoMailKit`, `AgentPipeline`).
7. Add cost and reliability controls (`ExactMatchCache`, `SemanticCache`, `CostAwareRouter`, `TokenTruncator`, batch APIs).
8. Scale safely with Redis infrastructure, Celery workers, Kafka streams, and MCP-compatible tool ecosystems.

---

## Installation

```bash
# Core package (includes RACTO prompt engine and tool registry)
pip install ractogateway

# With a specific LLM provider
pip install ractogateway[openai]
pip install ractogateway[google]
pip install ractogateway[anthropic]
pip install ractogateway[bedrock]       # Amazon Bedrock (boto3)

# Local model inference (no API key needed)
pip install ractogateway[ollama]        # Ollama local server
pip install ractogateway[huggingface]   # HuggingFace Inference API + TGI / vLLM

# All LLM providers (cloud + local)
pip install ractogateway[all]

# RAG: base readers + NLP processing
pip install ractogateway[rag]

# RAG: everything (all readers, stores, embedders)
pip install ractogateway[rag-all]

# RAG: individual extras
pip install ractogateway[rag-pdf]       # PDF support
pip install ractogateway[rag-word]      # .docx support
pip install ractogateway[rag-excel]     # .xlsx support
pip install ractogateway[rag-image]     # image OCR support
pip install ractogateway[rag-nlp]       # lemmatizer NLP processing

# RAG: vector stores
pip install ractogateway[rag-chroma]    # ChromaDB
pip install ractogateway[rag-faiss]     # FAISS
pip install ractogateway[rag-pinecone]  # Pinecone
pip install ractogateway[rag-qdrant]    # Qdrant
pip install ractogateway[rag-weaviate]  # Weaviate
pip install ractogateway[rag-milvus]    # Milvus
pip install ractogateway[rag-pgvector]  # PostgreSQL pgvector

# RAG: embedding providers
pip install ractogateway[rag-voyage]    # Voyage AI embeddings

# MCP extras
pip install ractogateway[mcp]           # MCP core (stdio server, all clients)
pip install ractogateway[mcp-sse]       # MCP HTTP server (Starlette + Uvicorn)

# Gateway server (0.4.0): ractogateway serve
pip install ractogateway[server]        # OpenAI-compatible HTTP proxy (Starlette + Uvicorn)

# Performance extras
pip install ractogateway[cache]         # tiktoken for precise token counting

# Redis infrastructure (distributed cache, rate limiter, chat memory)
pip install ractogateway[redis]

# Celery task queue (background jobs + retries + parallel fan-out)
pip install ractogateway[celery]

# Development (all providers + testing + linting)
pip install ractogateway[dev]
```

**Requirements:** Python 3.10+, Pydantic 2.0+

---

## 5-Line Quick Start

This is the absolute minimum to get a response from any AI — no configuration needed beyond your API key:

```python
from ractogateway import openai_developer_kit as gpt, RactoPrompt

# 1. Describe what you want the AI to do
prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user's question clearly.",
    constraints=["Be concise."],
    tone="Friendly",
    output_format="text",
)

# 2. Create your AI chat (reads OPENAI_API_KEY from environment automatically)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

# 3. Ask something!
response = kit.chat(gpt.ChatConfig(user_message="What is Python?"))
print(response.content)
# "Python is a beginner-friendly, high-level programming language used for web
#  development, data science, AI, automation, and much more."
```

That's it. Swap `gpt` for `gemini` or `claude` and the exact same code works with Google or Anthropic.

---

## Gateway: Retries, Fallback, Cost, Guardrails and the HTTP Proxy

Pick a model with one string, survive provider outages, see what each call costs, and serve every provider behind one OpenAI-compatible URL. Full guide: [docs/guide/gateway.md](docs/guide/gateway.md).

```python
import ractogateway as rg
from ractogateway import ChatConfig, FallbackKit, GuardedKit, RetryPolicy, SpendBudget
from ractogateway.guardrails import PIIRedactor, PromptInjectionGuard

# One string picks the provider (also groq/, mistral/, deepseek/, xai/, openrouter/, azure/ ...)
response = rg.chat("anthropic/claude-sonnet-5-5", "Explain Python generators.")
print(response.content, response.cost_usd)        # cost_usd: estimated USD, cache discounts included

# Retries on 429 / 5xx / timeouts, then fall back to the next provider
kit = FallbackKit(
    ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5", "google/gemini-2.5-pro"],
    retry=RetryPolicy(max_attempts=3),
)

# Redact PII, block prompt injection, cap spend per user
kit = GuardedKit(kit, guardrails=[PIIRedactor(), PromptInjectionGuard()],
                 budget=SpendBudget(max_usd=5.0))
kit.chat(ChatConfig(user_message="Mail jane@example.com", prompt_caching=True), user_id="alice")
```

```bash
pip install "ractogateway[server,openai,anthropic]"
ractogateway serve --port 8000 --model smart=anthropic/claude-sonnet-5-5,openai/gpt-5.5 --api-key sk-team
ractogateway chat openai/gpt-4o "Summarise this" --stream
```

Any OpenAI SDK can now call `http://localhost:8000/v1` with `model="smart"`. Agents gained [multi-agent handoffs and checkpoint/resume](docs/guide/pipelines/agent.md#multi-agent-handoffs).

---

## RACTO Prompt Engine

The **RACTO** principle structures every prompt into five unambiguous sections so the model always knows exactly what to do — and what NOT to do.

| Letter | Field | Purpose |
| :---: | --- | --- |
| **R** | `role` | Who the model is |
| **A** | `aim` | What it must accomplish |
| **C** | `constraints` | Hard rules it must never violate |
| **T** | `tone` | Communication style |
| **O** | `output_format` | Exact shape of the response |

### Defining a Prompt

```python
from ractogateway import RactoPrompt

prompt = RactoPrompt(
    role="You are a senior Python code reviewer at a Fortune 500 company.",
    aim="Review the given code for bugs, security vulnerabilities, and PEP-8 violations.",
    constraints=[
        "Only report issues you are certain about.",
        "Do not suggest stylistic preferences.",
        "If no issues are found, say so explicitly.",
        "Never fabricate code examples that you cannot verify.",
    ],
    tone="Professional and concise",
    output_format="json",
)
```

### All `RactoPrompt` Fields

| Field | Type | Required | Default | Description |
| --- | --- | :---: | --- | --- |
| `role` | `str` | Yes | — | Who the model is |
| `aim` | `str` | Yes | — | Task objective |
| `constraints` | `list[str]` | Yes | — | Hard rules (min 1 item) |
| `tone` | `str` | Yes | — | Communication style |
| `output_format` | `str \| type[BaseModel]` | Yes | — | `"json"`, `"text"`, `"markdown"`, free-form description, or a Pydantic class |
| `context` | `str \| None` | No | `None` | Domain background injected between AIM and CONSTRAINTS |
| `examples` | `list[dict] \| None` | No | `None` | Few-shot pairs — each dict requires `"input"` and `"output"` keys |
| `anti_hallucination` | `bool` | No | `True` | Append `[GUARDRAILS]` block |

### `RactoPrompt` Methods

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `compile()` | `() -> str` | `str` | Generate the full system prompt string |
| `__str__()` | `() -> str` | `str` | Shortcut for `compile()` |
| `to_messages()` | `(user_message, attachments=None, provider="generic") -> list[dict]` | `list[dict]` | Build a provider-ready message list |

### What `prompt.compile()` Produces

Calling `prompt.compile()` (or just `str(prompt)`) gives you the full system prompt:

```text
[ROLE]
You are a senior Python code reviewer at a Fortune 500 company.

[AIM]
Review the given code for bugs, security vulnerabilities, and PEP-8 violations.

[CONSTRAINTS]
- Only report issues you are certain about.
- Do not suggest stylistic preferences.
- If no issues are found, say so explicitly.
- Never fabricate code examples that you cannot verify.

[TONE]
Professional and concise

[OUTPUT]
Respond ONLY with valid JSON. Do NOT wrap the response in markdown code
fences (```json … ```) or add any commentary before or after the JSON object.

[GUARDRAILS]
- If you are unsure or lack sufficient information, state it explicitly rather than guessing.
- Do NOT fabricate facts, citations, URLs, statistics, or code that you cannot verify.
- Stick strictly to what is asked. Do not add unrequested information.
- If the answer requires assumptions, list each assumption explicitly before proceeding.
```

### Pydantic Model as Output Format

Pass a Pydantic model class as `output_format` and the full JSON Schema is embedded in the compiled prompt automatically:

```python
from pydantic import BaseModel

class CodeReview(BaseModel):
    issues: list[str]
    severity: str   # "low", "medium", "high"
    suggestion: str

prompt = RactoPrompt(
    role="You are a code reviewer.",
    aim="Review the code.",
    constraints=["Only report real issues."],
    tone="Concise",
    output_format=CodeReview,   # ← JSON Schema auto-embedded in prompt
)

print(prompt.compile())
```

Compiled output (OUTPUT section):

```text
[OUTPUT]
Respond ONLY with valid JSON that conforms exactly to the following JSON Schema.
Do NOT wrap the JSON in markdown code fences or add any text before or after it.

JSON Schema:
{
  "type": "object",
  "properties": {
    "issues": {"type": "array", "items": {"type": "string"}},
    "severity": {"type": "string"},
    "suggestion": {"type": "string"}
  },
  "required": ["issues", "severity", "suggestion"]
}
```

### Few-Shot Examples

```python
prompt = RactoPrompt(
    role="You are a sentiment classifier.",
    aim="Classify the sentiment of the user's text.",
    constraints=["Only output: positive, negative, or neutral."],
    tone="Concise",
    output_format="json",
    examples=[
        {"input": "I love this product!", "output": '{"sentiment": "positive"}'},
        {"input": "This is broken and useless.", "output": '{"sentiment": "negative"}'},
        {"input": "It arrived yesterday.", "output": '{"sentiment": "neutral"}'},
    ],
)
```

### `to_messages()` — Ready-to-Send Message List

**Input parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `user_message` | `str` | — | The end-user's query (required) |
| `attachments` | `list[RactoFile] \| None` | `None` | Optional file/image attachments |
| `provider` | `str` | `"generic"` | `"openai"`, `"anthropic"`, `"google"`, or `"generic"` |

**Output:** `list[dict[str, Any]]` — a list of message dicts ready to send to the provider

```python
messages = prompt.to_messages(
    "Review this: def add(a, b): return a + b",
    provider="openai",   # "openai" | "anthropic" | "google" | "generic"
)

# Output:
# [
#   {"role": "system", "content": "<compiled RACTO system prompt>"},
#   {"role": "user",   "content": "Review this: def add(a, b): return a + b"}
# ]
```

### Editing Prompts (new in 0.3.0)

Change a prompt after you create it, for example per user, tenant or feature flag.
Every edit is validated and chainable; a bad edit raises and leaves the prompt unchanged.

```python
prompt.add_constraint("Reply in French.", when=user.locale == "fr")   # conditional
prompt.add_constraint("Be extra careful.", index=0)                   # insert
prompt.drop_constraint(2)                     # list indexing (negatives work)
prompt.drop_constraint("Reply in French.")    # or by text
prompt.replace_constraint(0, "Cite sources.")
prompt.set_role("You are a senior code reviewer.")    # alias: update_role
prompt.append_aim("Also flag security issues.")
prompt.set_output_format(ReviewResult)        # a Pydantic class, or "json" / "markdown"
prompt.update(tone="Terse", context="Repo: payments-service")   # several fields, atomic

per_request = prompt.with_constraint("Max 100 words.")  # copy; original untouched
prompt.lock()                                           # in-place edits now raise PromptLockedError
```

Edge cases handled: duplicates are skipped (`allow_duplicate=True` to force), out-of-range
indices raise `IndexError`, `bool` indices are rejected, the last constraint can't be
dropped, and `update(output=...)` suggests `output_format`. Full reference:
[Prompt Engine guide](docs/guide/prompt_engine.md).

---

## Developer Kits

RactoGateway has **six kits**: four cloud providers and two local-model runtimes. Import them with names you already know, then call `.Chat(...)` to create your AI:

```python
from ractogateway import openai_developer_kit as gpt        # ChatGPT / OpenAI
from ractogateway import google_developer_kit as gemini     # Google Gemini
from ractogateway import anthropic_developer_kit as claude  # Anthropic Claude (API, Bedrock, Vertex, Foundry)
from ractogateway import bedrock_developer_kit as bedrock   # Amazon Bedrock (Nova, Claude, Llama, Mistral, ...)
from ractogateway import ollama_developer_kit as local      # Ollama (local models)
from ractogateway import huggingface_developer_kit as hf    # HuggingFace / TGI / vLLM
```

> **Note:** `and` is a reserved Python keyword in Python, so we use `claude` instead — cleaner anyway!

### Amazon Bedrock

```python
from ractogateway import bedrock_developer_kit as bedrock

kit = bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1")  # AWS credential chain
print(kit.chat(bedrock.ChatConfig(user_message="Explain S3 storage classes")).content)

# Cross-region inference profiles and ARNs work as model IDs
kit = bedrock.Chat(model="us.anthropic.claude-sonnet-4-5-20250929-v1:0")

kit.embed(bedrock.EmbeddingConfig(texts=["hello"]))                         # Titan v2 / Cohere
kit.generate_image(bedrock.ImageGenerationConfig(prompt="A lighthouse"))     # Nova Canvas / Titan / Stability
kit.rerank(bedrock.RerankConfig(query="IAM keys", documents=["...", "..."])) # Cohere / Amazon Rerank
kit.list_models(output_modality="TEXT")                                      # what your account can call
```

Guardrails: `bedrock.Chat(guardrail_config={"guardrailIdentifier": "gr-123", "guardrailVersion": "1"})`.
Prompt caching: `ChatConfig(..., extra={"prompt_caching": True})`.
Claude with Anthropic-native features (effort, adaptive thinking) on Bedrock:
`claude.Chat(platform="bedrock", client_kwargs={"aws_region": "us-east-1"})`.
Full guide: [docs/guide/bedrock.md](docs/guide/bedrock.md).

### Ollama — Run Any Model Locally, Zero API Key

[Ollama](https://ollama.com/) lets you run open-source LLMs (Llama 3, Mistral, Qwen, Gemma, and hundreds more) on your own hardware with a single command. No API key, no data leaving your machine.

```bash
# 1. Install Ollama  (https://ollama.com/download)
# 2. Pull any model
ollama pull llama3.2          # 2 GB — great for everyday tasks
ollama pull mistral           # 4 GB — excellent instruction following
ollama pull qwen2.5:7b        # 4.5 GB — strong multilingual
ollama pull nomic-embed-text  # tiny embeddings model

# 3. Install the Python extra
pip install ractogateway[ollama]
```

```python
from ractogateway import ollama_developer_kit as local, RactoPrompt

prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user clearly.",
    constraints=["Be concise."],
    tone="Friendly",
    output_format="text",
)

# No API key — Ollama runs locally at http://localhost:11434
kit = local.Chat(model="llama3.2", default_prompt=prompt)
response = kit.chat(local.ChatConfig(user_message="Explain transformers in one paragraph."))
print(response.content)

# Streaming works identically
for chunk in kit.stream(local.ChatConfig(user_message="Write a haiku about Python.")):
    print(chunk.delta.text, end="", flush=True)

# Embeddings (requires an embedding-capable model like nomic-embed-text)
embed_kit = local.Chat(model="llama3.2", embedding_model="nomic-embed-text")
resp = embed_kit.embed(local.EmbeddingConfig(texts=["hello world", "goodbye world"]))
print(resp.vectors[0].embedding[:5])
```

**`OllamaDeveloperKit` / `local.Chat` constructor parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"llama3.2"` | Model name from `ollama list` |
| `base_url` | `str` | `"http://localhost:11434"` | Ollama server URL |
| `embedding_model` | `str` | `"nomic-embed-text"` | Default model for `embed()` calls |
| `default_prompt` | `RactoPrompt \| None` | `None` | Auto-used when `ChatConfig.prompt` is `None` |

**Embedded Server Management (`OllamaServerManager`):**

Run Ollama on a custom port — or spin it up/down programmatically — without
ever touching the terminal:

```python
with local.OllamaServerManager(port=11500) as srv:
    # srv.base_url == "http://127.0.0.1:11500"
    kit = local.Chat(model="llama3.2", base_url=srv.base_url)
    print(kit.chat(local.ChatConfig(user_message="Hello!")).content)
# server is stopped automatically
```

**Vision Models:**

```python
from ractogateway.prompts.engine import RactoFile

img = RactoFile.from_path("/tmp/photo.jpg")
kit = local.Chat(model="llava", default_prompt=prompt)   # ollama pull llava
response = kit.chat(
    local.ChatConfig(user_message="What's in this image?", attachments=[img])
)
```

---

### HuggingFace — Cloud Inference API + Local TGI / vLLM

The HuggingFace kit works with three deployment modes:

1. **HuggingFace Inference API** — free/paid cloud inference (set `HF_TOKEN`)
2. **Local TGI** — [Text Generation Inference](https://github.com/huggingface/text-generation-inference) docker server
3. **Local vLLM / Llama.cpp** — any OpenAI-compatible server

```bash
pip install ractogateway[huggingface]
```

**Cloud inference (HF Inference API):**

```python
import os
from ractogateway import huggingface_developer_kit as hf, RactoPrompt

os.environ["HF_TOKEN"] = "hf_..."   # or set in .env

prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user clearly.",
    constraints=["Be concise."],
    tone="Friendly",
    output_format="text",
)

kit = hf.Chat(
    model="meta-llama/Llama-3.2-3B-Instruct",
    default_prompt=prompt,
)
response = kit.chat(hf.ChatConfig(user_message="What is attention in transformers?"))
print(response.content)
```

**Local TGI server (no API key needed):**

```bash
# Pull and run TGI
docker run --rm -p 8080:80 \
  ghcr.io/huggingface/text-generation-inference \
  --model-id meta-llama/Llama-3.2-3B-Instruct
```

```python
# Point base_url at your local TGI server
kit = hf.Chat(
    model="tgi",
    base_url="http://localhost:8080",
    default_prompt=prompt,
)
```

**Streaming, async, and embeddings work identically to every other kit:**

```python
# Streaming
for chunk in kit.stream(hf.ChatConfig(user_message="Tell me a joke.")):
    print(chunk.delta.text, end="", flush=True)

# Embeddings via feature_extraction
embed_kit = hf.Chat(
    model="meta-llama/Llama-3.2-3B-Instruct",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
)
resp = embed_kit.embed(hf.EmbeddingConfig(texts=["hello world"]))
print(resp.vectors[0].embedding[:5])
```

**`HuggingFaceDeveloperKit` / `hf.Chat` constructor parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"meta-llama/Llama-3.2-3B-Instruct"` | HF model repo ID or local-server label |
| `api_key` | `str \| None` | `None` | Falls back to `HF_TOKEN` or `HUGGINGFACE_TOKEN` env vars |
| `base_url` | `str \| None` | `None` | Local TGI / vLLM / Llama.cpp server URL |
| `embedding_model` | `str` | `"sentence-transformers/all-MiniLM-L6-v2"` | Default model for `embed()` calls |
| `default_prompt` | `RactoPrompt \| None` | `None` | Auto-used when `ChatConfig.prompt` is `None` |

---

### Creating a Chat

Every kit exposes a `Chat` class — short, readable, and always works the same way:

```python
# Just pick your provider and model — that's it!
kit = gpt.Chat(model="gpt-4o")
kit = gemini.Chat(model="gemini-2.0-flash")
kit = claude.Chat(model="claude-sonnet-4-6")
kit = local.Chat(model="llama3.2")           # Ollama — no API key
kit = hf.Chat(model="meta-llama/Llama-3.2-3B-Instruct")  # HuggingFace
```

The API key is read automatically from your environment variable (`OPENAI_API_KEY`, `GEMINI_API_KEY`, or `ANTHROPIC_API_KEY`). No extra setup needed.

**Full constructor options (all optional except `model`):**

```python
# OpenAI / ChatGPT
kit = gpt.Chat(
    model="gpt-4o",                            # which model to use
    api_key="sk-...",                          # skip if OPENAI_API_KEY is set
    base_url="https://custom-proxy.com/v1",    # optional: Azure or custom proxy
    embedding_model="text-embedding-3-small",  # for embed() calls
    default_prompt=prompt,                     # auto-used in every chat if set
)

# Google Gemini
kit = gemini.Chat(
    model="gemini-2.0-flash",                  # which model to use
    api_key="AIza...",                         # skip if GEMINI_API_KEY is set
    embedding_model="gemini-embedding-2",      # for embed() calls
    default_prompt=prompt,                     # auto-used in every chat if set
)

# Anthropic Claude
kit = claude.Chat(
    model="claude-sonnet-4-6",                 # which model to use
    api_key="sk-ant-...",                      # skip if ANTHROPIC_API_KEY is set
    default_prompt=prompt,                     # auto-used in every chat if set
)
```

**`OpenAIDeveloperKit` / `gpt.Chat` constructor parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"gpt-4o"` | Chat model identifier |
| `api_key` | `str \| None` | `None` | Falls back to `OPENAI_API_KEY` env var |
| `base_url` | `str \| None` | `None` | Azure OpenAI or proxy base URL |
| `embedding_model` | `str` | `"text-embedding-3-small"` | Default model for `embed()` calls |
| `default_prompt` | `RactoPrompt \| None` | `None` | Auto-used when `ChatConfig.prompt` is `None` |
| `retry` | `RetryPolicy \| None` | `None` | Retry 429 / 5xx / timeouts with backoff (0.4.0; every kit) |

Every kit also accepts `exact_cache`, `semantic_cache`, `router`, `truncator`,
`tracer`, `metrics` and `retry`. To pick a kit from a string instead, use
`ractogateway.get_kit("provider/model")`; see
[Gateway](#gateway-retries-fallback-cost-guardrails-and-the-http-proxy).

**`GoogleDeveloperKit` / `gemini.Chat` constructor parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"gemini-2.0-flash"` | Chat model identifier |
| `api_key` | `str \| None` | `None` | Falls back to `GEMINI_API_KEY` env var |
| `embedding_model` | `str` | `"gemini-embedding-2"` | Default model for `embed()` calls |
| `default_prompt` | `RactoPrompt \| None` | `None` | Auto-used when `ChatConfig.prompt` is `None` |

**`AnthropicDeveloperKit` / `claude.Chat` constructor parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | — | Chat model identifier (required) |
| `api_key` | `str \| None` | `None` | Falls back to `ANTHROPIC_API_KEY` env var |
| `default_prompt` | `RactoPrompt \| None` | `None` | Auto-used when `ChatConfig.prompt` is `None` |

### Method Reference

| Method | `gpt` | `gemini` | `claude` | `local` | `hf` | Input | Output |
| --- | :---: | :---: | :---: | :---: | :---: | --- | --- |
| `chat(config)` | Yes | Yes | Yes | Yes | Yes | `ChatConfig` | `LLMResponse` |
| `achat(config)` | Yes | Yes | Yes | Yes | Yes | `ChatConfig` | `LLMResponse` |
| `stream(config)` | Yes | Yes | Yes | Yes | Yes | `ChatConfig` | `Iterator[StreamChunk]` |
| `astream(config)` | Yes | Yes | Yes | Yes | Yes | `ChatConfig` | `AsyncIterator[StreamChunk]` |
| `embed(config)` | Yes | Yes | — | Yes | Yes | `EmbeddingConfig` | `EmbeddingResponse` |
| `aembed(config)` | Yes | Yes | — | Yes | Yes | `EmbeddingConfig` | `EmbeddingResponse` |

> Anthropic does not offer a native embedding API. Use the OpenAI, Google, Ollama, or
> HuggingFace kit for embeddings.
>
> Ollama embeddings require a dedicated embedding model (e.g. `nomic-embed-text`). Pull
> it first: `ollama pull nomic-embed-text`.

---

### `ChatConfig` — Input Model

The single input object for `chat()`, `achat()`, `stream()`, and `astream()`.

```python
config = gpt.ChatConfig(
    user_message="Explain monads in simple terms.",   # required
    prompt=prompt,                                     # optional — overrides kit default
    temperature=0.3,                                   # 0.0–2.0, default 0.0
    max_tokens=2048,                                   # default 4096
    tools=my_tool_registry,                            # optional ToolRegistry
    response_model=MyPydanticModel,                    # optional output validation
    history=[                                          # optional multi-turn context
        gpt.Message(role=gpt.MessageRole.USER, content="What is FP?"),
        gpt.Message(role=gpt.MessageRole.ASSISTANT, content="Functional programming is..."),
    ],
    extra={"top_p": 0.9, "seed": 42},                 # provider-specific pass-through
)
```

**`ChatConfig` field reference:**

| Field | Type | Required | Default | Description |
| --- | --- | :---: | --- | --- |
| `user_message` | `str` | Yes | — | End-user's query (min 1 character) |
| `prompt` | `RactoPrompt \| None` | No | `None` | Overrides the kit's `default_prompt` for this call |
| `temperature` | `float` | No | `0.0` | Sampling temperature (0.0–2.0) |
| `max_tokens` | `int` | No | `4096` | Maximum tokens in the completion (>0) |
| `tools` | `ToolRegistry \| None` | No | `None` | Tool registry for function/tool calling |
| `response_model` | `type[BaseModel] \| None` | No | `None` | Validate JSON output against this Pydantic model |
| `history` | `list[Message]` | No | `[]` | Prior conversation turns for multi-turn chat |
| `prompt_caching` | `bool` | No | `False` | Provider prompt caching: Anthropic / Bedrock breakpoints; OpenAI / Gemini automatic (0.4.0) |
| `extra` | `dict[str, Any]` | No | `{}` | Provider-specific pass-through kwargs (e.g. `top_p`, `seed`, `stop`) |

> **Note:** Either `ChatConfig.prompt` or the kit's `default_prompt` must be set — at least one is required.

---

### `Message` and `MessageRole`

Used to build conversation history for multi-turn chat.

```python
from ractogateway import openai_developer_kit as gpt

msg = gpt.Message(role=gpt.MessageRole.USER, content="What is Python?")
```

**`Message` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `role` | `MessageRole` | `SYSTEM`, `USER`, or `ASSISTANT` |
| `content` | `str` | The message text |

**`MessageRole` enum values:**

| Value | String | Description |
| --- | --- | --- |
| `MessageRole.SYSTEM` | `"system"` | System instruction |
| `MessageRole.USER` | `"user"` | Human turn |
| `MessageRole.ASSISTANT` | `"assistant"` | Model turn |

---

### `LLMResponse` — Chat Output

Returned by `chat()` and `achat()`. Same shape for all three providers.

```python
response = kit.chat(gpt.ChatConfig(user_message="What is 2 + 2?"))

response.content        # "4"  — cleaned text (markdown fences auto-stripped)
response.parsed         # None  (not JSON) or dict/list if JSON
response.tool_calls     # []   — list[ToolCallResult]
response.finish_reason  # FinishReason.STOP
response.usage          # {"prompt_tokens": 42, "completion_tokens": 5, "total_tokens": 47}
response.raw            # the unmodified provider response object (escape hatch)
```

**Full output example — JSON response:**

```python
prompt = RactoPrompt(
    role="You are a data extractor.",
    aim="Extract the person's name and age from the text.",
    constraints=["Return only JSON."],
    tone="Concise",
    output_format="json",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)
response = kit.chat(gpt.ChatConfig(user_message="My name is Alice and I am 30 years old."))

print(response.content)
# '{"name": "Alice", "age": 30}'

print(response.parsed)
# {"name": "Alice", "age": 30}   ← auto-parsed Python dict, no json.loads() needed

print(response.finish_reason)
# FinishReason.STOP

print(response.usage)
# {"prompt_tokens": 78, "completion_tokens": 12, "total_tokens": 90}
```

**`LLMResponse` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `content` | `str \| None` | Cleaned text (markdown fences stripped) |
| `parsed` | `dict \| list \| None` | Auto-parsed JSON — `None` when response is not JSON |
| `tool_calls` | `list[ToolCallResult]` | Tool calls requested by the model |
| `finish_reason` | `FinishReason` | `STOP`, `TOOL_CALL`, `LENGTH`, `CONTENT_FILTER`, `ERROR` |
| `usage` | `dict[str, int]` | `prompt_tokens` (all input, cached included), `completion_tokens`, `total_tokens`; plus `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens` when reported |
| `cost_usd` | `float \| None` | Estimated USD cost, prompt-cache discounts included; `None` for unknown models (0.4.0) |
| `model` | `str \| None` | Model that produced the response (0.4.0) |
| `thinking` | `str \| None` | Native reasoning text, where the provider exposes it |
| `raw` | `Any` | The unmodified provider response (escape hatch for advanced use) |

**`FinishReason` enum values:**

| Value | String | When set |
| --- | --- | --- |
| `FinishReason.STOP` | `"stop"` | Normal completion |
| `FinishReason.TOOL_CALL` | `"tool_call"` | Model requested a function/tool call |
| `FinishReason.LENGTH` | `"length"` | Hit `max_tokens` limit |
| `FinishReason.CONTENT_FILTER` | `"content_filter"` | Filtered by safety system |
| `FinishReason.ERROR` | `"error"` | Internal error |

---

## Streaming

`stream()` and `astream()` yield `StreamChunk` objects — one per streaming event.

```python
from ractogateway import openai_developer_kit as gpt, RactoPrompt

prompt = RactoPrompt(
    role="You are a Python teacher.",
    aim="Explain the concept clearly.",
    constraints=["Use simple language.", "Give a short code example."],
    tone="Friendly",
    output_format="text",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

for chunk in kit.stream(gpt.ChatConfig(user_message="Explain Python generators")):
    print(chunk.delta.text, end="", flush=True)   # incremental text
    if chunk.is_final:
        print()
        print(f"Finish reason : {chunk.finish_reason}")
        print(f"Tokens used   : {chunk.usage}")
        print(f"Full response : {chunk.accumulated_text[:80]}...")
```

**Example output:**

```text
A generator in Python is a special function that yields values one at a time,
allowing you to iterate over a sequence without loading everything into memory.

def count_up(n):
    for i in range(n):
        yield i

for num in count_up(5):
    print(num)  # 0, 1, 2, 3, 4

Finish reason : FinishReason.STOP
Tokens used   : {"prompt_tokens": 55, "completion_tokens": 120, "total_tokens": 175}
Full response : A generator in Python is a special function that yields values one at a time...
```

### `StreamChunk` Field Reference

| Field | Type | Description |
| --- | --- | --- |
| `delta` | `StreamDelta` | Incremental content in this chunk |
| `accumulated_text` | `str` | Full text accumulated from all chunks so far |
| `is_final` | `bool` | `True` only on the very last chunk |
| `finish_reason` | `FinishReason \| None` | Set only on the final chunk |
| `tool_calls` | `list[ToolCallResult]` | Populated on the final chunk only (if tool calls occurred) |
| `usage` | `dict[str, int]` | Token usage — populated on the final chunk only |
| `raw` | `Any` | Raw provider streaming event |

### `StreamDelta` Field Reference

| Field | Type | Description |
| --- | --- | --- |
| `text` | `str` | Incremental text added in this chunk (empty string when no text) |
| `tool_call_id` | `str \| None` | Call ID of the tool call being streamed |
| `tool_call_name` | `str \| None` | Name of the tool being called |
| `tool_call_args_fragment` | `str \| None` | Partial JSON argument fragment |

---

## Async Support

Every method has a matching async variant.

```python
import asyncio
from ractogateway import openai_developer_kit as gpt, RactoPrompt

prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user's question.",
    constraints=["Be concise."],
    tone="Friendly",
    output_format="text",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

async def main():
    # Async chat — returns LLMResponse
    response = await kit.achat(gpt.ChatConfig(user_message="What is SOLID?"))
    print(response.content)
    # "SOLID is a set of five object-oriented design principles: Single Responsibility,
    #  Open/Closed, Liskov Substitution, Interface Segregation, and Dependency Inversion."

    # Async streaming — yields StreamChunk
    async for chunk in kit.astream(gpt.ChatConfig(user_message="Explain SOLID briefly")):
        print(chunk.delta.text, end="", flush=True)
        if chunk.is_final:
            print(f"\nDone. Tokens: {chunk.usage}")

asyncio.run(main())
```

---

## Embeddings

### `EmbeddingConfig` — Input

```python
config = gpt.EmbeddingConfig(
    texts=["Hello world", "Goodbye world"],   # required — list of strings (min 1)
    model="text-embedding-3-large",            # optional (overrides kit default)
    dimensions=512,                            # optional — for models that support truncation
)
```

**`EmbeddingConfig` field reference:**

| Field | Type | Required | Default | Description |
| --- | --- | :---: | --- | --- |
| `texts` | `list[str]` | Yes | — | List of strings to embed (minimum 1) |
| `model` | `str \| None` | No | `None` | Override kit default embedding model |
| `dimensions` | `int \| None` | No | `None` | Output dimensionality (for supported models) |
| `extra` | `dict[str, Any]` | No | `{}` | Provider-specific pass-through kwargs |

### `EmbeddingResponse` — Output

```python
from ractogateway import openai_developer_kit as gpt

kit = gpt.Chat(model="gpt-4o", embedding_model="text-embedding-3-small")

response = kit.embed(gpt.EmbeddingConfig(texts=["cat", "dog", "automobile"]))

print(response.model)
# "text-embedding-3-small"

print(response.usage)
# {"prompt_tokens": 3, "total_tokens": 3}

print(len(response.vectors))
# 3

for v in response.vectors:
    print(f"[{v.index}] '{v.text}' → vector dim={len(v.embedding)}, first5={v.embedding[:5]}")
# [0] 'cat'        → vector dim=1536, first5=[0.023, -0.015, 0.041, ...]
# [1] 'dog'        → vector dim=1536, first5=[0.019, -0.012, 0.038, ...]
# [2] 'automobile' → vector dim=1536, first5=[-0.003, 0.027, -0.011, ...]
```

**`EmbeddingResponse` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `vectors` | `list[EmbeddingVector]` | One embedding per input text, in order |
| `model` | `str` | The model used for embedding |
| `usage` | `dict[str, int]` | `prompt_tokens`, `total_tokens` |
| `raw` | `Any` | Unmodified provider response |

**`EmbeddingVector` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `index` | `int` | 0-based position in the input `texts` list |
| `text` | `str` | The original input text |
| `embedding` | `list[float]` | The dense float vector |

---

## Tool Calling

Define tools as plain Python functions — never write nested JSON dicts by hand. RactoGateway translates them into the correct format for each provider.

### Register Tools with `@registry.register`

```python
from ractogateway import ToolRegistry

registry = ToolRegistry()

@registry.register
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather for a city.

    :param city: The city name
    :param unit: Temperature unit — celsius or fahrenheit
    """
    # Your real implementation here
    return f"Weather in {city}: 22°{unit[0].upper()}, partly cloudy"

@registry.register
def search_web(query: str, max_results: int = 3) -> list[str]:
    """Search the web for information.

    :param query: The search query
    :param max_results: Maximum number of results to return
    """
    return [f"Result {i}: ..." for i in range(1, max_results + 1)]
```

### Register Tools with the Standalone `@tool` Decorator

```python
from ractogateway import tool, ToolRegistry

@tool
def calculate_mortgage(
    principal: float,
    annual_rate: float,
    years: int,
) -> float:
    """Calculate monthly mortgage payment.

    :param principal: Loan amount in dollars
    :param annual_rate: Annual interest rate as a decimal (e.g., 0.05 for 5%)
    :param years: Loan term in years
    """
    monthly_rate = annual_rate / 12
    n = years * 12
    return principal * monthly_rate * (1 + monthly_rate) ** n / ((1 + monthly_rate) ** n - 1)

# Then add the decorated function to a registry
registry = ToolRegistry()
registry.register(calculate_mortgage)
```

### Register Pydantic Models as Tools

```python
from pydantic import BaseModel, Field

class SearchQuery(BaseModel):
    """Search the knowledge base for relevant documents."""
    query: str = Field(description="The search query string")
    max_results: int = Field(default=5, description="Maximum results to return")
    category: str = Field(default="all", description="Filter by category")

registry.register(SearchQuery)
```

### Use Tools with Any Kit

```python
config = gpt.ChatConfig(
    user_message="What's the weather in Tokyo and in Paris?",
    tools=registry,
)
response = kit.chat(config)

print(response.finish_reason)
# FinishReason.TOOL_CALL

for tc in response.tool_calls:
    print(f"Tool   : {tc.name}")
    print(f"Args   : {tc.arguments}")
    print(f"Call ID: {tc.id}")
    print()

# Tool   : get_weather
# Args   : {"city": "Tokyo", "unit": "celsius"}
# Call ID: call_abc123
#
# Tool   : get_weather
# Args   : {"city": "Paris", "unit": "celsius"}
# Call ID: call_def456

# Execute the tool and get the result
fn = registry.get_callable("get_weather")
result = fn(**response.tool_calls[0].arguments)
print(result)
# "Weather in Tokyo: 22°C, partly cloudy"
```

### `ToolRegistry` Method Reference

| Method / Property | Signature | Returns | Description |
| --- | --- | --- | --- |
| `register` | `(fn_or_model, name=None, description=None)` | `None` | Register a callable or Pydantic model as a tool |
| `schemas` | (property) | `list[ToolSchema]` | All registered tool schemas |
| `get_schema` | `(name: str)` | `ToolSchema \| None` | Look up a tool schema by name |
| `get_callable` | `(name: str)` | `Callable \| None` | Retrieve the original registered function |
| `__len__` | `len(registry)` | `int` | Total number of registered tools |
| `__contains__` | `name in registry` | `bool` | Check whether a tool name is registered |

### `ToolCallResult` Field Reference

| Field | Type | Description |
| --- | --- | --- |
| `id` | `str` | Provider-assigned call ID |
| `name` | `str` | Function name |
| `arguments` | `dict[str, Any]` | Parsed argument dict (ready to `**unpack`) |

### `ToolSchema` — Internal Schema Representation

| Field | Type | Description |
| --- | --- | --- |
| `name` | `str` | Tool name |
| `description` | `str` | Tool description |
| `parameters` | `list[ParamSchema]` | List of parameter descriptors |

**`ToolSchema` methods:**

| Method | Returns | Description |
| --- | --- | --- |
| `to_json_schema()` | `dict[str, Any]` | Produce OpenAI-compatible JSON Schema for the parameters |

---

## Validated Response Models

Force the LLM output into a specific Pydantic shape. If the model doesn't produce valid JSON matching your model, you get a clear validation error — not silent garbage.

```python
from pydantic import BaseModel
from ractogateway import openai_developer_kit as gpt, RactoPrompt

class SentimentResult(BaseModel):
    sentiment: str    # "positive", "negative", "neutral"
    confidence: float # 0.0 to 1.0
    reasoning: str    # short explanation

prompt = RactoPrompt(
    role="You are a sentiment analysis model.",
    aim="Classify the sentiment of the given text.",
    constraints=["Only classify as positive, negative, or neutral.", "Confidence must be between 0.0 and 1.0."],
    tone="Precise",
    output_format=SentimentResult,
)

kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

config = gpt.ChatConfig(
    user_message="Analyze sentiment: 'This product is absolutely amazing!'",
    response_model=SentimentResult,
)
response = kit.chat(config)

print(response.content)
# '{"sentiment": "positive", "confidence": 0.97, "reasoning": "Strong positive adjective 'amazing' with intensifier 'absolutely'."}'

print(response.parsed)
# {"sentiment": "positive", "confidence": 0.97, "reasoning": "Strong positive..."}

# Access as validated Pydantic object
result = SentimentResult(**response.parsed)
print(result.sentiment)    # "positive"
print(result.confidence)   # 0.97
print(result.reasoning)    # "Strong positive adjective 'amazing' with intensifier 'absolutely'."
```

---

## Multi-turn Conversations

Pass `history` to maintain context across turns.

```python
from ractogateway import openai_developer_kit as gpt, RactoPrompt

prompt = RactoPrompt(
    role="You are a helpful coding assistant.",
    aim="Help the user write and debug Python code.",
    constraints=["Always provide runnable code examples.", "Explain errors clearly."],
    tone="Friendly and educational",
    output_format="text",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

# Turn 1
r1 = kit.chat(gpt.ChatConfig(user_message="Write a function to reverse a string in Python."))
print(r1.content)
# "def reverse_string(s: str) -> str:\n    return s[::-1]"

# Turn 2 — pass history so the model remembers turn 1
r2 = kit.chat(gpt.ChatConfig(
    user_message="Now make it handle None input gracefully.",
    history=[
        gpt.Message(role=gpt.MessageRole.USER, content="Write a function to reverse a string in Python."),
        gpt.Message(role=gpt.MessageRole.ASSISTANT, content=r1.content),
    ],
))
print(r2.content)
# "def reverse_string(s: str | None) -> str | None:\n    if s is None:\n        return None\n    return s[::-1]"
```

---

## Chain of Thoughts

Set `chain_of_thought=True` on any `ChatConfig` to make the model reason step by step before answering. A chain-of-thought constraint is appended to the compiled system prompt automatically — no adapter changes, works identically across all five kits.

```python
from ractogateway import openai_developer_kit as gpt, RactoPrompt

prompt = RactoPrompt(
    role="You are a maths tutor.",
    aim="Solve the problem the student gives you.",
    constraints=["Show every calculation step.", "Use plain English."],
    tone="Patient and encouraging",
    output_format="text",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

# Without CoT — model may jump straight to the answer
r = kit.chat(gpt.ChatConfig(user_message="What is 17 × 23?"))

# With CoT — model reasons aloud before concluding
r = kit.chat(gpt.ChatConfig(
    user_message="What is 17 × 23?",
    chain_of_thought=True,
))
print(r.content)
# "Step 1: Break 17 × 23 into (17 × 20) + (17 × 3).
#  Step 2: 17 × 20 = 340.
#  Step 3: 17 × 3 = 51.
#  Step 4: 340 + 51 = 391.
#  Answer: 391."
```

Works the same way with every kit — swap `gpt` for `claude`, `gemini`, `local` (Ollama), or `hf` (HuggingFace):

```python
from ractogateway import anthropic_developer_kit as claude

kit = claude.Chat(model="claude-opus-4-6", default_prompt=prompt)
r = kit.chat(claude.ChatConfig(
    user_message="Explain why the sky is blue.",
    chain_of_thought=True,
    temperature=0.3,   # higher temperature gives richer reasoning traces
))
```

**`chain_of_thought` appended constraint:**

> *"Before answering, reason through the problem step by step. State each reasoning step clearly and explicitly, then conclude with your final answer."*

This constraint is added **last** in the `[CONSTRAINTS]` section so it never overrides caller-defined rules. The original `RactoPrompt` is never mutated — a copy is created per call.

**`ChatConfig` fields relevant to CoT:**

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `chain_of_thought` | `bool` | `False` | Inject step-by-step reasoning instruction into system prompt |
| `temperature` | `float` | `0.0` | Raise to `0.3–0.7` for more expressive reasoning traces |
| `max_tokens` | `int` | `4096` | Increase if CoT produces long intermediate steps |

---

## Multimodal Attachments

`RactoFile` lets you attach images, PDFs, plain-text files, and any binary file to a prompt. Use `prompt.to_messages()` to build provider-ready message lists that include the attachments in the correct format for each provider.

### Creating a `RactoFile`

```python
from ractogateway.prompts.engine import RactoFile

# From a file path — MIME type is auto-detected
img  = RactoFile.from_path("/path/to/photo.jpg")      # image/jpeg
doc  = RactoFile.from_path("/path/to/report.pdf")     # application/pdf
txt  = RactoFile.from_path("/path/to/notes.txt")      # text/plain

# From raw bytes — supply MIME type explicitly
with open("chart.png", "rb") as fh:
    chart = RactoFile.from_bytes(fh.read(), "image/png", name="chart.png")

# From a URL response
import requests
resp = requests.get("https://example.com/diagram.png")
diagram = RactoFile.from_bytes(resp.content, "image/png", name="diagram.png")
```

**`RactoFile` constructor methods:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `from_path` | `(path: str \| Path) -> RactoFile` | `RactoFile` | Load from file path; MIME auto-detected |
| `from_bytes` | `(data: bytes, mime_type: str, name: str) -> RactoFile` | `RactoFile` | Create from raw bytes |

**`RactoFile` property reference:**

| Member | Type | Description |
| --- | --- | --- |
| `data` | `bytes` | Raw file content |
| `mime_type` | `str` | MIME type, e.g. `"image/png"` |
| `name` | `str` | Filename hint |
| `base64_data` | `str` | Base-64 encoded file content |
| `is_image` | `bool` | `True` for JPEG, PNG, GIF, WebP |
| `is_pdf` | `bool` | `True` for `application/pdf` |
| `is_text` | `bool` | `True` for any `text/*` MIME |

### Building Multimodal Message Lists

Use `prompt.to_messages()` with the `attachments` parameter to build a multimodal message list, then pass it directly to the provider or low-level adapter:

```python
from ractogateway import RactoPrompt, Gateway
from ractogateway.adapters.openai_kit import OpenAILLMKit
from ractogateway.prompts.engine import RactoFile

prompt = RactoPrompt(
    role="You are a data analyst specialising in chart interpretation.",
    aim="Describe what the attached chart shows and extract the key insights.",
    constraints=[
        "Only describe what is visible in the image.",
        "Never invent data points not shown in the chart.",
    ],
    tone="Clear and concise",
    output_format="text",
)

# Build multimodal messages using to_messages()
attachment = RactoFile.from_path("sales_q4.png")
messages = prompt.to_messages(
    "What does this chart show?",
    attachments=[attachment],
    provider="openai",
)

# messages is now a list ready to send directly to the OpenAI API
# [
#   {"role": "system", "content": "<compiled RACTO prompt>"},
#   {"role": "user", "content": [
#       {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
#       {"type": "text", "text": "What does this chart show?"}
#   ]}
# ]
```

### Provider Content-Block Translation

Each provider receives a different content-block format — `to_messages()` handles it transparently.

**OpenAI (`provider="openai"`)** — images become `image_url` blocks with inline data URIs:

```python
[
    {"role": "system", "content": "<compiled RACTO system prompt>"},
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQSkZJRgAB..."}
            },
            {"type": "text", "text": "Describe the image."}
        ]
    }
]
```

**Anthropic (`provider="anthropic"`)** — images become `image` blocks, PDFs become `document` blocks:

```python
[
    {"role": "system", "content": "<compiled RACTO system prompt>"},
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQSkZJRgAB..."}
            },
            {"type": "text", "text": "Describe the image."}
        ]
    }
]
```

**Google Gemini (`provider="google"`)** — files become `inline_data` parts:

```python
[
    {"role": "system", "content": "<compiled RACTO system prompt>"},
    {
        "role": "user",
        "content": [
            {"inline_data": {"mime_type": "image/jpeg", "data": "/9j/4AAQSkZJRgAB..."}},
            {"text": "Describe the image."}
        ]
    }
]
```

### Supported File Types

| File type | MIME type | OpenAI | Anthropic | Google |
| --- | --- | :---: | :---: | :---: |
| JPEG | `image/jpeg` | `image_url` | `image` block | `inline_data` |
| PNG | `image/png` | `image_url` | `image` block | `inline_data` |
| GIF | `image/gif` | `image_url` | `image` block | `inline_data` |
| WebP | `image/webp` | `image_url` | `image` block | `inline_data` |
| PDF | `application/pdf` | `image_url` (data URI) | `document` block | `inline_data` |
| Plain text | `text/plain` | `text` block | `text` block | `text` part |
| Any other | `*/*` | `image_url` (data URI) | labelled `text` block | `inline_data` |

---

## Low-Level Gateway

`Gateway` is a thin wrapper around any `BaseLLMAdapter`. Use it when you need direct access to prompt + adapter without the `ChatConfig` convenience layer — for example, when you want fine-grained control over individual calls.

### Creating and Using a Gateway

```python
from ractogateway import RactoPrompt, Gateway, ToolRegistry
from ractogateway.adapters.openai_kit import OpenAILLMKit

adapter = OpenAILLMKit(model="gpt-4o", api_key="sk-...")
prompt = RactoPrompt(
    role="You are a code reviewer.",
    aim="Identify bugs in the given code.",
    constraints=["Report only real bugs.", "If no bugs, say so."],
    tone="Concise",
    output_format="json",
)

gw = Gateway(adapter=adapter, default_prompt=prompt)

# Sync execution
response = gw.run(user_message="Review: def div(a, b): return a / b")
print(response.parsed)
# {"bugs": ["ZeroDivisionError if b is 0"], "severity": "high"}

# Async execution
import asyncio
async def main():
    response = await gw.arun(user_message="Review: x = 1; del x; print(x)")
    print(response.parsed)

asyncio.run(main())
```

**`Gateway` constructor parameters:**

| Parameter | Type | Required | Default | Description |
| --- | --- | :---: | --- | --- |
| `adapter` | `BaseLLMAdapter` | Yes | — | A concrete adapter (`OpenAILLMKit`, `GoogleLLMKit`, `AnthropicLLMKit`) |
| `tools` | `ToolRegistry \| None` | No | `None` | Default tool registry for all calls |
| `default_prompt` | `RactoPrompt \| None` | No | `None` | Fallback prompt when `run()` is called without one |

**`Gateway.run()` and `Gateway.arun()` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `prompt` | `RactoPrompt \| None` | `None` | Override `default_prompt` for this call |
| `user_message` | `str` | `""` | The end-user's query |
| `tools` | `ToolRegistry \| None` | `None` | Override gateway-level tool registry |
| `temperature` | `float` | `0.0` | Sampling temperature |
| `max_tokens` | `int` | `4096` | Maximum response tokens |
| `response_model` | `type[BaseModel] \| None` | `None` | Validate JSON output against this Pydantic model |
| `**kwargs` | `Any` | — | Passed through to the adapter |

**Returns:** `LLMResponse`

---

## Switching Providers

Same `ChatConfig`, different kit. Zero code changes to your prompt or config.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway import google_developer_kit as gemini
from ractogateway import anthropic_developer_kit as claude
from ractogateway import RactoPrompt

prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user's question accurately.",
    constraints=["Be concise.", "Cite sources when possible."],
    tone="Friendly and professional",
    output_format="text",
)

config = gpt.ChatConfig(user_message="What is quantum computing?")

# OpenAI — use "gpt" alias
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)
print(kit.chat(config).content)
# "Quantum computing uses quantum bits (qubits) that can exist in superposition,
#  enabling calculations that classical computers cannot do efficiently..."

# Google Gemini — swap to "gemini" alias, everything else stays the same!
kit = gemini.Chat(model="gemini-2.0-flash", default_prompt=prompt)
print(kit.chat(config).content)
# "Quantum computing harnesses the principles of quantum mechanics..."

# Anthropic Claude — swap to "claude" alias, that's it!
kit = claude.Chat(model="claude-sonnet-4-6", default_prompt=prompt)
print(kit.chat(config).content)
# "Quantum computing is a type of computation that leverages quantum phenomena..."
```

---

## Fine-Tuning

RactoGateway includes a production-grade fine-tuning pipeline that works with OpenAI, Google Gemini, and Anthropic using a single, unified dataset API.

```python
from ractogateway import (
    RactoDataset,
    RactoTrainingExample,
    RactoTrainingMessage,
    OpenAIFineTuner,
    GeminiFineTuner,
    AnthropicFineTuner,
)
```

### Core Classes

| Class | Role |
| --- | --- |
| `RactoTrainingMessage` | One conversation turn — role + text + optional `RactoFile` attachments |
| `RactoTrainingExample` | One full training record (a conversation) — list of `RactoTrainingMessage` |
| `RactoDataset` | Collection of examples with validation, split, shuffle, and JSONL export |
| `OpenAIFineTuner` | Upload → create job → poll on OpenAI |
| `GeminiFineTuner` | Create tuning job → poll on Google AI |
| `AnthropicFineTuner` | Upload → create job → poll on Anthropic |

### `RactoTrainingMessage` Field Reference

| Field | Type | Required | Description |
| --- | --- | :---: | --- |
| `role` | `str` | Yes | `"system"`, `"user"`, or `"assistant"` |
| `content` | `str` | Yes | Text content of the message |
| `attachments` | `list[RactoFile]` | No | Optional multimodal file attachments |

**`RactoTrainingMessage` serialization methods:**

| Method | Returns | Description |
| --- | --- | --- |
| `to_openai()` | `dict` | Serialize to OpenAI message format |
| `to_anthropic()` | `dict` | Serialize to Anthropic message format |
| `to_gemini_parts()` | `list` | Serialize to Gemini content parts |

### `RactoTrainingExample` Factory Methods

| Factory Method | Signature | Description |
| --- | --- | --- |
| `from_pair` | `(user, assistant, system="", user_attachments=None)` | Single-turn from strings |
| `from_conversation` | `([(role, content), ...])` | Multi-turn from list of tuples |

**`RactoTrainingExample` serialization methods:**

| Method | Returns | Description |
| --- | --- | --- |
| `to_openai_dict()` | `dict` | OpenAI fine-tuning format |
| `to_anthropic_dict()` | `dict` | Anthropic fine-tuning format |
| `to_gemini_dict()` | `dict` | Gemini fine-tuning format |

### Step 1 — Build a Dataset

#### Quickest path — text pairs

```python
from ractogateway import RactoDataset

ds = RactoDataset.from_pairs(
    [
        ("What is a Python list?",  "An ordered, mutable sequence of items."),
        ("What is a Python dict?",  "An unordered key-value mapping."),
        ("What is a Python tuple?", "An ordered, immutable sequence."),
    ],
    system="You are a concise Python tutor. Answer in one sentence.",
)

print(ds.summary())
# {"examples": 3, "total_messages": 9, "avg_turns_per_example": 3.0, "multimodal_examples": 0}
```

#### Multi-turn conversation

```python
from ractogateway import RactoTrainingExample, RactoDataset

example = RactoTrainingExample.from_conversation([
    ("system",    "You are a helpful travel assistant."),
    ("user",      "I want to visit Japan. What season is best?"),
    ("assistant", "Spring (March–May) for cherry blossoms, or Autumn (Sept–Nov) for foliage."),
    ("user",      "Which cities should I visit?"),
    ("assistant", "Tokyo, Kyoto, Osaka, and Hiroshima are the most popular."),
])
ds = RactoDataset([example])
```

#### Multimodal example — image + text

```python
from ractogateway import RactoTrainingExample, RactoDataset
from ractogateway.prompts.engine import RactoFile

example = RactoTrainingExample.from_pair(
    user="Describe the trend shown in this chart.",
    assistant="Revenue grew by 23% quarter-over-quarter, peaking in December.",
    system="You are a data analyst. Be concise and factual.",
    user_attachments=[RactoFile.from_path("sales_chart.png")],
)
ds = RactoDataset([example])

print(ds.summary())
# {"examples": 1, "total_messages": 3, "avg_turns_per_example": 3.0, "multimodal_examples": 1}
```

#### Add examples incrementally

```python
ds = RactoDataset()
ds.add(RactoTrainingExample.from_pair("Q1", "A1", system="You are helpful."))
ds.add(RactoTrainingExample.from_pair("Q2", "A2", system="You are helpful."))
ds.extend([
    RactoTrainingExample.from_pair(u, a)
    for u, a in [("Q3", "A3"), ("Q4", "A4")]
])
```

### Step 2 — Validate and Split

```python
errors = ds.validate(provider="openai")   # or "anthropic" / "gemini"
if errors:
    for e in errors:
        print(e)
else:
    print("Dataset is valid.")

# Reproducible 80/20 train-validation split
train_ds, val_ds = ds.split(train_ratio=0.8, seed=42)
print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")
# Train: 80  |  Val: 20
```

### Step 3 — Export to JSONL (optional inspection)

```python
train_ds.export_jsonl("train.jsonl",     provider="openai",    overwrite=True)
val_ds.export_jsonl("val.jsonl",         provider="openai",    overwrite=True)
train_ds.export_jsonl("train_ant.jsonl", provider="anthropic", overwrite=True)
train_ds.export_jsonl("train_gem.jsonl", provider="gemini",    overwrite=True)
```

**OpenAI JSONL format** (`train.jsonl`):

```json
{"messages": [{"role": "system", "content": "You are a Python tutor."}, {"role": "user", "content": "What is a list?"}, {"role": "assistant", "content": "An ordered, mutable sequence."}]}
{"messages": [{"role": "system", "content": "You are a Python tutor."}, {"role": "user", "content": "What is a dict?"}, {"role": "assistant", "content": "A key-value mapping."}]}
```

**Anthropic JSONL format** (`train_ant.jsonl`):

```json
{"system": "You are a Python tutor.", "messages": [{"role": "user", "content": "What is a list?"}, {"role": "assistant", "content": "An ordered, mutable sequence."}]}
```

**Gemini JSONL format** (`train_gem.jsonl`):

```json
{"text_input": "What is a list?", "output": "An ordered, mutable sequence."}
```

**OpenAI multimodal format** (image in user turn):

```json
{
  "messages": [
    {"role": "system", "content": "You are a data analyst."},
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR..."}},
        {"type": "text", "text": "Describe the trend."}
      ]
    },
    {"role": "assistant", "content": "Revenue grew 23% quarter-over-quarter."}
  ]
}
```

### Step 4 — Fine-Tune

#### OpenAI — one call

```python
from ractogateway import OpenAIFineTuner

tuner = OpenAIFineTuner(api_key="sk-...")   # or set OPENAI_API_KEY

fine_tuned_model = tuner.run_pipeline(
    train_ds,
    model="gpt-4o-mini-2024-07-18",
    validation_dataset=val_ds,
    n_epochs=3,
    suffix="python-tutor",
    verbose=True,
)
# [OpenAIFineTuner] Uploading 80 training examples…
# [OpenAIFineTuner] Training file: file-abc123
# [OpenAIFineTuner] Job created: ftjob-xyz789
# [OpenAIFineTuner] Job ftjob-xyz789 → running
# [OpenAIFineTuner] Done!  Fine-tuned model: ft:gpt-4o-mini-2024-07-18:org::python-tutor-abc

# Use immediately
from ractogateway import openai_developer_kit as gpt
kit = gpt.Chat(model=fine_tuned_model)
response = kit.chat(gpt.ChatConfig(user_message="What is a generator?"))
print(response.content)
# "A generator is a function that uses yield to produce values lazily, one at a time."
```

#### OpenAI — step by step

```python
tuner = OpenAIFineTuner()

train_file_id = tuner.upload_dataset(train_ds)
val_file_id   = tuner.upload_dataset(val_ds)

job_id = tuner.create_job(
    train_file_id,
    model="gpt-4o-mini-2024-07-18",
    validation_file=val_file_id,
    n_epochs=3,
    suffix="python-tutor",
)

print(tuner.get_status(job_id))
# {"id": "ftjob-…", "status": "running", "model": "gpt-4o-mini-2024-07-18", ...}

for event in tuner.list_events(job_id, limit=10):
    print(event["message"])

fine_tuned_model = tuner.wait_for_completion(job_id, poll_interval=30)
```

**`OpenAIFineTuner` method reference:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `run_pipeline` | `(train_ds, model, validation_dataset=None, n_epochs=3, suffix="", verbose=False)` | `str` | Full pipeline — upload, create job, wait, return model name |
| `upload_dataset` | `(ds: RactoDataset)` | `str` | Upload dataset, return file ID |
| `create_job` | `(train_file_id, model, validation_file=None, n_epochs=3, suffix="")` | `str` | Create fine-tune job, return job ID |
| `get_status` | `(job_id: str)` | `dict` | Get current job status |
| `list_events` | `(job_id: str, limit=10)` | `list[dict]` | Get recent job events |
| `wait_for_completion` | `(job_id: str, poll_interval=30)` | `str` | Poll until done, return fine-tuned model name |

#### Google Gemini — one call

```python
from ractogateway import GeminiFineTuner

tuner = GeminiFineTuner(api_key="AIza...")

tuned_model = tuner.run_pipeline(
    train_ds,
    base_model="models/gemini-1.5-flash-001-tuning",
    display_name="python-tutor",
    epoch_count=5,
    batch_size=4,
    verbose=True,
)
# [GeminiFineTuner] Starting tuning with 80 examples…
# [GeminiFineTuner] State: CREATING (12%)
# [GeminiFineTuner] Done!  Tuned model: tunedModels/python-tutor-abc123

from ractogateway import google_developer_kit as gemini
kit = gemini.Chat(model=tuned_model)
```

#### Anthropic Claude — one call

```python
from ractogateway import AnthropicFineTuner

tuner = AnthropicFineTuner(api_key="sk-ant-...")

fine_tuned_model = tuner.run_pipeline(
    train_ds,
    model="claude-3-haiku-20240307",
    validation_dataset=val_ds,
    suffix="python-tutor",
    hyperparameters={"n_epochs": 3},
    verbose=True,
)
# [AnthropicFineTuner] Uploading 80 training examples…
# [AnthropicFineTuner] Training file: file-…
# [AnthropicFineTuner] Job created: ftjob-…
# [AnthropicFineTuner] Done!  Fine-tuned model: claude-3-haiku-20240307:ft:…
```

### `RactoDataset` API Reference

| Member | Signature | Returns | Description |
| --- | --- | --- | --- |
| `RactoDataset.from_pairs` | `(pairs, system="")` | `RactoDataset` | Build from `[(user, assistant)]` text tuples |
| `RactoDataset.from_jsonl` | `(path, provider="openai")` | `RactoDataset` | Load a previously exported JSONL file |
| `.add` | `(example: RactoTrainingExample)` | `None` | Append one example |
| `.extend` | `(examples: list)` | `None` | Append a list of examples |
| `.validate` | `(provider: str)` | `list[str]` | Returns list of errors (empty = valid) |
| `.split` | `(train_ratio=0.8, seed=42)` | `(RactoDataset, RactoDataset)` | Reproducible train/val split |
| `.shuffle` | `(seed: int)` | `RactoDataset` | Returns a new shuffled dataset |
| `.export_jsonl` | `(path, provider, overwrite=True)` | `None` | Write to `.jsonl` file on disk |
| `.to_jsonl_string` | `(provider: str)` | `str` | Return JSONL as a string (no I/O) |
| `.summary` | `()` | `dict` | Stats: `examples`, `total_messages`, `multimodal_examples`, … |

### Provider Fine-Tuning Support Matrix

| Feature | OpenAI | Gemini | Anthropic |
| --- | :---: | :---: | :---: |
| Text-only fine-tuning | Yes | Yes | Yes |
| Multimodal (image) fine-tuning | Yes (`gpt-4o-2024-08-06`) | Vertex AI only | Yes |
| Multi-turn conversations | Yes | Vertex AI only | Yes |
| Validation dataset | Yes | No | Yes |
| Hyperparameter control | epochs, batch, LR | epochs, batch, LR | epochs |
| `run_pipeline()` one-liner | Yes | Yes | Yes |

---

## RAG

RactoGateway ships a full Retrieval-Augmented Generation (RAG) pipeline. In plain English: you feed it documents, it breaks them into chunks, converts them to number vectors, stores them, and later retrieves the most relevant chunks to answer a question — all in one class.

```text
Document → Read → Chunk → Process → Embed → Store
                                              ↓
                              Query → Embed → Retrieve → Generate → Answer
```

### RAG Installation

```bash
pip install ractogateway[rag-all]    # everything
# or pick what you need:
pip install ractogateway[rag]        # base readers + NLP
pip install ractogateway[rag-pdf]    # PDF
pip install ractogateway[rag-chroma] # ChromaDB
```

### Quickstart — 4 Lines

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.rag.pipeline import RactoRAG
from ractogateway.rag.embedders import OpenAIEmbedder
from ractogateway.rag.stores import InMemoryVectorStore

kit = gpt.Chat(model="gpt-4o")
rag = RactoRAG(
    vector_store=InMemoryVectorStore(),
    embedder=OpenAIEmbedder(),
    llm_kit=kit,
)
rag.ingest("report.pdf")
response = rag.query("What were the key findings?")
print(response.answer.content)
# "The key findings were: (1) revenue increased 22% YoY, (2) customer churn
#  dropped by 4 percentage points, (3) the APAC region became the fastest-growing market."
```

### `RactoRAG` Constructor Parameters

| Parameter | Type | Required | Default | Description |
| --- | --- | :---: | --- | --- |
| `vector_store` | `BaseVectorStore` | Yes | — | Where chunks are indexed and searched |
| `embedder` | `BaseEmbedder` | Yes | — | Converts text to float vectors |
| `chunker` | `BaseChunker \| None` | No | `RecursiveChunker(512, 50)` | How documents are split |
| `processors` | `list[BaseProcessor] \| None` | No | `[TextCleaner()]` | Text cleaning pipeline |
| `llm_kit` | `Any \| None` | No* | `None` | Required for `.query()` / `.aquery()` |
| `context_template` | `str \| None` | No | Built-in | Template for injecting context into the LLM |
| `reader_registry` | `FileReaderRegistry \| None` | No | Built-in | Dispatches files to the correct reader |
| `default_prompt` | `RactoPrompt \| None` | No | Built-in RAG prompt | System prompt used during generation |

> \* `llm_kit` is optional at construction time but required when calling `.query()` or `.aquery()`.

### Ingesting Documents

```python
# Single file (auto-detected reader based on extension)
chunks = rag.ingest("report.pdf")
chunks = rag.ingest("notes.txt")
chunks = rag.ingest("data.xlsx")
chunks = rag.ingest("page.html")

print(len(chunks))
# 47   ← number of chunks created from the document

print(chunks[0])
# Chunk(
#   chunk_id="3f8a2c1d-...",
#   doc_id="a1b2c3d4-...",
#   content="The annual report shows revenue growth of 22%...",
#   embedding=[0.023, -0.015, 0.041, ...],  # 1536-dim vector
#   metadata=ChunkMetadata(
#       source="/path/to/report.pdf",
#       page=1,
#       chunk_index=0,
#       total_chunks=47,
#       start_char=0,
#       end_char=512,
#       doc_id="a1b2c3d4-...",
#       extra={}
#   )
# )

# Entire directory (recursively, all supported file types)
chunks = rag.ingest_dir("./docs/", pattern="**/*.pdf")

# Raw text string — no file needed
chunks = rag.ingest_text(
    "The quick brown fox jumps over the lazy dog.",
    source="manual-input",
    category="test",    # extra metadata
)

# Async variants
chunks = await rag.aingest("big_report.pdf")
chunks = await rag.aingest_dir("./docs/")
chunks = await rag.aingest_text("some text", source="api")
```

**`ingest()` / `aingest()` parameters:**

| Parameter | Type | Description |
| --- | --- | --- |
| `path` | `str \| Path` | File path to ingest |
| `**metadata` | `Any` | Extra key-value pairs stored in `ChunkMetadata.extra` |

**Returns:** `list[Chunk]`

**`ingest_dir()` / `aingest_dir()` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `directory` | `str \| Path` | — | Directory to walk |
| `pattern` | `str` | `"**/*"` | Glob pattern to filter files |
| `**metadata` | `Any` | — | Extra metadata attached to all chunks |

**Returns:** `list[Chunk]`

**`ingest_text()` / `aingest_text()` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `text` | `str` | — | Raw text content to ingest |
| `source` | `str` | `"manual"` | Label for this text source |
| `**metadata` | `Any` | — | Extra metadata attached to all chunks |

**Returns:** `list[Chunk]`

### RAG Data Models

**`Document` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `doc_id` | `str` | Auto-generated UUID for this document |
| `content` | `str` | Full extracted text content |
| `source` | `str` | File path, URL, or caller-supplied label |
| `metadata` | `dict[str, Any]` | Arbitrary metadata dict |

**`Chunk` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `chunk_id` | `str` | Auto-generated UUID for this chunk |
| `doc_id` | `str` | UUID of the parent `Document` |
| `content` | `str` | Text content of this chunk |
| `embedding` | `list[float] \| None` | Dense float vector (`None` until embedded) |
| `metadata` | `ChunkMetadata` | Provenance info for this chunk |

**`ChunkMetadata` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `source` | `str` | File path or URL |
| `page` | `int \| None` | Page number for PDFs (1-based), else `None` |
| `chunk_index` | `int` | 0-based position within the parent document |
| `total_chunks` | `int` | Total chunks created from the parent document |
| `start_char` | `int` | Character offset where this chunk starts |
| `end_char` | `int` | Character offset where this chunk ends |
| `doc_id` | `str` | UUID of the parent document |
| `extra` | `dict[str, Any]` | Caller-supplied metadata (from `ingest(**metadata)`) |

### Retrieving Without Generating

```python
results = rag.retrieve("What is the revenue growth?", top_k=3)

for r in results:
    print(f"Rank {r.rank} | Score {r.score:.4f} | Source: {r.chunk.metadata.source}")
    print(f"  {r.chunk.content[:100]}...")
    print()

# Rank 1 | Score 0.9231 | Source: /path/to/report.pdf
#   The company achieved revenue growth of 22% year-over-year, driven by...
#
# Rank 2 | Score 0.8847 | Source: /path/to/report.pdf
#   In FY2024, total revenue reached $12.4 million, compared to $10.2 million...
#
# Rank 3 | Score 0.8102 | Source: /path/to/report.pdf
#   The APAC region contributed most significantly to revenue growth, with...
```

**`retrieve()` / `aretrieve()` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `query` | `str` | — | The search query text |
| `top_k` | `int` | `5` | Maximum number of results to return |
| `filters` | `dict \| None` | `None` | Metadata filters (store-specific) |

**Returns:** `list[RetrievalResult]`

**`RetrievalResult` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `chunk` | `Chunk` | The retrieved text chunk |
| `score` | `float` | Similarity score (higher = more relevant) |
| `rank` | `int` | 1-based rank (1 = most relevant) |

### Full RAG Query — Retrieve + Generate

```python
rag_response = rag.query(
    "What is the revenue growth and which region performed best?",
    top_k=5,           # retrieve 5 most relevant chunks
    temperature=0.0,   # factual answers — keep temperature low
    max_tokens=2048,
)

print(rag_response.answer.content)
# "Based on the provided context:
#  1. Revenue grew 22% year-over-year, reaching $12.4M in FY2024.
#  2. The APAC region was the top performer, contributing significantly to growth.
#  Source: report.pdf (page 3)"

print(f"Query  : {rag_response.query}")
# Query  : What is the revenue growth and which region performed best?

print(f"Sources: {len(rag_response.sources)}")
# Sources: 5

for r in rag_response.sources:
    print(f"  [{r.rank}] score={r.score:.3f} → {r.chunk.content[:60]}...")
# [1] score=0.923 → The company achieved revenue growth of 22% year-over-year...
# [2] score=0.885 → In FY2024, total revenue reached $12.4 million...
# [3] score=0.810 → The APAC region contributed most significantly...
# [4] score=0.776 → North America remained the largest single market...
# [5] score=0.741 → EMEA recorded moderate growth of 9% year-over-year...
```

**`query()` / `aquery()` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `question` | `str` | — | The user's question (required) |
| `top_k` | `int` | `5` | Chunks to retrieve and inject as context |
| `filters` | `dict \| None` | `None` | Metadata filters (store-specific) |
| `prompt` | `RactoPrompt \| None` | `None` | Override default RAG prompt |
| `temperature` | `float` | `0.0` | Sampling temperature for generation |
| `max_tokens` | `int` | `2048` | Maximum tokens in the generated answer |

**Returns:** `RAGResponse`

**`RAGResponse` field reference:**

| Field | Type | Description |
| --- | --- | --- |
| `answer` | `LLMResponse` | The generated answer (same as a normal `chat()` response) |
| `sources` | `list[RetrievalResult]` | Chunks used as context for generation |
| `query` | `str` | The original question |
| `context_used` | `str` | Verbatim context string injected into the LLM |

### Async RAG

```python
chunks = await rag.aingest("big_report.pdf")
results = await rag.aretrieve("key findings", top_k=3)
response = await rag.aquery("What were the key findings?")
print(response.answer.content)
```

### RAG — Chunking Strategies

```python
from ractogateway.rag.chunkers import (
    FixedChunker,      # Split at exactly N characters
    RecursiveChunker,  # Smart split on paragraphs → sentences → words (default)
    SentenceChunker,   # Split on sentence boundaries
    SemanticChunker,   # Split where meaning changes (requires embedder)
)

# Fixed — simple, predictable
rag = RactoRAG(
    vector_store=InMemoryVectorStore(),
    embedder=OpenAIEmbedder(),
    chunker=FixedChunker(chunk_size=256, overlap=32),
    llm_kit=kit,
)

# Recursive — good default, respects paragraph/sentence structure
rag = RactoRAG(
    vector_store=InMemoryVectorStore(),
    embedder=OpenAIEmbedder(),
    chunker=RecursiveChunker(chunk_size=512, overlap=50),
    llm_kit=kit,
)

# Sentence — split on natural sentence boundaries
rag = RactoRAG(
    vector_store=InMemoryVectorStore(),
    embedder=OpenAIEmbedder(),
    chunker=SentenceChunker(sentences_per_chunk=5),
    llm_kit=kit,
)

# Semantic — split where meaning changes (requires an embedder reference)
from ractogateway.rag.chunkers import SemanticChunker
embedder = OpenAIEmbedder()
rag = RactoRAG(
    vector_store=InMemoryVectorStore(),
    embedder=embedder,
    chunker=SemanticChunker(embedder=embedder, threshold=0.8),
    llm_kit=kit,
)
```

**Chunker parameter reference:**

| Chunker | Key Parameters | Description |
| --- | --- | --- |
| `FixedChunker` | `chunk_size=256`, `overlap=32` | Split at exactly `chunk_size` characters with `overlap` overlap |
| `RecursiveChunker` | `chunk_size=512`, `overlap=50` | Hierarchical: paragraphs → sentences → words |
| `SentenceChunker` | `max_sentences=5` | Split every `max_sentences` sentence boundaries |
| `SemanticChunker` | `embedder`, `threshold=0.8` | Split where cosine similarity drops below `threshold` |

**`BaseChunker` interface:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `chunk` | `(document: Document) -> list[Chunk]` | `list[Chunk]` | Split a document into chunks |

### RAG — Embedders

```python
from ractogateway.rag.embedders import OpenAIEmbedder, GoogleEmbedder, VoyageEmbedder

# OpenAI
embedder = OpenAIEmbedder(
    model="text-embedding-3-small",   # default
    api_key="sk-...",                 # or OPENAI_API_KEY
)

# Google
embedder = GoogleEmbedder(
    model="gemini-embedding-2",        # default
    api_key="AIza...",                 # or GEMINI_API_KEY
)

# Voyage AI (great for RAG)
embedder = VoyageEmbedder(
    model="voyage-3",
    api_key="pa-...",
)
```

**`BaseEmbedder` interface:**

| Method / Property | Signature | Returns | Description |
| --- | --- | --- | --- |
| `dimension` | (property) | `int` | Embedding dimension size (`-1` if unknown before first call) |
| `embed` | `(texts: list[str]) -> list[list[float]]` | `list[list[float]]` | Synchronous batch embedding |
| `aembed` | `(texts: list[str]) -> list[list[float]]` | `list[list[float]]` | Async batch embedding |

### RAG — Vector Stores

```python
from ractogateway.rag.stores import (
    InMemoryVectorStore,   # no setup, great for prototyping
    ChromaStore,           # pip install ractogateway[rag-chroma]
    FAISSStore,            # pip install ractogateway[rag-faiss]
    PineconeStore,         # pip install ractogateway[rag-pinecone]
    QdrantStore,           # pip install ractogateway[rag-qdrant]
    WeaviateStore,         # pip install ractogateway[rag-weaviate]
    MilvusStore,           # pip install ractogateway[rag-milvus]
    PGVectorStore,         # pip install ractogateway[rag-pgvector]
)

# In-memory (no setup)
store = InMemoryVectorStore()

# ChromaDB (local persistence)
store = ChromaStore(collection="my_docs", path="./chroma_db")

# FAISS (fast local search)
store = FAISSStore(dimension=1536)

# Pinecone (cloud)
store = PineconeStore(index_name="my-index", api_key="...")

# Qdrant (self-hosted or cloud)
store = QdrantStore(collection="my_docs", url="http://localhost:6333")

# PostgreSQL pgvector
store = PGVectorStore(dsn="postgresql://user:pass@localhost/db", table="embeddings")
```

**`BaseVectorStore` interface:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `add` | `(chunks: list[Chunk]) -> None` | `None` | Index chunks (must have embeddings set) |
| `search` | `(embedding: list[float], top_k=5, filters=None) -> list[RetrievalResult]` | `list[RetrievalResult]` | Find most similar chunks |
| `delete` | `(chunk_ids: list[str]) -> None` | `None` | Remove chunks by ID |
| `clear` | `() -> None` | `None` | Remove all indexed chunks |
| `count` | `() -> int` | `int` | Total indexed chunk count |

### RAG — Readers

Documents are loaded automatically based on file extension:

| Reader | Extensions | Install |
| --- | --- | --- |
| `TextReader` | `.txt`, `.md`, `.rst`, `.csv` | Built-in |
| `HtmlReader` | `.html`, `.htm` | Built-in |
| `PdfReader` | `.pdf` | `ractogateway[rag-pdf]` |
| `WordReader` | `.docx` | `ractogateway[rag-word]` |
| `SpreadsheetReader` | `.xlsx`, `.xls` | `ractogateway[rag-excel]` |
| `ImageReader` | `.jpg`, `.jpeg`, `.png`, `.gif` | `ractogateway[rag-image]` |

**`BaseReader` interface:**

| Method / Property | Signature | Returns | Description |
| --- | --- | --- | --- |
| `supported_extensions` | (property) | `frozenset[str]` | File extensions this reader handles |
| `read` | `(path: Path) -> Document` | `Document` | Load a file and return a `Document` |

### RAG — File Reader Registry

`FileReaderRegistry` auto-dispatches file reads to the correct reader based on extension.

```python
from ractogateway import FileReaderRegistry
from ractogateway.rag.readers import TextReader, PdfReader

# The registry used by RactoRAG is built-in (auto-registers all available readers)
# You can also create a custom one:
registry = FileReaderRegistry()
registry.register(TextReader())     # manually register a reader
registry.register(PdfReader())

# Read a file — dispatches automatically
doc = registry.read("report.pdf")  # → Document
print(doc.content)                  # extracted text
print(doc.source)                   # "report.pdf"
```

**`FileReaderRegistry` method reference:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `register` | `(reader: BaseReader) -> None` | `None` | Add a reader for its `supported_extensions` |
| `read` | `(path: str \| Path) -> Document` | `Document` | Auto-dispatch to the matching reader |
| `can_read` | `(path: str \| Path) -> bool` | `bool` | Check if any reader handles this extension |

### RAG — Processing Pipeline

Text processors clean and normalise chunks before embedding:

```python
from ractogateway.rag.processors import TextCleaner, Lemmatizer, ProcessingPipeline

rag = RactoRAG(
    vector_store=InMemoryVectorStore(),
    embedder=OpenAIEmbedder(),
    processors=[
        TextCleaner(),    # strip extra whitespace, fix encoding
        Lemmatizer(),     # reduce words to root form (pip install ractogateway[rag-nlp])
    ],
    llm_kit=kit,
)

# ProcessingPipeline chains multiple processors manually
pipeline = ProcessingPipeline([TextCleaner(), Lemmatizer()])
cleaned_text = pipeline.process("  Running   quickly through the fields...  ")
# "run quickly through the field"
```

**`BaseProcessor` interface:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `process` | `(text: str) -> str` | `str` | Transform text and return cleaned result |

**`ProcessingPipeline` — chains processors:**

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `__init__` | `(processors: list[BaseProcessor])` | — | Build the pipeline |
| `process` | `(text: str) -> str` | `str` | Run text through all processors in order |

### Full RAG Pipeline Example — Production Setup

```python
from ractogateway import openai_developer_kit as gpt, RactoPrompt
from ractogateway.rag.pipeline import RactoRAG
from ractogateway.rag.embedders import OpenAIEmbedder
from ractogateway.rag.stores import ChromaStore
from ractogateway.rag.chunkers import RecursiveChunker
from ractogateway.rag.processors import TextCleaner

# 1. Build the kit
kit = gpt.Chat(model="gpt-4o")

# 2. Custom RAG prompt
rag_prompt = RactoPrompt(
    role="You are a precise document Q&A assistant.",
    aim="Answer the user's question using only the provided context.",
    constraints=[
        "Never fabricate information not in the context.",
        "If the context doesn't contain the answer, say so clearly.",
        "Cite the source document and page number when available.",
    ],
    tone="Professional and concise",
    output_format="text",
)

# 3. Assemble the pipeline
rag = RactoRAG(
    vector_store=ChromaStore(collection="company_docs", path="./db"),
    embedder=OpenAIEmbedder(model="text-embedding-3-large"),
    chunker=RecursiveChunker(chunk_size=512, overlap=64),
    processors=[TextCleaner()],
    llm_kit=kit,
    default_prompt=rag_prompt,
)

# 4. Ingest your document library
total_chunks = rag.ingest_dir("./company_docs/", pattern="**/*.pdf")
print(f"Indexed {rag.count()} chunks from {len(total_chunks)} files")
# Indexed 1247 chunks from 23 files

# 5. Answer questions
response = rag.query("What is our refund policy for digital products?", top_k=5)

print(response.answer.content)
# "According to the company policy document (page 4):
#  Digital products are eligible for a full refund within 14 days of purchase,
#  provided the product has not been downloaded more than 3 times.
#  After 14 days, refunds are issued as store credit only."

print(f"\nContext came from {len(response.sources)} sources:")
for r in response.sources:
    src = r.chunk.metadata.source.split("/")[-1]
    pg  = f", page {r.chunk.metadata.page}" if r.chunk.metadata.page else ""
    print(f"  [{r.rank}] {src}{pg} (score={r.score:.3f})")
# [1] refund_policy.pdf, page 4 (score=0.941)
# [2] refund_policy.pdf, page 5 (score=0.882)
# [3] customer_handbook.pdf, page 12 (score=0.791)
# [4] faq.pdf, page 2 (score=0.743)
# [5] terms_of_service.pdf, page 7 (score=0.701)
```

### `RactoRAG` Method Reference

| Method | Signature | Returns | Description |
| --- | --- | --- | --- |
| `ingest` | `(path, **metadata)` | `list[Chunk]` | Read, chunk, embed, and store a file |
| `ingest_dir` | `(directory, pattern="**/*", **metadata)` | `list[Chunk]` | Recursively ingest all supported files |
| `ingest_text` | `(text, source="manual", **metadata)` | `list[Chunk]` | Ingest raw text directly |
| `aingest` | `(path, **metadata)` | `list[Chunk]` | Async variant of `ingest` |
| `aingest_dir` | `(directory, pattern, **metadata)` | `list[Chunk]` | Async variant of `ingest_dir` |
| `aingest_text` | `(text, source, **metadata)` | `list[Chunk]` | Async variant of `ingest_text` |
| `retrieve` | `(query, top_k=5, filters=None)` | `list[RetrievalResult]` | Embed query and return top-k chunks |
| `aretrieve` | `(query, top_k=5, filters=None)` | `list[RetrievalResult]` | Async variant of `retrieve` |
| `query` | `(question, top_k=5, filters=None, prompt=None, temperature=0.0, max_tokens=2048)` | `RAGResponse` | Retrieve + generate → full RAG answer |
| `aquery` | `(...)` | `RAGResponse` | Async variant of `query` |
| `count` | `()` | `int` | Total indexed chunks |
| `clear` | `()` | `None` | Remove all indexed chunks |
| `store` | (property) | `BaseVectorStore` | Access the underlying vector store |
| `embedder` | (property) | `BaseEmbedder` | Access the underlying embedder |

---

### PageIndexRAG — Vectorless BM25 RAG

`PageIndexRAG` is an alternative RAG pipeline that requires **no embedding model** and **no vector store**. It indexes documents at the **page level** and retrieves using a two-stage decision-tree approach:

```text
Document → Read → Split into Pages → Extract Keywords → Decision Index
                                                              ↓
                              Query → Tokenise → Candidate Selection (Decision Tree)
                                                      ↓
                                              BM25 Scoring → Top-K Pages → Generate
```

**When to use `PageIndexRAG` vs `RactoRAG`:**

| | `RactoRAG` | `PageIndexRAG` |
| --- | --- | --- |
| Requires embedding API | Yes | **No** |
| Requires vector store | Yes | **No** |
| Extra dependencies | Provider SDK | **None** (pure Python) |
| Best for | Semantic / conceptual queries | Keyword-rich exact-term queries |
| Granularity | Configurable chunks | Full pages |
| PDF page awareness | Via `ChunkMetadata.page` | Native page-by-page extraction |
| Setup complexity | Medium | **Minimal** |

#### Quick Start

```python
from ractogateway.rag.page_index import PageIndexRAG
from ractogateway import openai_developer_kit as gpt

kit = gpt.Chat(model="gpt-4o", default_prompt=my_prompt)
rag = PageIndexRAG(llm_kit=kit)   # no embedder, no store needed

# PDFs → page-by-page (uses pypdf)
rag.ingest("annual_report.pdf")

# Plain text / Word / HTML / CSV → fixed-size windows (1 000 chars, 100 overlap)
rag.ingest("notes.txt")
rag.ingest_text("Manual entry text", source="internal memo")
rag.ingest_dir("./docs/", pattern="**/*.pdf")

# Retrieve without LLM
results = rag.retrieve("Q3 revenue APAC", top_k=5)
for r in results:
    print(f"[{r.rank}] score={r.score:.3f} | {r.entry.source} p.{r.entry.page_number}")
    print(f"  matched: {r.matched_terms}")
    print(f"  {r.entry.content[:120]}...")

# Full RAG: retrieve + generate
response = rag.query("What were the Q3 revenue figures for APAC?")
print(response.answer.content)
print(f"Pages used: {len(response.sources)}")

# Async variants (same signatures)
await rag.aingest("big_report.pdf")
results = await rag.aretrieve("revenue growth", top_k=3)
response = await rag.aquery("Summarise the key findings.")
```

#### `PageIndexRAG` Constructor Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `llm_kit` | `Any \| None` | `None` | Developer kit for generation. `None` = retrieve-only mode |
| `processors` | `list[BaseProcessor] \| None` | `[TextCleaner()]` | Text cleaning applied to each page before indexing |
| `reader_registry` | `FileReaderRegistry \| None` | Built-in | File reader for non-PDF types |
| `context_template` | `str` | Built-in | `{context}` + `{question}` template injected into LLM |
| `default_prompt` | `RactoPrompt \| None` | Built-in RAG prompt | System prompt used for generation |
| `page_size` | `int` | `1000` | Max chars per window for non-PDF files |
| `page_overlap` | `int` | `100` | Char overlap between consecutive windows |
| `k1` | `float` | `1.5` | BM25 term-frequency saturation parameter |
| `b` | `float` | `0.75` | BM25 length-normalisation parameter |
| `top_keywords` | `int` | `20` | Keywords per page stored in the decision index |

#### How the Decision Tree Works

The "decision tree" is a two-stage retrieval strategy:

1. **Stage 1 — Decision index (routing):** Each page's top-N TF-weighted keywords are stored in an inverted index (`term → {page IDs}`). A query is tokenised and each term traverses the index to collect a union of candidate pages in O(|terms|) time — this is the branching step.

2. **Stage 2 — BM25 scoring:** Only the candidate pages are scored with Okapi BM25 (k1=1.5, b=0.75). This ensures accuracy on the shortlisted set without scoring the entire corpus.

If no candidates are found via the index (very short or stop-word-only queries), BM25 falls back to scoring the full corpus.

#### `PageEntry` Field Reference

| Field | Type | Description |
| --- | --- | --- |
| `entry_id` | `str` | Auto-generated UUID |
| `page_number` | `int \| None` | 1-based page number for PDFs; `None` for window entries |
| `content` | `str` | Full page text (post-processing) |
| `source` | `str` | Absolute file path or label |
| `section_title` | `str \| None` | First Markdown heading detected on the page |
| `keywords` | `list[str]` | Top-N TF-weighted terms (stored in decision index) |
| `doc_id` | `str` | UUID of the parent document |
| `char_count` | `int` | Length of `content` in characters |

#### `PageIndexResult` Field Reference

| Field | Type | Description |
| --- | --- | --- |
| `entry` | `PageEntry` | The retrieved page |
| `score` | `float` | Okapi BM25 score (higher = more relevant) |
| `rank` | `int` | 1-based rank within result list |
| `matched_terms` | `list[str]` | Query tokens that matched this page |

#### `PageIndexRAG` Method Reference

| Method | Returns | Description |
| --- | --- | --- |
| `ingest(path, **metadata)` | `list[PageEntry]` | Index a file (PDF = page-by-page, others = windows) |
| `ingest_text(text, source, **metadata)` | `list[PageEntry]` | Index raw text directly |
| `ingest_dir(directory, pattern, **metadata)` | `list[PageEntry]` | Recursively index a directory |
| `aingest / aingest_text / aingest_dir` | same | Async variants |
| `retrieve(query, top_k=5)` | `list[PageIndexResult]` | Decision-tree + BM25 retrieval |
| `aretrieve(query, top_k=5)` | `list[PageIndexResult]` | Async variant |
| `query(question, top_k=5, ...)` | `PageIndexResponse` | Retrieve + generate answer |
| `aquery(question, top_k=5, ...)` | `PageIndexResponse` | Async variant |
| `clear()` | `None` | Reset all indexes |
| `entry_count` (property) | `int` | Total indexed page entries |
| `document_count` (property) | `int` | Number of ingested documents |

---

## Prebuilt Pipelines

RactoGateway includes production-ready, end-to-end pipeline classes for common
AI workflows. Each pipeline wraps prompting, validation, retries, telemetry,
and structured outputs behind simple `run()` / `arun()` entry points.

| Pipeline | Primary classes | What it automates | Best for |
| --- | --- | --- | --- |
| SQL Analyst | `SQLAnalystPipeline`, `AsyncSQLAnalystPipeline` | NL -> SQL -> execution -> analysis -> answer (+ optional chart) | BI copilots, analytics assistants, data ops |
| List Classifier | `ListClassifierPipeline`, `AsyncListClassifierPipeline` | NL text -> best option(s) from `list[str]` with confidence | Ticket routing, intent detection, queue triage |
| Video Processor | `VideoProcessorPipeline`, `AsyncVideoProcessorPipeline` | Video -> frames + transcription + vision analysis + summary (+ optional RAG writeback) | Lecture indexing, training QA, media intelligence |
| Mail Intelligence | `RactoMailKit` | Email sync -> grounded search -> references -> saved searches -> DAG helpers | Mailbox intelligence, vendor follow-up, audit search |
| Agent | `AgentPipeline`, `AsyncAgentPipeline` | ReAct loop: reason -> call tool -> observe -> repeat until finish | Tool-using assistants, research automation, multi-step workflows |

### SQLAnalystPipeline

`SQLAnalystPipeline` (and `AsyncSQLAnalystPipeline`) handles:

1. Natural language -> SQL generation
2. SQL execution against your database
3. Optional pandas/polars analysis step
4. Optional markdown answer generation
5. Optional deterministic chart generation

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import SQLAnalystPipeline

pipeline = SQLAnalystPipeline(kit=gpt.Chat(model="gpt-4o"), safe_mode=True)
result = pipeline.run(
    user_query="Top 5 products by quantity sold last month",
    connection_string="postgresql://user:pass@localhost:5432/shop",
)
print(result.sql_query)
print(result.answer)
```

### ListClassifierPipeline

`ListClassifierPipeline` (and `AsyncListClassifierPipeline`) maps user text to
the best matching option(s) from a list.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import ListClassifierPipeline

classifier = ListClassifierPipeline(
    kit=gpt.Chat(model="gpt-4o-mini"),
    options=["Billing", "Technical Support", "Sales"],
    selection_mode="single",
    include_confidence=True,
)
result = classifier.run("I was charged twice for my plan")
print(result.first, result.top_confidence)
```

### VideoProcessorPipeline

`VideoProcessorPipeline` (and `AsyncVideoProcessorPipeline`) processes video
content into structured artifacts:

1. Frame extraction + deduplication
2. Audio transcription (multiple backends)
3. Vision-model analysis per frame/segment
4. Sectioned summary generation
5. Optional RAG indexing for downstream Q&A

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import VideoProcessorPipeline, TranscriberBackend

pipeline = VideoProcessorPipeline(
    kit=gpt.Chat(model="gpt-4o"),
    fps=1.0,
    transcriber=TranscriberBackend.FASTER_WHISPER,
    generate_summary=True,
    safe_mode=True,
)

result = pipeline.run("team_training_session.mp4")
print(result.summary)
print(len(result.segments))
```

### AgentPipeline

`AgentPipeline` (and `AsyncAgentPipeline`) runs autonomous tool loops with a
bounded step budget:

1. Model reasons about next action
2. Chooses a tool and arguments
3. Executes tool and observes output
4. Repeats until `finish()` or `max_steps`

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import AgentPipeline

def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny, 22 C in {city}"

agent = AgentPipeline(
    kit=gpt.Chat(model="gpt-4o-mini"),
    tools=[get_weather],
    max_steps=6,
    safe_mode=True,
)

result = agent.run("Should I carry an umbrella in Paris today?")
print(result.final_answer)
print(result.stop_reason)
```

### RactoMailKit

`RactoMailKit` brings grounded email intelligence into the same repo:

1. Sync normalized mail connectors
2. Run grounded search and `ask()` with `EmailRef` citations
3. Save and replay searches
4. Use multi-turn conversation memory
5. Orchestrate mail tasks with the lightweight V8-style `RactoDAG`

```python
from datetime import UTC, datetime

from ractogateway.mail import (
    MailAddress,
    MailMessage,
    MockMailConnector,
    RactoMailKit,
)

messages = [
    MailMessage(
        message_id="m-1",
        thread_id="t-1",
        connector_id="mock",
        subject="Invoice dispute INV-2024-447",
        sender=MailAddress(email="mehta@example.com", name="Mehta"),
        sent_at=datetime(2024, 2, 20, 10, 0, tzinfo=UTC),
        body_text="GST dispute raised on invoice INV-2024-447 for Rs. 118,200.",
    )
]

mail = RactoMailKit(connectors=[MockMailConnector(messages=messages)])
mail.sync()
response = mail.ask("What invoice disputes do we have?")
print(response.answer)
print(response.references[0].subject)
```

For full usage patterns, configuration options, and async examples:

- [Pipelines guide](docs/guide/pipelines.md)
- [RactoMail guide](docs/guide/mail.md)
- [SQL Analyst pipeline guide](docs/guide/pipelines/sql_analyst.md)
- [List Classifier pipeline guide](docs/guide/pipelines/list_classifier.md)
- [Video Processor pipeline guide](docs/guide/pipelines/video_processor.md)
- [Agent pipeline guide](docs/guide/pipelines/agent.md)

---

## Performance & Cost Optimization

Five production-grade features that reduce latency, token spend, and API cost — all optional, zero-cost when not used, and available on every developer kit.

| Feature | What it does | Cost saving |
| --- | --- | --- |
| **Exact-match cache** | Returns cached response for identical requests (SHA-256 of the whole request + `cache_namespace`) | 100 % API cost for repeats |
| **Semantic cache** | Returns cached response for semantically similar queries | 100 % API cost for near-duplicates |
| **Cost-aware routing** | Picks cheapest model based on request complexity | 50–90 % on simple requests |
| **Token truncation** | Trims history before context-window overflow | Prevents 400 errors + wasted tokens |
| **Batch processing** | Queues thousands of tasks via provider Batch APIs | ~50 % off standard API pricing |

All four middleware features (`exact_cache`, `semantic_cache`, `router`, `truncator`) are optional constructor parameters on every kit. None of them are active unless you pass them in.

> **Multi-server deployments?** See the [Redis Infrastructure](#redis-infrastructure) section for distributed versions of the exact-match cache, rate limiter, and chat memory that work across an entire fleet.

---

### Exact-Match Cache

An in-memory LRU cache keyed on a SHA-256 fingerprint of the **whole request**: `cache_namespace`, model, system prompt, history, tools, attachments, response model, every generation parameter and `extra`. Identical requests return instantly — no API call, no latency, no cost.

> **Multi-user apps: set `cache_namespace`.** Two requests share a cached answer only when their namespaces match. Pass a tenant, user or conversation id (`ChatConfig(cache_namespace=f"user:{user_id}")`) whenever the answer depends on who is asking. Requests that carry history, tools or attachments are **not cached at all** unless a namespace is set. Pass `use_cache=False` to skip the cache for one call.
>
> A hit returns a fresh copy with `cache_hit=True`, `cost_usd=0.0` and `provider_calls=0`, so callers cannot modify the stored entry and budgets are not charged twice. A cache error (e.g. Redis down) is logged and treated as a miss.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.cache import ExactMatchCache

kit = gpt.Chat(
    model="gpt-4o",
    default_prompt=prompt,
    exact_cache=ExactMatchCache(max_size=1024, ttl_seconds=3600),  # 1 h TTL, 1024 entries
)

config = gpt.ChatConfig(user_message="What is the capital of France?")
# Per-user answers? Scope them: gpt.ChatConfig(user_message=..., cache_namespace="user:42")

r1 = kit.chat(config)
print(r1.content)
# "The capital of France is Paris."

r2 = kit.chat(config)   # identical request → served from cache
print(r2.content)
# "The capital of France is Paris."    ← same answer, 0 ms, $0.00

# Inspect cache performance
stats = kit.exact_cache.stats
print(stats)
# CacheStats(hits=1, misses=1, size=1, hit_rate=50.0%)

print(stats.hits)        # 1
print(stats.misses)      # 1
print(stats.hit_rate)    # 0.5
print(stats.size)        # 1   (entries stored)
```

**`ExactMatchCache` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `max_size` | `int` | `1024` | Max entries before LRU eviction. `0` = unlimited |
| `ttl_seconds` | `float \| None` | `None` | Seconds before an entry expires. `None` = never |

**Cache methods:**

| Method | Description |
| --- | --- |
| `get_key(key)` | Returns a copy of the cached `LLMResponse` on a hit, `None` on a miss |
| `put_key(key, response)` | Store a detached copy of a response |
| `invalidate_key(key)` | Remove one entry |
| `clear()` | Flush all entries |
| `stats` | Returns `CacheStats(hits, misses, size)` |

---

### Semantic Cache

Embeds the query and compares against stored embeddings using cosine similarity. If any stored query is ≥ `threshold` similar, the cached answer is returned — no API call needed. You wire in any embedding function you like (your RAG embedder, OpenAI embeddings, etc.).

Entries are partitioned by **scope**: the kit only compares against queries asked with the same `cache_namespace`, model, system prompt, history, tools and generation parameters, so a cached English answer is never served to a French prompt or to another tenant. The query is embedded once per miss, and in `achat()` the embedding and search run in a worker thread so the event loop is not blocked. Search is a linear scan, so keep `max_size` in the low thousands.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.cache import SemanticCache

# Wire in any embedding function: Callable[[str], list[float]]
def my_embedder(text: str) -> list[float]:
    resp = gpt.Chat(model="gpt-4o").embed(
        gpt.EmbeddingConfig(texts=[text])
    )
    return resp.vectors[0].embedding

kit = gpt.Chat(
    model="gpt-4o",
    default_prompt=prompt,
    semantic_cache=SemanticCache(
        embed_fn=my_embedder,
        similarity_threshold=0.95,   # 95 % cosine similarity → cache hit
        max_size=512,
        ttl_seconds=1800,
    ),
)

r1 = kit.chat(gpt.ChatConfig(user_message="What is the capital of France?"))
print(r1.content)
# "The capital of France is Paris."

# Semantically equivalent — slightly different phrasing
r2 = kit.chat(gpt.ChatConfig(user_message="Which city is the capital of France?"))
print(r2.content)
# "The capital of France is Paris."   ← cache hit, cosine sim ≥ 0.95

stats = kit.semantic_cache.stats
print(stats)
# CacheStats(hits=1, misses=1, size=1, hit_rate=50.0%)
```

**`SemanticCache` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `embedder` | `Callable[[str], list[float]]` | required | Any function that returns a float vector for a text |
| `threshold` | `float` | `0.95` | Minimum cosine similarity (0.0–1.0) to declare a hit |
| `max_size` | `int` | `512` | Max entries before LRU eviction. `0` = unlimited |
| `ttl_seconds` | `float \| None` | `None` | Seconds before an entry expires. `None` = never |

> **Tip:** You can use the RAG embedders directly: `from ractogateway.rag.embedders import OpenAIEmbedder` — call `embedder.embed([text])` and return `result[0]`.

---

### Cost-Aware Routing

Set `model="auto"` and provide a `CostAwareRouter` with an ordered tier list. Each incoming message receives a complexity score (0–100) based on estimated token length and keyword analysis. The router picks the **first tier** whose `max_score` covers the score — so simple messages go to cheap models automatically.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.routing import CostAwareRouter, RoutingTier

# Define tiers sorted cheapest → most capable (ascending max_score)
router = CostAwareRouter(tiers=[
    RoutingTier(model="gpt-4o-mini", max_score=30),   # short / simple
    RoutingTier(model="gpt-4o",      max_score=70),   # medium complexity
    RoutingTier(model="o3-mini",     max_score=100),  # long / complex (catch-all)
])

kit = gpt.Chat(
    model="auto",            # ← triggers routing
    default_prompt=prompt,
    router=router,
)

# Short, simple question → score ~10 → routes to gpt-4o-mini
r1 = kit.chat(gpt.ChatConfig(user_message="What is 2+2?"))
print(r1.content)
# "4"
# Routed to: gpt-4o-mini   (cheapest tier)

# Long, technical question → score ~65 → routes to gpt-4o
r2 = kit.chat(gpt.ChatConfig(
    user_message=(
        "Explain the difference between RLHF, DPO, and PPO in the context of "
        "fine-tuning large language models for instruction following."
    )
))
print(r2.content)
# "RLHF (Reinforcement Learning from Human Feedback) is..."
# Routed to: gpt-4o

# Check which model was actually used
print(r2.raw.model)
# "gpt-4o"
```

**Works identically with Google and Anthropic kits:**

```python
from ractogateway import anthropic_developer_kit as claude
from ractogateway.routing import CostAwareRouter, RoutingTier

router = CostAwareRouter(tiers=[
    RoutingTier(model="claude-haiku-4-5-20251001", max_score=40),
    RoutingTier(model="claude-sonnet-4-6",         max_score=100),
])

kit = claude.Chat(model="auto", default_prompt=prompt, router=router)
```

**`RoutingTier` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | required | Provider model identifier for this tier |
| `max_score` | `int` | `100` | Inclusive upper-bound complexity score (0–100). Last tier should always be `100` |

**Routing score algorithm:**

| Signal | Weight | Notes |
| --- | --- | --- |
| Token estimate | up to 60 pts | `len(text) // 4` tokens, saturates at 400 tokens |
| Keyword hits | up to 40 pts | Matches against 25 complexity keywords (e.g. `"analyze"`, `"compare"`, `"optimize"`) |

---

### Token Truncation

Automatically trims conversation history when it approaches the model's context limit. Uses a sliding-window strategy: always keeps the first `keep_first_n` messages (system context) and the last `keep_last_n` messages (recent context), dropping the middle.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.truncation import TokenTruncator, TruncationConfig

truncator = TokenTruncator(TruncationConfig(
    keep_first_n=2,       # always keep the 2 oldest history messages
    keep_last_n=8,        # always keep the 8 most recent messages
    safety_margin=512,    # reserve 512 tokens for the completion
))

kit = gpt.Chat(model="gpt-4o", default_prompt=prompt, truncator=truncator)

# Build a very long history (simulating a long conversation)
history = [
    gpt.Message(role=gpt.MessageRole.USER,      content=f"Question {i}")
    for i in range(200)
]

# The truncator silently trims history before sending to the API
response = kit.chat(gpt.ChatConfig(
    user_message="Summarize our conversation.",
    history=history,   # 200 messages — would overflow context without truncation
))
print(response.content)
# "Our conversation covered Questions 0 through 199..."
# History was automatically trimmed to fit within the context window.
```

**`TruncationConfig` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `max_context_tokens` | `int \| None` | `None` | Override context limit. `None` = auto-detect from model name |
| `keep_first_n` | `int` | `2` | History messages always kept from the start |
| `keep_last_n` | `int` | `6` | History messages always kept from the end |
| `safety_margin` | `int` | `512` | Token buffer reserved for the completion |
| `token_counter` | `Callable[[str], int] \| None` | `None` | Custom token counter. `None` = `len(text) // 4` approximation |

**Built-in context limits (auto-detected by model name):**

| Model | Context tokens |
| --- | --- |
| `gpt-4o`, `gpt-4o-*` | 128,000 |
| `gpt-4-turbo*` | 128,000 |
| `gpt-4` | 8,192 |
| `gpt-3.5-turbo` | 16,385 |
| `gemini-2.0-flash*` | 1,048,576 |
| `gemini-1.5-pro*` | 2,097,152 |
| `claude-*` (opus, sonnet, haiku) | 200,000 |

**Exact token counting with tiktoken (OpenAI models):**

```python
import tiktoken
from ractogateway.truncation import TokenTruncator, TruncationConfig

enc = tiktoken.encoding_for_model("gpt-4o")

truncator = TokenTruncator(TruncationConfig(
    token_counter=lambda text: len(enc.encode(text)),   # exact count
    keep_first_n=2,
    keep_last_n=10,
))
```

Install tiktoken: `pip install ractogateway[cache]`

---

### Batch Processing

Submit thousands of non-urgent requests using provider Batch APIs at approximately **50 % of standard API cost**. Jobs are processed asynchronously — you submit, poll for completion, then retrieve results.

#### OpenAI Batch Processor

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway import RactoPrompt
from ractogateway.batch import OpenAIBatchProcessor, BatchItem

prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user's question briefly.",
    constraints=["Be concise."],
    tone="Friendly",
    output_format="text",
)

processor = OpenAIBatchProcessor(
    model="gpt-4o-mini",
    default_prompt=prompt,
)

# Build your batch
items = [
    BatchItem(custom_id="q1", user_message="What is the capital of France?"),
    BatchItem(custom_id="q2", user_message="What is 2 + 2?"),
    BatchItem(custom_id="q3", user_message="Explain Python decorators in one sentence."),
]

# Submit and block until complete (poll every 60 s, timeout 24 h)
results = processor.submit_and_wait(items, prompt=prompt)

for r in results:
    if r.ok:
        print(f"{r.custom_id}: {r.response.content}")
    else:
        print(f"{r.custom_id}: ERROR — {r.error}")

# Output:
# q1: The capital of France is Paris.
# q2: 4
# q3: A decorator is a function that wraps another function to extend its behavior without modifying it.
```

**Fine-grained control (submit → poll → fetch separately):**

```python
# 1. Submit — returns immediately
job = processor.submit_batch(items, prompt=prompt)
print(job.job_id)      # "batch_abc123"
print(job.status)      # BatchStatus.IN_PROGRESS
print(job.created_at)  # 1740000000.0  (Unix timestamp)

# 2. Poll until done
import time
while True:
    job = processor.poll_status(job.job_id)
    print(job.status)  # BatchStatus.IN_PROGRESS / FINALIZING / COMPLETED
    if job.status.value == "completed":
        break
    time.sleep(60)

# 3. Fetch results
results = processor.get_results(job.job_id)
```

**Async variant:**

```python
import asyncio

async def run():
    results = await processor.asubmit_and_wait(
        items,
        prompt=prompt,
        poll_interval_s=30.0,   # check every 30 s
    )
    for r in results:
        print(r.custom_id, r.response.content if r.ok else r.error)

asyncio.run(run())
```

#### Anthropic Batch Processor

```python
from ractogateway import anthropic_developer_kit as claude
from ractogateway.batch import AnthropicBatchProcessor, BatchItem

processor = AnthropicBatchProcessor(
    model="claude-haiku-4-5-20251001",   # cheapest Claude model
    default_prompt=prompt,
)

items = [
    BatchItem(custom_id="task1", user_message="Summarize quantum computing in 2 sentences."),
    BatchItem(custom_id="task2", user_message="List 3 benefits of exercise."),
]

results = processor.submit_and_wait(items)

for r in results:
    if r.ok:
        print(f"[{r.custom_id}] {r.response.content}")
    else:
        print(f"[{r.custom_id}] FAILED: {r.error}")

# Output:
# [task1] Quantum computing uses quantum mechanics principles like superposition and
#         entanglement to perform computations far beyond classical computers' reach.
#         It promises breakthroughs in cryptography, drug discovery, and optimization.
# [task2] 1. Improves cardiovascular health  2. Boosts mood  3. Increases energy levels
```

**`BatchItem` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `custom_id` | `str` | required | Your identifier for this request (returned in results) |
| `user_message` | `str` | required | The user turn content |
| `temperature` | `float` | `0.0` | Sampling temperature |
| `max_tokens` | `int` | `4096` | Max completion tokens |
| `extra` | `dict` | `{}` | Provider-specific pass-through parameters |

**`BatchResult` fields:**

| Field | Type | Description |
| --- | --- | --- |
| `custom_id` | `str` | Your identifier from `BatchItem` |
| `response` | `LLMResponse \| None` | Parsed response (populated on success) |
| `error` | `str \| None` | Error message (populated on failure) |
| `ok` | `bool` | `True` if the request succeeded |
| `raw` | `Any` | Unmodified provider result object |

**`BatchStatus` values:**

| Value | Description |
| --- | --- |
| `PENDING` | Job created, not yet submitted |
| `IN_PROGRESS` | Provider is processing |
| `FINALIZING` | OpenAI is preparing results |
| `COMPLETED` | All results available |
| `FAILED` | Job failed |
| `EXPIRED` | Job expired before completion |
| `CANCELLING` | Cancellation in progress |
| `CANCELLED` | Job was cancelled |

---

### Combining All Optimizations

All four middleware features can be stacked on the same kit. The pipeline runs in this order on every `chat()` / `achat()` call:

```text
TokenTruncator → ExactMatchCache → SemanticCache → CostAwareRouter → API call → write caches
```

Cache hits short-circuit the pipeline — if an exact or semantic match is found, the API call and router are never invoked.

```python
import tiktoken
from ractogateway import openai_developer_kit as gpt, RactoPrompt
from ractogateway.cache import ExactMatchCache, SemanticCache
from ractogateway.routing import CostAwareRouter, RoutingTier
from ractogateway.truncation import TokenTruncator, TruncationConfig

# --- Embedding function (reuse your RAG embedder or any provider) ---
embed_kit = gpt.Chat(model="gpt-4o")

def embedder(text: str) -> list[float]:
    return embed_kit.embed(gpt.EmbeddingConfig(texts=[text])).vectors[0].embedding

# --- Token counter (exact, via tiktoken) ---
enc = tiktoken.encoding_for_model("gpt-4o")

# --- Build the fully optimized kit ---
prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user's question clearly and concisely.",
    constraints=["Never fabricate facts."],
    tone="Friendly",
    output_format="text",
)

kit = gpt.Chat(
    model="auto",                         # cost-aware routing enabled
    default_prompt=prompt,

    exact_cache=ExactMatchCache(          # identical-request cache
        max_size=2048,
        ttl_seconds=3600,                 # 1 h
    ),
    semantic_cache=SemanticCache(         # near-duplicate cache
        embed_fn=embedder,
        similarity_threshold=0.95,
        max_size=512,
        ttl_seconds=1800,                 # 30 min
    ),
    router=CostAwareRouter(tiers=[        # complexity-based model routing
        RoutingTier(model="gpt-4o-mini", max_score=30),
        RoutingTier(model="gpt-4o",      max_score=100),
    ]),
    truncator=TokenTruncator(TruncationConfig(
        token_counter=lambda t: len(enc.encode(t)),
        keep_first_n=2,
        keep_last_n=8,
        safety_margin=512,
    )),
)

# First call — cache miss, router picks cheapest model
r1 = kit.chat(gpt.ChatConfig(user_message="What is Python?"))
print(r1.content)
# "Python is a high-level, interpreted programming language..."
# → exact cache miss, semantic cache miss, routed to gpt-4o-mini

# Identical call — exact cache hit, 0 ms, $0.00
r2 = kit.chat(gpt.ChatConfig(user_message="What is Python?"))
print(r2.content)
# "Python is a high-level, interpreted programming language..."
# → exact cache HIT

# Semantically equivalent phrasing — semantic cache hit
r3 = kit.chat(gpt.ChatConfig(user_message="Can you explain what Python is?"))
print(r3.content)
# "Python is a high-level, interpreted programming language..."
# → semantic cache HIT (cosine sim ≥ 0.95)

# Print combined stats
print("Exact cache:", kit.exact_cache.stats)
# Exact cache: CacheStats(hits=1, misses=1, size=1, hit_rate=50.0%)

print("Semantic cache:", kit.semantic_cache.stats)
# Semantic cache: CacheStats(hits=1, misses=1, size=1, hit_rate=50.0%)
```

**Combined savings summary:**

| Scenario | Without optimization | With optimization |
| --- | --- | --- |
| 1,000 identical queries | 1,000 API calls | 1 API call + 999 cache hits |
| 1,000 semantically similar queries | 1,000 API calls | ~1–5 API calls + 995–999 cache hits |
| Mixed complexity (80 % simple) | 1,000 × expensive model | 800 × cheap model + 200 × expensive model |
| 10,000 non-urgent tasks | 10,000 standard calls | 10,000 batch calls (~50 % cost) |

---

```text
src/ractogateway/
├── __init__.py                          # Top-level: RactoPrompt, ToolRegistry, kits, RAG, fine-tuning
├── py.typed                             # PEP 561 typed package marker
│
├── _models/                             # Shared Pydantic input/output models
│   ├── chat.py                          #   ChatConfig, Message, MessageRole
│   ├── stream.py                        #   StreamChunk, StreamDelta
│   └── embedding.py                     #   EmbeddingConfig, EmbeddingResponse, EmbeddingVector
│
├── prompts/                             # RACTO Prompt Engine
│   └── engine.py                        #   RactoPrompt, RactoFile, compile(), to_messages()
│
├── finetune/                            # Multimodal Fine-Tuning Pipeline
│   ├── dataset.py                       #   RactoTrainingMessage, RactoTrainingExample, RactoDataset
│   ├── openai_tuner.py                  #   OpenAIFineTuner
│   ├── gemini_tuner.py                  #   GeminiFineTuner
│   └── anthropic_tuner.py               #   AnthropicFineTuner
│
├── tools/                               # Tool Registry
│   └── registry.py                      #   @tool decorator, ToolRegistry, ToolSchema, ParamSchema
│
├── gateway/                             # Low-Level Gateway
│   └── runner.py                        #   Gateway (wraps any BaseLLMAdapter)
│
├── adapters/                            # Internal provider adapters (Adapter Pattern)
│   ├── base.py                          #   BaseLLMAdapter ABC, LLMResponse, FinishReason, ToolCallResult
│   ├── openai_kit.py                    #   OpenAILLMKit
│   ├── google_kit.py                    #   GoogleLLMKit
│   └── anthropic_kit.py                 #   AnthropicLLMKit
│
├── openai_developer_kit/                # OpenAI Developer Kit (import as gpt)
│   └── kit.py                           #   OpenAIDeveloperKit (Chat alias)
│
├── google_developer_kit/                # Google Developer Kit (import as gemini)
│   └── kit.py                           #   GoogleDeveloperKit (Chat alias)
│
├── anthropic_developer_kit/             # Anthropic Developer Kit (import as claude)
│   └── kit.py                           #   AnthropicDeveloperKit (Chat alias)
│
├── redis/                               # Redis Infrastructure (pip install ractogateway[redis])
│   ├── _models.py                       #   RateLimitConfig, ChatMemoryConfig
│   ├── exact_cache.py                   #   RedisExactCache (drop-in for ExactMatchCache)
│   ├── rate_limiter.py                  #   RedisRateLimiter (fleet-wide sliding window, atomic Lua)
│   └── chat_memory.py                   #   RedisChatMemory (sliding-window conversation history)
│
├── celery/                              # Celery Task Queue (pip install ractogateway[celery])
│   ├── _models.py                       #   TaskStatus, TaskResult, RetryConfig
│   └── worker.py                        #   RactoCeleryWorker (generate, ingest_document, parallel_batch)
│
└── rag/                                 # RAG Pipeline
    ├── pipeline.py                      #   RactoRAG
    ├── _models/                         #   Document, Chunk, ChunkMetadata, RetrievalResult, RAGResponse
    ├── readers/                         #   TextReader, HtmlReader, PdfReader, WordReader, SpreadsheetReader, ImageReader, FileReaderRegistry
    ├── chunkers/                        #   FixedChunker, RecursiveChunker, SentenceChunker, SemanticChunker
    ├── processors/                      #   TextCleaner, Lemmatizer, ProcessingPipeline
    ├── embedders/                       #   OpenAIEmbedder, GoogleEmbedder, VoyageEmbedder
    └── stores/                          #   InMemoryVectorStore, ChromaStore, FAISSStore, Pinecone, Qdrant, Weaviate, Milvus, PGVector
```

### Design Principles

- **Lazy provider imports** — `openai`, `google-genai`, and `anthropic` SDKs are only imported when you instantiate a kit. `import ractogateway` never fails due to a missing optional dependency.
- **Pydantic everywhere** — Every input is a validated model. Every output is a typed model. No `dict[str, Any]` at the API boundary.
- **Composition over inheritance** — Developer kits compose internal adapters rather than extending them, keeping the public API clean.
- **Sync + async parity** — Every method has both a synchronous and asynchronous variant.
- **Provider-agnostic tool schemas** — Define tools once, use them with any provider. Internal adapters handle the translation.
- **Auto-JSON parsing** — Response content is automatically stripped of markdown code fences and JSON is parsed — no `json.loads()` needed.

---

## MCP (Model Context Protocol)

RactoGateway includes first-class MCP support for serving tools, consuming remote tools, and running automatic tool loops with OpenAI, Gemini, or Claude kits.

### MCP Components

| Component | What it does |
| --- | --- |
| `RactoMCPServer` | Exposes a `ToolRegistry` as an MCP server (`stdio`, `streamable-http` or `sse`). |
| `RactoMCPClient` | Connects to one MCP server and calls tools. |
| `MCPMultiClient` | Connects to multiple MCP servers and merges tools. |
| `MCPSession` | Keeps one connection open, so the server remembers the caller. |
| `MCPContext` | Injected into tools: session, user, memory, call count, progress. |
| `MCPServerSettings` | Timeout, concurrency, rate limit, error masking, stateless mode. |
| `MCPAgent` | Runs `LLM -> tool -> continue` loops automatically. |
| `MCPClientConfig` | Transport config (`stdio`, `sse`, `streamable-http`), HTTP `headers`, `timeout`. |
| `MCPServerConfig` | Server metadata (`name`, `description`, `version`). |
| `MCPToolResult` | Normalized tool result (`content`, `is_error`, `structured_content`). |

### 1) Build an MCP server (stdio)

```python
from ractogateway import ToolRegistry
from ractogateway.mcp import RactoMCPServer

registry = ToolRegistry()

@registry.register
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

server = RactoMCPServer.from_registry(registry, name="math-tools")
server.run(transport="stdio")  # blocks; for subprocess MCP clients
```

#### Input (Server Tool Call)

```json
{"tool": "add", "arguments": {"a": 7, "b": 5}}
```

#### Output (Server Tool Result)

```text
12
```

### 2) Connect and call a tool (sync one-shot)

```python
from ractogateway.mcp import MCPClientConfig, RactoMCPClient

config = MCPClientConfig(
    transport="stdio",
    command="python",
    args=["-m", "my_package.math_server"],
)

client = RactoMCPClient(config)
result = client.call_tool_sync("add", {"a": 20, "b": 22})

print(result.content)
print(result.is_error)
```

#### Output (Sync Client Call)

```text
42
False
```

### 3) Convert MCP tools to `ToolRegistry` and use with any kit

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.mcp import MCPClientConfig, RactoMCPClient

config = MCPClientConfig(
    transport="stdio",
    command="python",
    args=["-m", "my_package.weather_server"],
)

registry = RactoMCPClient(config).to_registry_sync()
# In async code:
#     async with RactoMCPClient(config) as client:
#         registry = await client.to_registry()

kit = gpt.Chat(model="gpt-4o")
response = kit.chat(
    gpt.ChatConfig(
        user_message="What is weather in Tokyo?",
        tools=registry,
        auto_execute_tools=True,  # run the MCP tools and continue to a final answer
    )
)
print(response.content)
```

#### Input (Tool-Converted Registry)

```text
What is weather in Tokyo?
```

#### Output (Registry Chat Example)

```text
Tokyo weather is 26C and clear skies.
```

### 4) Merge multiple MCP servers

```python
import asyncio

from ractogateway.mcp import MCPClientConfig, MCPMultiClient

configs = [
    MCPClientConfig(transport="stdio", command="python", args=["-m", "pkg.math_server"]),
    MCPClientConfig(transport="sse", url="http://localhost:8001/sse"),
]

async def main() -> None:
    async with MCPMultiClient(configs) as multi:
        tools = await multi.list_tools()
        print([t.name for t in tools])

        result = await multi.call_tool("add", {"a": 2, "b": 3})
        print(result.content)

asyncio.run(main())
```

#### Output (Merged Servers Example)

```text
['add', 'search_docs', 'weather']
5
```

### 5) Run `MCPAgent` (automatic tool loop)

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.mcp import MCPAgent, MCPClientConfig

kit = gpt.Chat(model="gpt-4o")
configs = [
    MCPClientConfig(
        transport="stdio",
        command="python",
        args=["-m", "my_package.math_server"],
    )
]

agent = MCPAgent.from_mcp(kit, configs, max_turns=6)
response = agent.run(gpt.ChatConfig(user_message="What is 45 + 55?"))
print(response.content)
```

#### Input (MCPAgent Prompt)

```text
What is 45 + 55?
```

#### Output (MCPAgent Example)

```text
45 + 55 = 100.
```

### HTTP server mode (streamable HTTP or SSE)

`streamable-http` is the current MCP HTTP transport; `sse` is the older one.
A bind other than `127.0.0.1` needs a token:

```python
from ractogateway import ToolRegistry
from ractogateway.mcp import RactoMCPServer

registry = ToolRegistry()

@registry.register
def ping() -> str:
    return "pong"

server = RactoMCPServer.from_registry(registry, name="network-tools")
server.run(transport="streamable-http", host="0.0.0.0", port=8000, auth_token="change-me")
```

Endpoints: `http://localhost:8000/mcp` (`streamable-http`) or `http://localhost:8000/sse` (`sse`).

```python
from ractogateway.mcp import MCPClientConfig

config = MCPClientConfig(
    transport="streamable-http",
    url="http://localhost:8000/mcp",
    headers={"Authorization": "Bearer change-me"},
    timeout=30,
)
```

### Important notes

- Use `pip install ractogateway[mcp]` for MCP core support.
- Use `pip install ractogateway[mcp-sse]` when running an HTTP server transport.
- MCP SDK 1.x (1.30+) and 2.x are both supported.
- `@server.tool`, `@server.resource` and `@server.prompt`, user memory, run-once calls and production settings: see the [MCP guide](docs/guide/mcp.md).
- stdio servers receive only a safe subset of your environment. Pass the keys a server needs with `env={...}`.
- Sync helpers (`*_sync`) should not be called inside a running event loop.

---

## Redis Infrastructure

Three production-ready utilities that replace or complement the built-in in-process modules when running across **multiple servers**. All three require only `pip install ractogateway[redis]` — no other configuration.

| Class | What it does | Replaces |
| --- | --- | --- |
| `RedisExactCache` | Distributed response cache — shared across every server in your fleet | `ExactMatchCache` (in-process only) |
| `RedisRateLimiter` | Fleet-wide token-budget rate limiting per user ID (fixed one-minute window, atomic Lua check-and-consume; bursts up to 2x at a window boundary) | Custom per-server solutions |
| `RedisChatMemory` | Sliding-window conversation history in a Redis List | In-memory `dict` approaches |

```bash
pip install ractogateway[redis]
```

---

### RedisExactCache — Distributed Response Cache

A **drop-in replacement** for `ExactMatchCache` with an identical public API. Swap it in wherever `ExactMatchCache` is accepted — including all developer-kit `exact_cache=` parameters — without changing any other code.

The cache is stored in Redis, so every server in your fleet reads from and writes to the same shared store. Responses cached by one replica are instantly available to all others.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.redis import RedisExactCache

cache = RedisExactCache(
    url="redis://localhost:6379/0",
    ttl_seconds=3600,    # entries expire after 1 hour
)

# Wire it in exactly like ExactMatchCache — nothing else changes
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt, exact_cache=cache)

config = gpt.ChatConfig(user_message="What is the capital of France?")

r1 = kit.chat(config)
print(r1.content)
# "The capital of France is Paris."   ← Redis miss, API call made

r2 = kit.chat(config)
print(r2.content)
# "The capital of France is Paris."   ← Redis hit, $0.00, < 1 ms

# Works identically on a second server replica — cache is shared
stats = cache.stats
print(stats.hit_rate)   # 0.5
```

**`RedisExactCache` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `url` | `str` | `"redis://localhost:6379/0"` | Redis connection URL. Ignored when `client` is provided |
| `client` | `redis.Redis \| None` | `None` | Pre-built Redis client (useful for connection-pool sharing or mocking) |
| `ttl_seconds` | `float \| None` | `None` | Entry TTL passed to Redis `SET EX`. `None` = never expire |
| `key_prefix` | `str` | `"ractogateway:exact"` | Redis key namespace — change to avoid collisions between apps |

**Methods (identical to `ExactMatchCache`):**

| Method | Description |
| --- | --- |
| `get(user_message, system_prompt, model, temperature, max_tokens)` | Returns `LLMResponse` on hit, `None` on miss |
| `put(user_message, system_prompt, model, temperature, max_tokens, response)` | Store a response in Redis |
| `invalidate(...)` | Remove one specific entry. Returns `True` if it was present |
| `clear()` | Delete all entries matching the key prefix (uses `SCAN`, not `KEYS *`) |
| `stats` | Returns `CacheStats(hits, misses, size)` — hits/misses are in-memory counters |

---

### RedisRateLimiter — Fleet-Wide Rate Limiting

Enforces a **token budget per user ID** across every server in your fleet simultaneously. It is a **fixed one-minute window**: check-and-increment runs as one Lua script, so concurrent requests on any number of workers can never push a window past its limit. Because windows are fixed, a caller can spend the full budget at the end of one minute and again at the start of the next (bursts up to 2x across a boundary). One Redis client and connection pool is reused per limiter.

```python
from ractogateway.redis import RedisRateLimiter, RateLimitConfig

limiter = RedisRateLimiter(
    url="redis://localhost:6379/0",
    config=RateLimitConfig(max_tokens_per_minute=5_000),
)

# In your request handler — call this before every LLM call:
user_id = "user_42"
estimated_tokens = 800   # rough estimate of prompt + expected response

if not limiter.check_and_consume(user_id, tokens=estimated_tokens):
    raise RuntimeError("Rate limit exceeded — try again in a minute.")

response = kit.chat(gpt.ChatConfig(user_message=user_request))

# Check remaining budget (e.g. to return in response headers):
remaining = limiter.get_remaining(user_id)
print(f"Tokens remaining this minute: {remaining}")
# Tokens remaining this minute: 4200
```

**`RedisRateLimiter` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `url` | `str` | `"redis://localhost:6379/0"` | Redis connection URL |
| `client` | `redis.Redis \| None` | `None` | Pre-built Redis client |
| `config` | `RateLimitConfig \| None` | `None` | Limit config — defaults applied when `None` |

**`RateLimitConfig` fields:**

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `max_tokens_per_minute` | `int` | `10_000` | Maximum LLM tokens a single user may consume per window |
| `window_seconds` | `float` | `60` | Window length (0.4.3) |
| `algorithm` | `"sliding" \| "fixed"` | `"sliding"` | Sliding log over the last `window_seconds` (0.4.3 default) or the old per-clock-minute counter |
| `key_prefix` | `str` | `"ractogateway:ratelimit"` | Redis key namespace |

**Methods:**

| Method | Returns | Description |
| --- | --- | --- |
| `check_and_consume(user_id, tokens=1)` | `bool` | `True` = request allowed (tokens consumed). `False` = budget exceeded (no tokens consumed) |
| `get_remaining(user_id)` | `int` | Remaining token budget for the current minute |
| `reset(user_id)` | `None` | Delete all rate-limit keys for a user (admin / testing) |

**Key format:** `"{key_prefix}:{user_id}:{unix_minute}"` — keys auto-expire after 60 seconds.

---

### RedisChatMemory — Sliding-Window Conversation History

Stores the last *N* message pairs per conversation in a Redis List. The history is shared across servers, survives rolling deployments, and is instantly accessible to both web servers and background workers.

```python
from ractogateway.redis import RedisChatMemory, ChatMemoryConfig

memory = RedisChatMemory(
    url="redis://localhost:6379/0",
    config=ChatMemoryConfig(
        max_turns=20,         # keep last 20 turns (40 messages)
        ttl_seconds=1800,     # conversations expire after 30 min of inactivity
    ),
)

conv_id = "conv_session_abc123"

# Append messages as the conversation progresses:
memory.append(conv_id, "user", "What is the capital of France?")
memory.append(conv_id, "assistant", "The capital of France is Paris.")
memory.append(conv_id, "user", "And what is its population?")

# Retrieve history to pass into the kit:
history = memory.get_history(conv_id)
# → [
#     {"role": "user",      "content": "What is the capital of France?"},
#     {"role": "assistant", "content": "The capital of France is Paris."},
#     {"role": "user",      "content": "And what is its population?"},
#   ]

print(memory.count(conv_id))   # 3

# Pass history into a ChatConfig:
response = kit.chat(gpt.ChatConfig(
    user_message="Compare it to Tokyo.",
    history=[gpt.Message(**m) for m in history],
))

# Clear when session ends:
memory.clear(conv_id)
```

**`RedisChatMemory` parameters:**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `url` | `str` | `"redis://localhost:6379/0"` | Redis connection URL |
| `client` | `redis.Redis \| None` | `None` | Pre-built Redis client |
| `config` | `ChatMemoryConfig \| None` | `None` | Memory config — defaults applied when `None` |

**`ChatMemoryConfig` fields:**

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `max_turns` | `int` | `10` | Max conversation turns to keep. Stores up to `max_turns * 2` messages |
| `ttl_seconds` | `float \| None` | `None` | TTL refreshed on every `append()`. `None` = no expiry |
| `key_prefix` | `str` | `"ractogateway:memory"` | Redis key namespace — one List per `conversation_id` |

**Methods:**

| Method | Returns | Description |
| --- | --- | --- |
| `append(conversation_id, role, content)` | `None` | Add a message and trim to `max_turns * 2`. Refreshes TTL |
| `get_history(conversation_id)` | `list[dict[str, str]]` | All stored messages as `[{"role": ..., "content": ...}, ...]` |
| `clear(conversation_id)` | `None` | Delete the conversation from Redis |
| `count(conversation_id)` | `int` | Number of messages stored |

---

### Production Pattern — Combining Redis Utilities

All three utilities share the same Redis connection URL and complement each other. A typical production setup wires them together at the application level:

```python
from ractogateway import openai_developer_kit as gpt, RactoPrompt
from ractogateway.redis import (
    RedisExactCache,
    RedisRateLimiter,
    RedisChatMemory,
    RateLimitConfig,
    ChatMemoryConfig,
)

REDIS_URL = "redis://your-redis-host:6379/0"

# --- Shared infrastructure ---
cache = RedisExactCache(url=REDIS_URL, ttl_seconds=3600)
limiter = RedisRateLimiter(
    url=REDIS_URL,
    config=RateLimitConfig(max_tokens_per_minute=10_000),
)
memory = RedisChatMemory(
    url=REDIS_URL,
    config=ChatMemoryConfig(max_turns=20, ttl_seconds=1800),
)

# --- Kit with distributed cache ---
prompt = RactoPrompt(
    role="You are a helpful assistant.",
    aim="Answer the user's question clearly.",
    constraints=["Never fabricate facts."],
    tone="Friendly",
    output_format="text",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt, exact_cache=cache)


# --- Request handler (e.g. FastAPI endpoint) ---
def handle_request(user_id: str, conv_id: str, user_message: str) -> str:
    # 1. Enforce rate limit before touching the LLM
    if not limiter.check_and_consume(user_id, tokens=500):
        raise RuntimeError(f"Rate limit exceeded. Remaining: {limiter.get_remaining(user_id)}")

    # 2. Load conversation history from Redis
    history = memory.get_history(conv_id)

    # 3. Call the kit (distributed cache checked automatically)
    response = kit.chat(gpt.ChatConfig(
        user_message=user_message,
        history=[gpt.Message(**m) for m in history],
    ))

    # 4. Persist the new turn back to Redis
    memory.append(conv_id, "user", user_message)
    memory.append(conv_id, "assistant", response.content or "")

    return response.content or ""
```

**What happens on every request:**

| Step | Action | Cost if cached |
| --- | --- | --- |
| Rate limit check | `INCRBY + EXPIRE` in Redis pipeline | < 1 ms |
| History load | `LRANGE` on Redis List | < 1 ms |
| Exact cache lookup | `GET` in Redis | < 1 ms — API call skipped entirely |
| LLM API call | Only if cache miss | Full cost + latency |
| History save | `RPUSH + LTRIM + EXPIRE` pipeline | < 1 ms |

---

## Celery Task Queue

`RactoCeleryWorker` is the background-task layer for long-running and retry-prone workflows.
It supports:

- Never-fail LLM generation with exponential-backoff retries.
- Background RAG ingestion (`read -> chunk -> embed -> store`) on worker nodes.
- Parallel fan-out inference with Celery `group()`.

Install:

```bash
pip install ractogateway[celery]
```

### Never-Fail LLM Generation

```python
# tasks.py (must be importable by BOTH app process and Celery workers)
from celery import Celery
from ractogateway import openai_developer_kit as gpt, RactoPrompt
from ractogateway.celery import RactoCeleryWorker, RetryConfig

prompt = RactoPrompt(
    role="You are a concise assistant.",
    aim="Answer clearly.",
    constraints=["Never fabricate facts."],
    tone="Professional",
    output_format="text",
)

celery_app = Celery(
    "ractogateway",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0",
)
kit = gpt.Chat(model="gpt-4o", default_prompt=prompt)

worker = RactoCeleryWorker(
    celery_app,
    kit=kit,
    retry_config=RetryConfig(max_retries=3, initial_delay_s=2.0),
)

handle = worker.generate("Summarize this meeting transcript.")
result = worker.wait(handle.id, timeout_s=60.0)

print(result.status)
print(result.ok)
print(result.result["content"] if result.result else result.error)
```

#### Input (Generation Task)

```text
Summarize this meeting transcript.
```

#### Output (Generation Example)

```text
TaskStatus.SUCCESS
True
The meeting reviewed Q1 metrics and finalized two hiring decisions...
```

### Background Document Ingestion

```python
from celery import Celery
from ractogateway import openai_developer_kit as gpt, RactoRAG
from ractogateway.celery import RactoCeleryWorker
from ractogateway.rag.embedders import OpenAIEmbedder
from ractogateway.rag.stores import ChromaStore

celery_app = Celery(
    "ractogateway",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0",
)

kit = gpt.Chat(model="gpt-4o")
rag = RactoRAG(
    vector_store=ChromaStore(collection="docs", path="./db"),
    embedder=OpenAIEmbedder(model="text-embedding-3-large"),
    llm_kit=kit,
)

worker = RactoCeleryWorker(celery_app, kit=kit, rag=rag)

job = worker.ingest_document("./docs/policy.pdf", source="policy_v1")
status = worker.wait(job.id, timeout_s=180.0)

print(status.status)
print(len(status.result) if status.result else status.error)
```

#### Output (Ingestion Example)

```text
TaskStatus.SUCCESS
42
```

### Parallel Batch Inference

```python
from celery import Celery
from ractogateway import openai_developer_kit as gpt
from ractogateway.batch import BatchItem
from ractogateway.celery import RactoCeleryWorker

celery_app = Celery(
    "ractogateway",
    broker="redis://localhost:6379/0",
    backend="redis://localhost:6379/0",
)
kit = gpt.Chat(model="gpt-4o-mini")
worker = RactoCeleryWorker(celery_app, kit=kit)

group_result = worker.parallel_batch(
    [
        BatchItem(custom_id="q1", user_message="What is Python?"),
        BatchItem(custom_id="q2", user_message="What is Redis?"),
    ]
)

results = worker.wait_parallel(group_result, timeout_s=120.0)
for r in results:
    print(r.task_id, r.status, r.ok)
```

#### Output (Parallel Batch Example)

```text
e4c7... TaskStatus.SUCCESS True
7ad3... TaskStatus.SUCCESS True
```

### RetryConfig — Exponential Backoff Policy

`RetryConfig` controls transient-failure retries in Celery tasks.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `max_retries` | `int` | `3` | Retry attempts after first failure |
| `initial_delay_s` | `float` | `2.0` | Delay before first retry |
| `backoff_factor` | `float` | `2.0` | Delay multiplier per retry |
| `max_delay_s` | `float` | `300.0` | Upper bound for retry delay |

Delay formula used by worker tasks:

```text
delay = min(initial_delay_s * backoff_factor**attempt, max_delay_s)
```

With defaults: `2s -> 4s -> 8s` (then retries are exhausted).

### Worker Startup

Because Celery workers run in separate processes, the module that instantiates
`RactoCeleryWorker` must be imported by the worker process.

```bash
celery -A tasks.celery_app worker --loglevel=info
```

---

## Environment Variables

| Variable | Provider | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI | API key — used when `api_key` is not passed to the constructor |
| `GEMINI_API_KEY` | Google | API key — used when `api_key` is not passed to the constructor |
| `ANTHROPIC_API_KEY` | Anthropic | API key — used when `api_key` is not passed to the constructor |
| `HF_TOKEN` | Hugging Face | Token for the Inference API (optional for public models) |
| AWS credential chain | Amazon Bedrock | `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`, `AWS_PROFILE`, or an instance role |
| `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` | Azure OpenAI | Used by `get_kit("azure/<deployment>")` (0.4.0) |
| `GROQ_API_KEY`, `MISTRAL_API_KEY`, `DEEPSEEK_API_KEY`, `XAI_API_KEY`, `OPENROUTER_API_KEY`, `TOGETHER_API_KEY`, `FIREWORKS_API_KEY`, `PERPLEXITY_API_KEY`, `CEREBRAS_API_KEY` | OpenAI-compatible presets | Used by `get_kit("<provider>/<model>")` (0.4.0); `ractogateway providers` lists them |
| `RACTOGATEWAY_ALLOW_PRIVATE_URLS` | Agent HTTP tool / video downloads | Set to `1` to allow private and loopback addresses |

---

## Contributing

Contributions are welcome. Please open an issue first to discuss what you'd like to change.

```bash
# Clone and install in development mode
git clone https://github.com/IAMPathak2702/RactoGateway.git
cd RactoGateway
pip install -e ".[dev]"

# Run tests
pytest

# Lint and format
ruff check src/ tests/
ruff format src/ tests/

# Type checking
mypy src/
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.

Copyright 2026 Ved Prakash Pathak

---

## Author

### Ved Prakash Pathak

- GitHub: [@IAMPathak2702](https://github.com/IAMPathak2702)
- Email: [vp.ved.vpp@gmail.com](mailto:vp.ved.vpp@gmail.com)

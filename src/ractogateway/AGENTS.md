# Using RactoGateway: guide for AI coding agents

This file ships inside the `ractogateway` package. It tells coding assistants how to
write correct code with the library. Version: 0.5.1. Full docs:
https://ractogateway.readthedocs.io (complete text: https://ractogateway.readthedocs.io/llms-full.txt).

## What it is

One Python SDK for OpenAI, Anthropic Claude, Google Gemini, Amazon Bedrock, Ollama and
Hugging Face. Every provider kit takes the same `ChatConfig` and returns the same
`LLMResponse`. It also includes structured outputs, tool calling, streaming,
embeddings, RAG, prebuilt pipelines (SQL analyst, classifier, video, agent) and
production modules (cache, routing, truncation, Redis, Celery, Kafka, MCP, telemetry).

## Install

```bash
pip install "ractogateway[openai]"      # or [anthropic], [google], [bedrock], [ollama], [huggingface], [all]
pip install "ractogateway[rag]"         # RAG readers; [rag-all] for every store/embedder
pip install "ractogateway[pipelines]"   # SQL / classifier / video / agent pipelines
```

## Canonical pattern

```python
from pydantic import BaseModel
from ractogateway import RactoPrompt
from ractogateway import openai_developer_kit as gpt   # also: anthropic_developer_kit as claude,
                                                       # google_developer_kit as gemini,
                                                       # bedrock_developer_kit as bedrock,
                                                       # ollama_developer_kit as local,
                                                       # huggingface_developer_kit as hf

class Answer(BaseModel):
    text: str
    confidence: float

prompt = RactoPrompt(
    role="You are a concise assistant.",        # required
    aim="Answer the user's question.",          # required
    constraints=["Do not invent facts."],       # required, at least one
    tone="Neutral",                             # required
    output_format=Answer,                       # required: "text" | "json" | "markdown" | a BaseModel CLASS
)

kit = gpt.Chat(model="gpt-4o")                  # credentials from env (OPENAI_API_KEY)
response = kit.chat(gpt.ChatConfig(user_message="Why is the sky blue?", prompt=prompt,
                                   response_model=Answer))
text = response.content                         # str
data = Answer.model_validate(response.parsed)   # parsed is a validated dict
```

Every kit has `chat`, `achat`, `stream`, `astream`, `embed`, `aembed` (Anthropic has no
embeddings). The Bedrock kit also has `generate_image`, `rerank`, `list_models`.

## Facts agents get wrong

| Wrong | Right |
| --- | --- |
| `RactoPrompt(output=...)`, `RactoPrompt(task=...)`, `RactoPrompt(instructions=...)` | Fields are `role`, `aim`, `constraints`, `tone`, `output_format` (+ optional `context`, `examples`, `anti_hallucination`) |
| `response.text` | `response.content` |
| `kit.complete(...)`, `kit.generate(...)`, `kit.chat("hi")` | `kit.chat(ChatConfig(user_message="hi"))` |
| `output_format=Answer()` (instance) | `output_format=Answer` (the class) |
| `rag.query(q).answer` used as a string | `rag.query(q).answer.content` (`answer` is an `LLMResponse`) |
| `from ractogateway.openai import ...` | `from ractogateway import openai_developer_kit as gpt` |
| `Chat(model="auto")` without a router | `Chat(model="auto", router=CostAwareRouter([RoutingTier(...)]))` |
| Passing `temperature` and expecting it on reasoning models | It is dropped automatically for o-series / GPT-5+ and Claude 4.6+/5.x; use `reasoning_effort` |
| `thinking_budget` on Claude 5.x / Gemini 3 | Ignored there; use `reasoning_effort="low"…"max"` |
| `prompt.constraints.append("x")` | `prompt.add_constraint("x")` (validated, deduplicated, respects `lock()`) |
| Dropping every constraint | A prompt must keep at least one; use `set_constraints([...])` or `replace_constraint` |

## Common tasks

```python
# Provider switch: same config, different kit
from ractogateway import anthropic_developer_kit as claude
claude.Chat(model="claude-sonnet-5-5").chat(claude.ChatConfig(user_message="Hi", prompt=prompt))

# Claude via a cloud platform
claude.Chat(platform="bedrock", client_kwargs={"aws_region": "us-east-1"})   # also "vertex", "foundry"

# Amazon Bedrock (Nova, Claude, Llama, Mistral, ...): AWS credential chain
from ractogateway import bedrock_developer_kit as bedrock
bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1")

# Streaming
for chunk in kit.stream(gpt.ChatConfig(user_message="Write a haiku")):
    print(chunk.delta.text, end="")             # chunk.is_final, chunk.usage, chunk.accumulated_text

# Multi-turn
from ractogateway.openai_developer_kit import Message, MessageRole
kit.chat(gpt.ChatConfig(user_message="And in French?",
                        history=[Message(role=MessageRole.USER, content="Say hello"),
                                 Message(role=MessageRole.ASSISTANT, content="Hello!")]))

# Tools
from ractogateway import ToolRegistry, tool
registry = ToolRegistry()

@tool(registry)
def get_weather(city: str) -> str:
    """Return the weather for a city."""
    return "sunny"

kit.chat(gpt.ChatConfig(user_message="Weather in Pune?", tools=registry, auto_execute_tools=True))

# Reasoning
claude.Chat().chat(claude.ChatConfig(user_message="...", native_thinking=True, reasoning_effort="high"))
# -> response.thinking holds the reasoning text where the provider exposes it

# Images / files
from ractogateway import RactoFile
kit.chat(gpt.ChatConfig(user_message="Describe this", attachments=[RactoFile.from_path("a.png")]))

# Embeddings
from ractogateway.openai_developer_kit import EmbeddingConfig
vectors = kit.embed(EmbeddingConfig(texts=["a", "b"])).vectors   # each has .embedding

# Editing a prompt per request (copy, so a shared prompt is untouched)
per_request = prompt.with_constraint("Answer in French.", when=user_locale == "fr")
prompt.lock()                                   # in-place edits now raise PromptLockedError
```

## RAG

```python
from ractogateway.rag import RactoRAG
from ractogateway.rag.embedders import OpenAIEmbedder
from ractogateway.rag.stores import InMemoryVectorStore        # Chroma, FAISS, Pinecone, Qdrant, ...

rag = RactoRAG(vector_store=InMemoryVectorStore(), embedder=OpenAIEmbedder(),
               llm_kit=gpt.Chat(model="gpt-4o"))
rag.ingest("report.pdf")                        # or rag.ingest_dir("./docs", pattern="**/*.md")
result = rag.query("What were Q3 revenues?", top_k=5)
print(result.answer.content, len(result.sources))

# No embeddings / vector DB: BM25 page index
from ractogateway.rag.page_index import PageIndexRAG
pages = PageIndexRAG(llm_kit=gpt.Chat())
pages.ingest("manual.pdf")
print(pages.query("How do I reset it?").answer.content)
```

## Pipelines

```python
from ractogateway.pipelines import (AgentPipeline, ListClassifierPipeline,
                                    SQLAnalystPipeline, VideoProcessorPipeline)

ListClassifierPipeline(kit=kit, options=["Billing", "Technical"]).run("Card charged twice")

SQLAnalystPipeline(kit=kit, allowed_tables=["orders"], safe_mode=True).run(
    user_query="Top 5 products by revenue", connection_string="sqlite:///shop.db")
# result.sql_query, result.answer, result.error

AgentPipeline(kit=kit, tools=[get_weather], max_steps=6).run("Plan my day in Pune")
# result.final_answer, result.steps, result.stop_reason
```

## Production options (every kit)

`default_prompt=`, `exact_cache=ExactMatchCache()`, `semantic_cache=`,
`router=CostAwareRouter([...])` with `model="auto"`, `truncator=TokenTruncator(...)`,
`tracer=RactoTracer(...)` (OpenTelemetry), `metrics=GatewayMetricsMiddleware()` (Prometheus).
Redis versions: `ractogateway.redis.RedisExactCache`, `RedisRateLimiter`, `RedisChatMemory`.

Caches key on the whole request. In multi-user apps always pass
`ChatConfig(cache_namespace=f"user:{user_id}")`; requests with history, tools or
attachments are not cached without a namespace. `use_cache=False` skips caching.
Hits have `response.cache_hit == True` and `cost_usd == 0.0`.
`response.usage` / `cost_usd` / `provider_calls` sum every validation retry and tool turn.
Structured output raises `ResponseModelValidationError` when required fields stay
missing; `allow_autofill=True` opts into placeholders for str/list/dict fields only
(listed in `response.autofilled_fields`).

## Gateway features (0.4.0)

```python
import ractogateway as rg
from ractogateway import FallbackKit, GuardedKit, RetryPolicy, SpendBudget
from ractogateway.guardrails import PIIRedactor, PromptInjectionGuard

kit = rg.get_kit("anthropic/claude-sonnet-5-5", retry=RetryPolicy(max_attempts=3))
rg.chat("groq/llama-3.3-70b-versatile", "Hi")      # kwargs split into ChatConfig / kit args
kit = FallbackKit(["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"])   # same methods as a kit
kit = GuardedKit(kit, guardrails=[PIIRedactor(), PromptInjectionGuard()], budget=SpendBudget(5.0))
kit.chat(rg.ChatConfig(user_message="...", prompt_caching=True), user_id="alice")
# response.cost_usd (None when the model is unknown), response.model,
# response.usage["cache_read_tokens"]
```

- Hugging Face ids need the prefix: `hf/meta-llama/Llama-3.2-3B-Instruct`.
- `GuardrailViolation`, `BudgetExceededError` and `AllProvidersFailedError` are `RactoGatewayError`s.
- Server: `ractogateway serve --model alias=a/b,c/d --api-key KEY` (extra `[server]`); no tool calling through the proxy.
  Only aliases are served unless `--allow-any-model`; a non-local `--host` needs `--api-key`.
- `SpendBudget` reserves the highest cost for `max_tokens` before each call and refuses a call
  that does not fit (`allow_overshoot=True`: one call may go over). It settles against the
  call's real usage, caps in-flight holds per user (`max_in_flight=16`,
  `TooManyInFlightError`) and expires stale holds (`hold_ttl_seconds=900`).
- Unknown model prices: one policy, `SpendBudget(unknown_price="max_known" | "reject" |
  UnknownPricePolicy("fixed", usd))`. `unknown_cost_usd=` / `strict_unknown_price=` are
  deprecated (warn; removed in 0.6.0). Telemetry reports unknown cost as `None`.
- `FallbackKit` falls back only on provider failures (timeouts, 429, 5xx, auth) and has a
  circuit breaker (`breaker_threshold=5`, `breaker_cooldown=30.0`). All retry layers in
  one request share `retry_budget=` (an int or `lambda: RetryBudget(n, max_wait_seconds=s)`).
- Gemini embeddings default to `gemini-embedding-2` (3,072 dimensions); not compatible with
  vectors from older models.
- Ollama: `local.Chat(model=..., num_ctx=8192)` sets the context window (memory use grows with it).
- `SemanticCache(embed_fn=..., index="auto")` searches a vector index (NumPy/FAISS).
- `RedisRateLimiter` is a sliding window by default (`RateLimitConfig(window_seconds=60,
  algorithm="sliding" | "fixed")`).
- `AadhaarNumber` (Pydantic type, masked when dumped; `context={"reveal_pii": True}` for the
  digits) and checksum helpers in `ractogateway.identifiers`.
- `SQLAnalystPipeline` blocks row generators (`generate_series` ...) unless
  `allow_set_returning_sql=True`.
- Deprecations warn with `RactoGatewayDeprecationWarning`; policy: docs/guide/versioning.md.
- Agents: `make_agent_tool(agent, "ask_x", "what it does")`;
  `AgentPipeline(..., checkpoint_store=FileCheckpointStore(dir))`, `run(goal, run_id=...)`, `resume(run_id)`.

## MCP (0.5.0)

```python
from ractogateway.mcp import (MCPAgent, MCPClientConfig, MCPContext, MCPServerSettings,
                              MCPSession, RactoMCPServer)

server = RactoMCPServer("shop", settings=MCPServerSettings(tool_timeout=30, rate_limit_per_minute=120))

@server.tool                                    # also @server.resource("orders://{id}"), @server.prompt
def add_to_cart(item: str, ctx: MCPContext) -> int:   # ctx is injected, hidden from clients
    """Add an item to this session's cart."""
    cart = ctx.state.setdefault("cart", [])     # per session; ctx.user_state is per user
    cart.append(item)
    return len(cart)                            # ctx.call_number: 1 on the first call, 2 on the second

server.run("streamable-http", auth_tokens={"token-a": "alice"})   # or "stdio" (default), "sse"

cfg = MCPClientConfig(transport="streamable-http", url="http://127.0.0.1:8000/mcp",
                      headers={"Authorization": "Bearer token-a"}, timeout=30)
with MCPSession(cfg) as session:                # one connection, so the server remembers you
    session.call_tool("add_to_cart", {"item": "pen"}, idempotency_key="cart-1")   # safe to retry
    MCPAgent(kit, session.to_registry()).run(gpt.ChatConfig(user_message="Buy a pen"))
```

- `list_tools_sync()` returns schemas only. For kits and `MCPAgent` use `to_registry_sync()`
  (new connection per call) or `MCPSession(cfg).to_registry()`.
- `call_tool()` returns `MCPToolResult(is_error=True)` on tool failure; registry callables raise
  `MCPToolError`. An unreachable server raises `ConnectionError`.
- Over HTTP, clients get a general message instead of exception text
  (`MCPServerSettings(mask_errors=False)` sends it). `MCPClientConfig.timeout` is 60 s by default.
- Server memory is per process: lost on restart, not shared between workers.
- stdio servers get a safe subset of the environment; pass API keys with `env={...}`.

## Security defaults (0.3.0)

- `SQLAnalystPipeline` only runs single read-only `SELECT`/`WITH`/`VALUES` statements and
  enforces `allowed_tables`, `blocked_columns` and `mask_columns` on the generated SQL.
  With sqlglot (in `[pipelines-sql]`) it also rejects catalogs, `version()`/`pg_*` calls,
  `WITH RECURSIVE` (`allow_recursive_sql=True`) and cartesian joins; `statement_timeout_s=30`.
  Still connect with a read-only database user.
- `auto_execute_tools=True` sends tool results back as native provider tool messages,
  labelled untrusted. Tool arguments are validated against the function signature first.
- Prices: `RACTOGATEWAY_PRICE_TABLE=/path/prices.json` overrides the built-in table.
- The agent HTTP tool and video URL downloads refuse private/loopback addresses unless
  `RACTOGATEWAY_ALLOW_PRIVATE_URLS=1`.
- `RactoMCPServer.run("sse" | "streamable-http")` binds `127.0.0.1`; remote binds need
  `auth_token=`, `auth_tokens=` or `token_verifier=`.
- `FAISSStore.load()` refuses pickle files unless `allow_pickle=True`.
- Errors: `RactoGatewayError` > `RactoGatewayAuthError`, `RactoGatewayTimeoutError`,
  `RactoGatewayAPIError` (> `RactoGatewayRateLimitError`, `RactoGatewayConnectionError`);
  `ResponseModelValidationError` when structured output fails.

Find this file in an installed environment with:
`python -c "import ractogateway, pathlib; print(pathlib.Path(ractogateway.__file__).with_name('AGENTS.md'))"`

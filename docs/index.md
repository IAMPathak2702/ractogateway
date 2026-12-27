# RactoGateway

**One Python package for production-grade AI development.**

> **0.5.1 (repair release):** streaming and embeddings work on every kit, `SpendBudget`
> holds its limit, Ollama gets `num_ctx`, and Gemini embeddings move to a new model that
> needs stored data to be embedded again. See [What's new in 0.5.1](guide/whats_new_0_5_1.md).
>
> **0.5.0 (MCP release):** every MCP transport works on SDK 1.x and 2.x, servers remember
> callers, resent requests run once, and `RactoMCPServer` gains decorators, resources,
> prompts and production limits. See [What's new in 0.5.0](guide/whats_new_0_5_0.md).
>
> **0.4.3 (hardening release):** budgets settle against real usage with one rule for
> unpriced models, one retry budget per request, a sliding-window rate limiter, a vector
> index for the semantic cache, row-generator blocking in the SQL guard, an Aadhaar type,
> and a hardened core with a [stability and deprecation policy](guide/versioning.md).
> Releases are signed and ship SBOMs. See [What's new in 0.4.3](guide/whats_new_0_4_3.md).
>
> **0.4.2 (stability release):** caches keep users apart, costs add up across retries and
> tool turns, budgets hold under load, the HTTP gateway is locked down by default, and
> structured output never invents values. See [What's new in 0.4.2](guide/whats_new_0_4_2.md)
> for the short upgrade checklist.
>
> **New in 0.4.0:** the [gateway layer](guide/gateway.md): one-string model selection,
> retries, cross-provider fallback, `cost_usd` on every response, prompt caching,
> guardrails, spend budgets, an OpenAI-compatible HTTP proxy (`ractogateway serve`) and a
> CLI; plus multi-agent handoffs and resumable agent runs.
>
> **New in 0.3.0:** the [Amazon Bedrock kit](guide/bedrock.md), Claude on Bedrock / Vertex AI / Foundry,
> [editable prompts](guide/prompt_engine.md), a unified `reasoning_effort` setting, and
> [security hardening](guide/security.md) (some defaults changed).

RactoGateway is a unified AI SDK that gives you one clean interface for OpenAI,
Google Gemini, Anthropic Claude, Amazon Bedrock, Ollama (local), and HuggingFace. It combines
prompt engineering, strict Pydantic validation, tool calling, streaming,
embeddings, fine-tuning, RAG, and production infrastructure in one library.

## Why RactoGateway?

Every LLM provider has a different SDK, request format, response structure, and
tool-calling schema. Production AI systems often turn into glue code and brittle
parsers.

RactoGateway solves this by providing:

- `RactoPrompt` (RACTO) for structured prompting with anti-hallucination guardrails.
- Six unified developer kits: OpenAI (`gpt`), Google (`gemini`), Anthropic (`claude`), Amazon Bedrock (`bedrock`), Ollama (`local`), HuggingFace (`hf`).
- Editable, lockable prompts: `add_constraint`, `drop_constraint`, `set_role`, `set_output_format`, conditional `when=`.
- One `reasoning_effort` setting mapped to every provider's reasoning controls.
- Strict typed models for input/output and robust response validation.
- Unified tool calling via `ToolRegistry`.
- Typed streaming chunks and async support across providers.
- End-to-end retrieval with `RactoRAG` plus vectorless `PageIndexRAG`.
- Turn-key workflows: `SQLAnalystPipeline`, `ListClassifierPipeline`, `VideoProcessorPipeline`, `AgentPipeline`.
- Email intelligence with `RactoMailKit` for grounded mailbox search, memory, and DAG orchestration.
- Production controls: exact cache, semantic cache, routing, truncation, batch.
- Gateway layer (0.4.0): `"provider/model"` strings, retries, cross-provider fallback, `cost_usd` on every response, prompt caching, guardrails, spend budgets, an OpenAI-compatible HTTP proxy and a CLI.
- Ops modules for Redis, Celery, Kafka, MCP, and telemetry.

### Use-Case Map

| Use case | Typical friction | How RactoGateway helps |
| --- | --- | --- |
| Build chat/API assistants | Provider SDK drift and response shape mismatch | One `ChatConfig` + one `LLMResponse` model across providers |
| Return strict JSON for automation | Markdown fenced JSON and schema drift | `RactoPrompt(output_format=YourModel)` embeds schema and enforces shape |
| Add tools into workflows | Different function-calling formats per vendor | Register Python tools once with `ToolRegistry` |
| Build RAG assistants | Stitching readers/chunkers/embedders/stores manually | `RactoRAG` handles ingest -> retrieve -> generate |
| Search and reason over email | Mailboxes are fragmented and hard to query reliably | `RactoMailKit` adds grounded search, citations, saved searches, and workflow primitives |
| Keep costs predictable | Duplicate calls and oversized model usage | Cache + routing + truncation + batch controls |
| Operate on multiple servers | In-memory cache/memory does not scale | Redis modules for distributed cache, memory, and rate limits |
| Run long jobs safely | Request-thread failures and retries | `RactoCeleryWorker` for retries and background execution |

### Why It Stands Different

| Dimension | Typical approach | RactoGateway approach | Practical impact |
| --- | --- | --- | --- |
| Provider support | Rebuild when switching SDK | Same mental model across providers | Faster migration and multi-provider strategy |
| Prompt reliability | Ad-hoc prompt strings | Structured RACTO prompts | More consistent outputs |
| Output safety | Manual `json.loads` parsing | Typed validation + normalized responses | Fewer runtime failures |
| Tool integration | Vendor-specific tool payloads | Single `ToolRegistry` abstraction | Less integration code |
| RAG delivery | Many separate libraries | One orchestrator with pluggable parts | Faster production rollout |
| Scale and operations | Infra bolted on later | Redis/Celery/Kafka/MCP first-class modules | Better reliability and throughput |

### Platform Architecture

RactoGateway is designed as one composable stack rather than disconnected helper utilities:

| Layer | Core modules | What you get |
| --- | --- | --- |
| Prompt and output control | `RactoPrompt`, `RactoFile` | Structured prompts (RACTO), anti-hallucination guardrails, deterministic output shape |
| Multi-provider chat | `openai_developer_kit`, `google_developer_kit`, `anthropic_developer_kit`, `bedrock_developer_kit`, `ollama_developer_kit`, `huggingface_developer_kit` | One mental model across cloud and local LLM providers |
| Tool execution | `ToolRegistry`, `tool` decorator | Define Python tools once and execute them through a provider-agnostic interface |
| Structured response safety | `response_model` support + strict validation | Typed results instead of brittle raw JSON parsing |
| Retrieval pipeline | `RactoRAG`, `PageIndexRAG`, readers/chunkers/embedders/stores | Ingest -> retrieve -> generate for document-grounded answers |
| Mail intelligence | `ractogateway.mail` | Multi-connector sync, grounded email search, saved searches, V7/V8 helpers |
| Turn-key workflows | `SQLAnalystPipeline`, `ListClassifierPipeline`, `VideoProcessorPipeline`, `AgentPipeline` | Complete domain workflows with sync and async variants |
| Cost and performance controls | exact cache, semantic cache, routing, truncation, batch | Lower spend, lower latency, and better throughput |
| Production operations | Redis, Celery, Kafka, MCP, telemetry | Distributed memory/cache/rate-limits, background jobs, streaming, and observability |

## End-to-End Pipeline in Practice

Use the library as a composable delivery pipeline instead of isolated API calls:

1. Define behavior with `RactoPrompt` (role, aim, constraints, tone, output).
2. Choose any provider kit (`gpt`, `gemini`, `claude`, `bedrock`, `local`, or `hf`).
3. Call `chat()` / `stream()` / `embed()` with typed config models.
4. Optionally attach tools via `ToolRegistry` for function execution.
5. Optionally add retrieval with `RactoRAG` or `PageIndexRAG`.
6. Optionally move to prebuilt pipelines for SQL analytics, classification, video intelligence, or agentic loops.
7. Add production controls (cache, routing, truncation, batch, Redis, Celery).
8. Observe and operate with telemetry, Kafka integration, and MCP interoperability.

## Pipeline Catalog

| Pipeline | Input | Output | Typical use case |
| --- | --- | --- | --- |
| `SQLAnalystPipeline` | Natural language question + DB connection | SQL, result tables, narrative answer, optional chart | BI copilots, operations reporting, analytics assistants |
| `ListClassifierPipeline` | User text + controlled options list | Single/multi label, confidence, optional reasoning | Ticket routing, intent detection, workflow triage |
| `VideoProcessorPipeline` | Video path/URL/YouTube/bytes | Transcript, frame analysis, section summaries, optional RAG storage | Lecture indexing, training content QA, media intelligence |
| `RactoMailKit` | Normalized email connectors | Grounded answers, references, saved searches, and V8 DAG support | Mailbox intelligence, vendor follow-up, audit search |
| `AgentPipeline` | Goal + tools | Multi-step tool traces + final answer | ReAct-style automation, tool-driven agents, research workflows |

## Real-World Use Cases (Implementation Blueprints)

The examples below show how teams use RactoGateway as a full delivery stack,
not just a chat wrapper.

| Scenario | Primary modules | What ships to production |
| --- | --- | --- |
| Customer support copilot | `ListClassifierPipeline`, `ToolRegistry`, `RactoRAG`, Redis modules | Auto-routing, grounded answers, strict response schema, low-latency cached replies |
| BI and data analyst assistant | `SQLAnalystPipeline`, `RactoPrompt`, typed models | Natural language to SQL, safe query execution, markdown answer, optional charts |
| Internal knowledge assistant | `RactoRAG` or `PageIndexRAG`, `RactoPrompt` | Policy and SOP answers grounded on private docs with source-aware retrieval |
| Video intelligence pipeline | `VideoProcessorPipeline`, optional RAG store | Transcript + frame analysis + summary, then searchable knowledge base from videos |
| Email intelligence workflow | `RactoMailKit`, `MockMailConnector`, `RactoDAG` | Grounded email Q&A, multi-mailbox search, saved searches, and typed DAG runs |
| Agentic back-office automation | `AgentPipeline`, `ToolRegistry`, `MCP`, Celery | Multi-step tool execution with bounded steps, retries, and background orchestration |

### 1) Customer Support Copilot (SaaS)

**Business goal:** Reduce first-response time while keeping answers accurate and auditable.

**Typical stack:**

1. Route incoming tickets with `ListClassifierPipeline`.
2. Use `ToolRegistry` for account lookup, billing state, and CRM actions.
3. Ground responses with `RactoRAG` over help-center and policy docs.
4. Enforce structured outputs with `response_model` (no free-form drift).
5. Run Redis cache + memory + rate limit for multi-server deployments.

```python
from pydantic import BaseModel
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import ListClassifierPipeline
from ractogateway.redis import RedisExactCache

class SupportReply(BaseModel):
    route: str
    reply: str
    escalate: bool

classifier = ListClassifierPipeline(
    kit=gpt.Chat(model="gpt-4o-mini"),
    options=["Billing", "Technical Support", "Account", "Sales"],
)
ticket = "My invoice is wrong and payment failed"
route = classifier.run(ticket).first or "Billing"
print("Predicted route:", route)

kit = gpt.Chat(
    model="gpt-4o",
    exact_cache=RedisExactCache(url="redis://localhost:6379/0", ttl_seconds=3600),
)
result = kit.chat(
    gpt.ChatConfig(
        user_message=(
            f"Customer ticket: {ticket}\n"
            f"Predicted team route: {route}\n"
            "Resolve this ticket with account-safe steps."
        ),
        response_model=SupportReply,
    )
)
parsed = result.parsed
print("Final route:", parsed.route)
print("Reply:", parsed.reply)
print("Escalate:", parsed.escalate)
```

```text
Predicted route: Billing
Final route: Billing
Reply: I can help with this billing issue. I will verify invoice line-items and retry payment safely.
Escalate: False
```

### 2) BI Analyst Copilot

**Business goal:** Let business teams ask plain-English data questions and get reliable answers.

**Typical stack:**

1. `SQLAnalystPipeline` for NL -> SQL -> execution -> analysis.
2. Read-only guardrails + `safe_mode=True` for operational safety.
3. Optional chart generation for dashboard-ready output.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import SQLAnalystPipeline

pipeline = SQLAnalystPipeline(kit=gpt.Chat(model="gpt-4o"), safe_mode=True)
result = pipeline.run(
    user_query="Top 10 products by revenue growth this quarter",
    connection_string="postgresql://user:pass@localhost:5432/warehouse",
)
print("SQL:", result.sql_query)
print("Answer:", result.answer)
```

```text
SQL: SELECT product_name, growth_pct FROM quarterly_growth ORDER BY growth_pct DESC LIMIT 10;
Answer: The top growth products this quarter are Product A, Product B, and Product C, led by strong repeat purchases.
```

### 3) Internal Knowledge Assistant (Policies, SOPs, Engineering Docs)

**Business goal:** Replace document hunt with grounded Q&A over private content.

**Typical stack:**

1. Ingest docs with `RactoRAG` (`pdf`, `docx`, `xlsx`, html, text).
2. Pick embedder + vector store based on your environment.
3. Use a strict prompt and retrieval filters for domain-safe answers.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.rag import RactoRAG
from ractogateway.rag.embedders import OpenAIEmbedder
from ractogateway.rag.stores import ChromaStore

rag = RactoRAG(
    vector_store=ChromaStore(collection="internal_docs", path="./db"),
    embedder=OpenAIEmbedder(model="text-embedding-3-large"),
    llm_kit=gpt.Chat(model="gpt-4o"),
)
rag.ingest_dir("./knowledge_base", pattern="**/*")
response = rag.query("What is our production incident escalation policy?", top_k=5)
print(response.answer.content)
```

```text
P1 incidents must be acknowledged within 5 minutes, incident commander assigned immediately, and stakeholder updates posted every 15 minutes until resolution.
```

### 4) Video Learning Intelligence

**Business goal:** Convert training recordings into searchable, reusable knowledge.

**Typical stack:**

1. `VideoProcessorPipeline` for frame dedup + transcription + visual analysis.
2. Generate sectioned summaries for quick comprehension.
3. Store outputs in RAG for downstream question answering.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import VideoProcessorPipeline, TranscriberBackend

video = VideoProcessorPipeline(
    kit=gpt.Chat(model="gpt-4o"),
    transcriber=TranscriberBackend.FASTER_WHISPER,
    generate_summary=True,
    safe_mode=True,
)
report = video.run("onboarding_session.mp4")
print(report.summary)
print("Sections:", len(report.sections))
```

```text
This onboarding covers architecture basics, deployment flow, and incident response ownership.
Sections: 6
```

### 5) Agentic Operations Automation

**Business goal:** Automate multi-step tasks (fetch data, reason, call tools, return final action plan).

**Typical stack:**

1. `AgentPipeline` with approved tool set (`SQL`, HTTP, RAG, custom Python tools).
2. `max_steps` and `safe_mode` for bounded execution.
3. Optional Celery for background and retry-safe execution.

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.pipelines import AgentPipeline

def get_inventory(sku: str) -> str:
    return f"SKU {sku}: 42 units in stock"

agent = AgentPipeline(
    kit=gpt.Chat(model="gpt-4o-mini"),
    tools=[get_inventory],
    max_steps=6,
    safe_mode=True,
)
result = agent.run("Check stock for SKU-4481 and suggest reorder action.")
print(result.final_answer)
print("Stop reason:", result.stop_reason)
```

```text
SKU-4481 has 42 units in stock. Recommend reorder trigger at 20 units with a purchase order draft prepared now.
Stop reason: finish_tool
```

### 6) Cost-Controlled Multi-Provider Delivery

**Business goal:** Keep quality high while controlling spend and avoiding vendor lock-in.

**Typical stack:**

1. Start with one prompt contract (`RactoPrompt`).
2. Switch provider kits without changing business logic.
3. Add `ExactMatchCache`, `SemanticCache`, and routing for cost-performance balance.
4. Use batch APIs for large offline workloads.

Result: one codebase, provider flexibility, and predictable cost envelopes as usage scales.

## Documentation Paths

- New to the library: start with [Installation](installation.md) and [Quick Start](quickstart.md).
- Upgrading from 0.5.0: read [What's new in 0.5.1](guide/whats_new_0_5_1.md).
- Upgrading from 0.4.3: read [What's new in 0.5.0](guide/whats_new_0_5_0.md).
- Upgrading from 0.4.2: read [What's new in 0.4.3](guide/whats_new_0_4_3.md).
- Upgrading from 0.4.0: read [What's new in 0.4.2](guide/whats_new_0_4_2.md) first.
- Building assistants and APIs: see [Developer Kits](guide/developer_kits.md), [Prompt Engine](guide/prompt_engine.md), and [Tools](guide/tools.md).
- Building retrieval systems: see [RAG](guide/rag.md), [Embeddings](guide/embeddings.md), [Mail](guide/mail.md), and [Pipelines](guide/pipelines.md).
- Running on AWS: see [Amazon Bedrock](guide/bedrock.md).
- Before going to production: read [Security](guide/security.md).
- Reliability, cost control and one URL for every provider: see [Gateway](guide/gateway.md).
- Running in production: see [Cache](guide/cache.md), [Routing](guide/routing.md), [Redis](guide/redis.md), [Celery](guide/celery.md), [Kafka](guide/kafka.md), and [MCP](guide/mcp.md).
- Improving LLM discoverability: see [LLM Discovery Guide](guide/llm_discovery.md) and root files `llms.txt`, `llms-full.txt`, and `robots.txt`.

```{toctree}
:maxdepth: 2
:caption: Getting Started

installation
quickstart
guide/whats_new_0_5_1
guide/whats_new_0_5_0
guide/whats_new_0_4_3
guide/whats_new_0_4_2
guide/versioning
```

```{toctree}
:maxdepth: 2
:caption: User Guide

guide/userguide
guide/llm_discovery
guide/prompt_engine
guide/developer_kits
guide/gateway
guide/bedrock
guide/ollama
guide/huggingface
guide/streaming
guide/tools
guide/embeddings
guide/chain_of_thought
guide/native_thinking
guide/finetune
guide/rag
guide/ractosearch
guide/evaluation
guide/pipelines
guide/batch
guide/cache
guide/routing
guide/truncation
guide/mcp
guide/redis
guide/celery
guide/kafka
guide/telemetry
guide/security
guide/changelogs
```

```{toctree}
:maxdepth: 3
:caption: API Reference

api/index
```

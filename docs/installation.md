# Installation

RactoGateway requires Python 3.10 or later. The current release is **0.5.1**.

## Core

```bash
pip install ractogateway
```

The OpenAI-compatible gateway server and `ractogateway serve` need the `[server]` extra (new in 0.4.0):

```bash
pip install "ractogateway[server]"
```

The core install includes `RactoPrompt`, the tool registry, caching, routing,
truncation and the classifier pipeline. Provider SDKs and heavier features are extras.

## LLM providers

```bash
pip install "ractogateway[openai]"
pip install "ractogateway[google]"
pip install "ractogateway[anthropic]"    # also Claude on Bedrock / Vertex AI / Foundry
pip install "ractogateway[bedrock]"      # Amazon Bedrock (boto3) — new in 0.3.0
pip install "ractogateway[ollama]"
pip install "ractogateway[huggingface]"
pip install "ractogateway[all]"          # every provider above
```

| Kit | Credentials |
| --- | --- |
| OpenAI | `OPENAI_API_KEY` |
| Google Gemini | `GEMINI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` (direct API); cloud credentials for `platform="bedrock" / "vertex" / "foundry"` |
| Amazon Bedrock | Standard AWS credential chain (env vars, `~/.aws`, SSO, instance role) |
| Ollama | None (local server) |
| Hugging Face | Optional `HF_TOKEN` |

## RAG

```bash
pip install "ractogateway[rag]"        # readers + NLP (in-memory store)
pip install "ractogateway[rag-all]"    # everything RAG
```

Individual RAG extras:

| Extra | Installs |
| --- | --- |
| `rag-pdf` | `pypdf` |
| `rag-word` | `python-docx` |
| `rag-excel` | `openpyxl` |
| `rag-image` | `pillow` |
| `rag-nlp` | `nltk` |
| `rag-chroma` | `chromadb` |
| `rag-faiss` | `faiss-cpu`, `numpy` |
| `rag-pinecone` | `pinecone` (formerly `pinecone-client`; uninstall that first) |
| `rag-qdrant` | `qdrant-client` |
| `rag-weaviate` | `weaviate-client` |
| `rag-milvus` | `pymilvus` |
| `rag-pgvector` | `psycopg2-binary`, `pgvector` |
| `rag-voyage` | `voyageai` |
| `rag-ocr-tesseract`, `rag-ocr-easy`, `rag-ocr-google`, `rag-ocr-aws`, `rag-ocr-azure`, `rag-ocr-pdf`, `rag-ocr-all` | OCR backends for `PageIndexRAG` |

## Pipelines

```bash
pip install "ractogateway[pipelines-sql]"        # SQLAnalystPipeline (pandas)
pip install "ractogateway[pipelines-sql-viz]"    # + Plotly charts
pip install "ractogateway[pipelines-sql-polars]" # Polars engine
pip install "ractogateway[pipelines-agent-http]" # AgentPipeline + safe HTTP tool
pip install "ractogateway[pipelines-video]"      # VideoProcessorPipeline
pip install "ractogateway[pipelines-video-full]" # + Whisper + yt-dlp
pip install "ractogateway[pipelines]"            # all pipelines
```

## Production infrastructure

```bash
pip install "ractogateway[cache]"          # tiktoken for exact token counts
pip install "ractogateway[redis]"          # distributed cache, rate limits, chat memory
pip install "ractogateway[celery]"
pip install "ractogateway[kafka]"
pip install "ractogateway[mcp-sse]"        # MCP server over HTTP (auth + Host/Origin checks)
pip install "ractogateway[server]"         # OpenAI-compatible gateway: ractogateway serve (0.4.0)
pip install "ractogateway[telemetry]"      # OpenTelemetry tracing
pip install "ractogateway[prometheus]"     # Prometheus metrics
pip install "ractogateway[observability]"  # telemetry + prometheus
pip install "ractogateway[mail]"
```

## Upgrading from 0.5.0

Gemini embeddings use a new default model, so stored vectors must be created again.
`SpendBudget` refuses calls whose estimated cost does not fit, MCP servers hide exception
text over HTTP, and MCP clients wait 60 seconds by default. Details:
{doc}`guide/whats_new_0_5_1`.

## Upgrading from 0.4.3

Remote MCP tool errors raise `MCPToolError`, `MCPAgent.arun()` limits each tool
call to 30 seconds by default, and tools send their whole docstring to the model
instead of its first line. Details:
{doc}`guide/whats_new_0_5_0`.

## Upgrading from 0.4.2

0.4.3 changes no defaults you must act on. `SpendBudget(unknown_cost_usd=...)`
and `strict_unknown_price=True` now warn (use `unknown_price=`), the Redis
rate limiter uses a sliding window, telemetry reports unknown costs as
`None`, and the SQL analyst blocks row generators such as `generate_series`
(`allow_set_returning_sql=True` to allow). Details: {doc}`guide/whats_new_0_4_3`.

## Upgrading from 0.4.0

0.4.2 is a stability and safety release. Most code works unchanged, but a few
defaults are now stricter:

- Structured output raises `ResponseModelValidationError` instead of filling
  missing fields (opt back in with `ChatConfig(allow_autofill=True)`).
- Multi-user apps should set `ChatConfig(cache_namespace=...)`; requests with
  history, tools or attachments are not cached without one.
- `ractogateway serve` refuses a public address without `--api-key`, and only
  accepts configured model aliases (`allow_any_model` is off).
- `SpendBudget` charges models that are missing from the price table.
- `RetryPolicy` no longer retries HTTP 409 / 425.

The full checklist, with examples: {doc}`guide/whats_new_0_4_2`.

## Upgrading from 0.3.x

0.4.0 adds features without removing any. Three behaviours changed:

- Anthropic `usage["prompt_tokens"]` now includes cache-read and cache-write
  tokens, like OpenAI and Gemini. Without prompt caching the numbers are the same.
- Exported OpenTelemetry spans are named `chat <model>` / `embeddings <model>`
  instead of `llm.chat` / `llm.embed`, and carry `gen_ai.*` attributes. The old
  name is in the `llm.span_name` attribute; update span-name filters in your
  tracing backend.
- HTTP 429 errors raise `RactoGatewayRateLimitError`, a subclass of
  `RactoGatewayAPIError`, so existing handlers still catch them.

`ractogateway` is now also a command (`ractogateway chat`, `serve`, `providers`,
`version`). See {doc}`guide/gateway`.

## Upgrading from 0.2.x

0.3.0 changes some defaults for security. Read the
[Security guide](guide/security.md#breaking-changes-in-030) before upgrading a
deployment that runs the MCP SSE server, the Prometheus exporter, `FAISSStore`
indexes saved by older versions, or the SQL analyst with `allowed_tables`.

Check the installed version:

```python
import ractogateway
print(ractogateway.__version__)   # 0.5.1
```

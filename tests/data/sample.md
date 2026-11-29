# RactoGateway — Complete Reference

> One Python package for all production-grade LLM solutions.

---

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Supported Providers](#supported-providers)
5. [RAG Pipeline](#rag-pipeline)

---

## Overview

**RactoGateway** is a unified AI SDK that gives you a single, clean interface to
OpenAI, Google Gemini, and Anthropic Claude — with built-in anti-hallucination
prompting, strict Pydantic validation, streaming, tool calling, embeddings,
fine-tuning, and a full RAG pipeline.

Key principles:
- **Provider-agnostic** — swap between OpenAI, Google, and Anthropic with one line
- **Pydantic everywhere** — all inputs and outputs are validated at runtime
- **RACTO principle** — structured prompts reduce hallucinations dramatically
- **Sync + async parity** — every method has both `sync()` and `async()` variants

---

## Installation

```bash
# Minimum
pip install ractogateway

# Full RAG pipeline
pip install "ractogateway[rag-all]"

# All providers
pip install "ractogateway[all]"
```

---

## Quick Start

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.prompts.engine import RactoPrompt

prompt = RactoPrompt(
    role="You are a helpful Python tutor.",
    aim="Explain Python concepts clearly.",
    constraints=["Use beginner-friendly language.", "Keep answers under 3 sentences."],
    tone="Warm and encouraging.",
    output_format="text",
)

kit = gpt.OpenAIDeveloperKit(model="gpt-4o-mini", default_prompt=prompt)
response = kit.chat(gpt.ChatConfig(user_message="What is a list comprehension?"))
print(response.content)
```

---

## Supported Providers

| Provider  | Kit Class               | Embeddings | Streaming |
|-----------|-------------------------|------------|-----------|
| OpenAI    | `OpenAIDeveloperKit`    | ✅          | ✅         |
| Google    | `GoogleDeveloperKit`    | ✅          | ✅         |
| Anthropic | `AnthropicDeveloperKit` | ❌          | ✅         |

---

## RAG Pipeline

The RAG subsystem includes:

- **Readers**: `TextReader`, `PdfReader`, `WordReader`, `SpreadsheetReader`,
  `ImageReader`, `HtmlReader`, `FileReaderRegistry`
- **Chunkers**: `FixedChunker`, `RecursiveChunker`, `SentenceChunker`, `SemanticChunker`
- **Processors**: `TextCleaner`, `Lemmatizer`, `ProcessingPipeline`
- **Embedders**: `OpenAIEmbedder`, `GoogleEmbedder`, `VoyageEmbedder`
- **Stores**: `InMemoryVectorStore`, `ChromaStore`, `FAISSStore`, `PineconeStore`,
  `QdrantStore`, `WeaviateStore`, `MilvusStore`, `PGVectorStore`

```python
from ractogateway.rag import RactoRAG
from ractogateway.rag.embedders import OpenAIEmbedder
from ractogateway.rag.stores import InMemoryVectorStore

rag = RactoRAG(
    embedder=OpenAIEmbedder(api_key="sk-..."),
    store=InMemoryVectorStore(),
)
rag.ingest("my_document.pdf")
results = rag.retrieve("How does authentication work?", top_k=3)
```

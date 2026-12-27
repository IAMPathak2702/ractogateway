# Embeddings

Generate vector embeddings via `OpenAIDeveloperKit`, `GoogleDeveloperKit`, or the RAG embedders.

## Multilingual and local embedders

All embedders live in `ractogateway.rag.embedders` and implement `BaseEmbedder`. That
gives you `embed` / `aembed` for documents and `embed_query` / `aembed_query` for
queries, so asymmetric models get the right prefix or input type automatically:
E5's `query:` / `passage:` prefixes, Cohere's `search_query` / `search_document`,
Jina's `retrieval.query` / `retrieval.passage`, Gemini's task types and Qwen3's
instruction prompt. They plug into `RactoRAG` and
[RactoSearch](ractosearch.md) unchanged.

### Run Hugging Face models locally

The model is downloaded once from Hugging Face and runs fully offline afterwards:

```python
from ractogateway.rag.embedders import (
    SentenceTransformerEmbedder, HuggingFaceLocalEmbedder, download_embedding_model,
)

emb = SentenceTransformerEmbedder("intfloat/multilingual-e5-small", device="auto")  # cuda → mps → cpu
emb.embed(["Bonjour le monde", "नमस्ते दुनिया", "你好，世界"])

# Any HF encoder or decoder embedding model via plain transformers
qwen = HuggingFaceLocalEmbedder("Qwen/Qwen3-Embedding-0.6B", pooling="last_token")

# Air-gapped machines: download first, then point at the folder
path = download_embedding_model("BAAI/bge-m3", cache_dir="./models")
offline = SentenceTransformerEmbedder(str(path), local_files_only=True)
```

Both local embedders support `revision=` pinning, `cache_folder` / `cache_dir`,
`local_files_only`, `trust_remote_code` (off by default), fp16 on GPU, batching,
`max_length` and `normalize`.

### Gemini: moving from `text-embedding-004`

Google shut that model down. `GoogleDeveloperKit` and `GoogleEmbedder` now default to
`gemini-embedding-2`, with 3,072 dimensions instead of 768. Old and new vectors cannot be
compared, so create a new collection and embed your documents again. The `google` preset
below stays on `gemini-embedding-001`, whose vectors are not compatible with
`gemini-embedding-2` either.

### Presets

```python
from ractogateway.rag.embedders import get_multilingual_embedder, list_multilingual_embedders

emb = get_multilingual_embedder("local-small")            # override anything: device="cpu", batch_size=64
```

| Preset | Model | Dims | Runs | Install |
|---|---|---|---|---|
| `local-small` | intfloat/multilingual-e5-small | 384 | local | `[rag-local-embed]` |
| `local-base` | intfloat/multilingual-e5-base | 768 | local | `[rag-local-embed]` |
| `local-large` | BAAI/bge-m3 | 1024 | local | `[rag-local-embed]` |
| `local-minilm` | paraphrase-multilingual-MiniLM-L12-v2 | 384 | local | `[rag-local-embed]` |
| `local-gte` | Alibaba-NLP/gte-multilingual-base | 768 | local | `[rag-local-embed]` |
| `local-qwen3` | Qwen/Qwen3-Embedding-0.6B | 1024 | local | `[rag-hf-embed]` |
| `local-transformers` | BAAI/bge-m3 (plain transformers) | 1024 | local | `[rag-hf-embed]` |
| `onnx` | intfloat/multilingual-e5-large (FastEmbed, CPU) | 1024 | local | `[rag-fastembed]` |
| `ollama` | bge-m3 | 1024 | local server | `[ollama]` |
| `hf-inference` | BAAI/bge-m3 (HF Inference / TEI) | 1024 | API | `[huggingface]` |
| `openai` | text-embedding-3-large | 3072 | API | `[openai]` |
| `cohere` / `cohere-v4` | embed-multilingual-v3.0 / embed-v4.0 | 1024 / 1536 | API | `[rag-cohere]` |
| `jina` | jina-embeddings-v3 | 1024 | API | `[rag-http-embed]` |
| `voyage` / `voyage-multilingual` | voyage-3.5 / voyage-multilingual-2 | 1024 | API | `[rag-voyage]` |
| `google` | gemini-embedding-001 | 3072 | API | `[google]` |
| `bedrock` / `bedrock-cohere` | titan-embed-text-v2 / cohere.embed-multilingual-v3 | 1024 | API | `[bedrock]` |
| `mistral` | mistral-embed | 1024 | API | `[rag-http-embed]` |

`pip install "ractogateway[rag-embed-all]"` installs every optional embedder dependency.

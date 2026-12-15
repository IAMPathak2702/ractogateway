# Caching

A cache remembers answers, so asking the same thing twice costs nothing the
second time. RactoGateway has two response caches you can plug into any
developer kit:

| Cache | Answers from memory when... | Example |
| --- | --- | --- |
| `ExactMatchCache` | the request is **identical** | "What is 2+2?" asked twice |
| `SemanticCache` | the question **means the same** | "Capital of France?" / "What's France's capital city?" |

Both are thread-safe, included in the base install and need no server. For a
cache shared by several processes, see {doc}`redis` (`RedisExactCache`).

## Exact Match Cache

```python
from ractogateway import openai_developer_kit as gpt
from ractogateway.cache import ExactMatchCache

kit = gpt.OpenAIDeveloperKit(
    model="gpt-4o",
    exact_cache=ExactMatchCache(max_size=1024, ttl_seconds=3600),
)

first = kit.chat(gpt.ChatConfig(user_message="What is 2+2?"))    # calls OpenAI
second = kit.chat(gpt.ChatConfig(user_message="What is 2+2?"))   # from the cache

print(second.cache_hit, second.cost_usd, second.provider_calls)  # True 0.0 0
```

`max_size` is how many answers to keep (the least recently used is dropped
first). `ttl_seconds` makes answers expire; `None` keeps them until evicted.

## Semantic Cache

`SemanticCache` turns each question into an embedding (a list of numbers)
and reuses an answer when a new question is close enough. You supply the
embedding function, so any embedding model works.

```python
from ractogateway.cache import SemanticCache

embedder = gpt.OpenAIDeveloperKit(embedding_model="text-embedding-3-small")

def embed(text: str) -> list[float]:
    # Any embedding model works: OpenAI, Google, a local model ...
    return embedder.embed(gpt.EmbeddingConfig(texts=[text])).vectors[0].embedding

kit = gpt.OpenAIDeveloperKit(
    model="gpt-4o",
    semantic_cache=SemanticCache(embed_fn=embed, similarity_threshold=0.92),
)
```

`similarity_threshold` runs from 0 to 1. Higher means stricter: `0.95`
(the default) only reuses answers for near-identical wording. Lower values
save more calls but risk answering a different question.

**Vector index.** Lookups search a per-scope vector index instead of
comparing the query with every stored entry in Python. `index="auto"` (the
default) uses NumPy when it is installed and a pure-Python index otherwise;
`index="faiss"` uses FAISS (`IndexFlatIP`). Measured on 5,000 cached entries
with 256-dimension embeddings: about 0.2 ms per lookup with NumPy and 53 ms
with the old pure-Python scan. You can also pass your own index factory
(`index=lambda dim: MyIndex(dim)`, an object with `add`, `remove`, `search`
and `__len__`). *New in 0.4.3.*

```python
cache = SemanticCache(embed_fn=embed, similarity_threshold=0.92, index="numpy")
```

## Using Both Together

```python
kit = gpt.OpenAIDeveloperKit(
    model="gpt-4o",
    exact_cache=ExactMatchCache(max_size=512),
    semantic_cache=SemanticCache(embed_fn=embed),
)
```

The exact cache is checked first (fast), then the semantic cache, then the
provider is called.

## What makes two requests "the same"?

The cache key covers **the whole request**, not just the last message:

- the model and the system prompt,
- the conversation history,
- the tools, attachments (by content hash) and `response_model`,
- generation settings such as `temperature` and `max_tokens`,
- `ChatConfig.cache_namespace` (see below).

If any of these differ, the requests do not share an answer. The semantic
cache follows the same rule: it only compares questions that were asked with
the same model, prompt, history and namespace.

## Multi-user apps: always set `cache_namespace`

Caches hold full model answers. In an app with many users, an answer written
for one user must never be shown to another. Put each request in the user's
(or tenant's) own namespace:

```python
config = gpt.ChatConfig(
    user_message="Summarise my last three orders",
    cache_namespace=f"user:{user.id}",     # or a tenant / conversation id
)
```

Requests share a cached answer only when their namespaces match. Leaving it
as `None` puts the request in one shared, global namespace, which is fine for
answers that do not depend on who is asking (FAQ bots, public docs).

## What is never cached

| Request or response | Why |
| --- | --- |
| Has history, tools or attachments, and **no** `cache_namespace` | These usually carry private context; without a namespace there is no safe way to share them |
| `ChatConfig(use_cache=False)` | You asked to skip the cache for this call |
| The answer stopped to call a tool | It is not a final answer |
| Structured output that was autofilled (`allow_autofill=True`) | It is a partial answer |

## What a cache hit looks like

A cached answer is a **copy**: changing it does not change what the cache
stores. It is marked so you can tell it apart from a live call:

| Field | On a cache hit |
| --- | --- |
| `response.cache_hit` | `True` |
| `response.cost_usd` | `0.0` (you paid nothing for this call) |
| `response.provider_calls` | `0` |
| `response.usage` | The original call's token counts, for reference |

Telemetry spans record `cache_hit="exact"` or `"semantic"` (see
{doc}`telemetry`).

*Changed in 0.4.2:* before 0.4.2, cache keys used only the user message and
model, so two users with different history or tools could receive each
other's answers, and hits reported the original call's cost. Set
`cache_namespace` when you upgrade a multi-user app.

## Provider prompt caching

The caches above store whole **responses** in your process. Provider prompt
caching is different: the provider reuses the processed **prompt prefix**, so
a new question with the same long system prompt is billed at a lower
cache-read rate. Turn it on per request (new in 0.4.0):

```python
config = gpt.ChatConfig(user_message="...", prompt=long_prompt, prompt_caching=True)
response = kit.chat(config)
print(response.usage.get("cache_read_tokens"), response.cost_usd)
```

Anthropic and Bedrock get explicit cache breakpoints; OpenAI and Gemini cache
long prefixes automatically. Use both kinds of cache together: the response
cache skips the call entirely for repeats, and prompt caching makes the calls
that do happen cheaper. See {doc}`gateway`.

## Installation

Both caches are included in the base install. For precise token counting with tiktoken:

```bash
pip install ractogateway[cache]
```

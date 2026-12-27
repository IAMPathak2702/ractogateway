# What's New in 0.5.1 (and How to Upgrade)

0.5.1 is a repair release. Streaming and embeddings work again on every kit, spend
budgets hold their limit, and MCP servers no longer send exception text over HTTP.

```bash
pip install --upgrade ractogateway
```

## Do I need to change my code?

| If you... | Do this |
| --- | --- |
| Store Gemini embeddings made with `text-embedding-004` | Embed the stored data again. See [below](#gemini-embeddings) |
| Use `SpendBudget` | Set `max_tokens` close to what you need: a call whose estimated cost does not fit is now refused. `SpendBudget(allow_overshoot=True)` restores the old rule |
| Read exception text from an MCP server over HTTP | Pass `MCPServerSettings(mask_errors=False)`. stdio servers still send it |
| Call remote MCP tools that take longer than 60 seconds | Set `MCPClientConfig(timeout=...)`, or `None` for no limit |
| Run Ollama or Hugging Face streams or embeddings that take longer than 5 minutes | Set the `RACTOGATEWAY_REQUEST_TIMEOUT` environment variable |

## Gemini embeddings

Google shut down `text-embedding-004`, so the default is now `gemini-embedding-2`. Its
vectors have 3,072 dimensions instead of 768. The two cannot be compared, so create a new
collection or index and embed your documents again. More in {doc}`embeddings`.

## Highlights

- **Streaming and embeddings.** `stream`, `astream`, `embed` and `aembed` raised
  `NotImplementedError` on the OpenAI, Gemini, Ollama and Hugging Face kits.
- **Ollama memory.** `num_ctx=` sets the context window, so a small model no longer
  reserves tens of gigabytes. See {doc}`ollama`.
- **Imports from threads.** Importing the package for the first time from several threads
  no longer fails with `_DeadlockError`. Imports are also faster.
- **Costs.** Calls without reported usage are charged their estimate, and streams report
  cached tokens on OpenAI and Gemini. See {doc}`gateway`.
- **MCP.** Idempotency keys of anonymous callers are separate for each client address, a
  repeated request does not use up the rate limit, and `MCPSession` reconnects only when the connection is lost.
  See {doc}`mcp`.
- **Video and RAG.** `run(store_in_rag=True)` works with `RactoRAG`, `PageIndexRAG` retries a
  PDF it could not read, and `RactoRAG.aingest_dir` warns about skipped files.
- **SQL analyst.** `allowed_tables` works together with `schema_include_row_counts=True`.

The full list is in the
[changelog](https://github.com/IAMPathak2702/RactoGateway/blob/main/CHANGELOG.md).

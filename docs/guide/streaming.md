# Streaming

All developer kits support token-by-token streaming via sync and async generators.
Every chunk is a typed `StreamChunk`, whichever provider you use.

```python
from ractogateway import anthropic_developer_kit as claude

kit = claude.Chat(model="claude-sonnet-5-5")

for chunk in kit.stream(claude.ChatConfig(user_message="Explain TCP slow start.")):
    if chunk.is_thinking:
        continue                      # reasoning text (with native_thinking=True)
    print(chunk.delta.text, end="", flush=True)
    if chunk.is_final:
        print("\nusage:", chunk.usage, "finish:", chunk.finish_reason)
```

Async:

```python
async for chunk in kit.astream(claude.ChatConfig(user_message="Hi")):
    print(chunk.delta.text, end="")
```

## Streaming with fallback, retries and guardrails

`FallbackKit` and `GuardedKit` (new in 0.4.0) stream like any kit:

- `FallbackKit` retries and falls back only **before the first chunk**. Once
  text has reached the caller, an error mid-stream is raised instead of
  restarting on another provider.
- `GuardedKit` runs input guardrails and the budget check before the stream
  starts. Output guardrails need the whole answer, so they do not run on
  streamed chunks, and streamed calls are not charged to a `SpendBudget`.

See {doc}`gateway`.

## `StreamChunk` fields

| Field | Meaning |
| --- | --- |
| `delta.text` | New answer text in this chunk |
| `delta.thinking` | New reasoning text (when `native_thinking=True`) |
| `accumulated_text` | All answer text so far |
| `accumulated_thinking` | All reasoning text so far |
| `is_thinking` | `True` while the chunk carries reasoning |
| `tool_calls` | Tool calls (complete on the final chunk) |
| `finish_reason` | Why generation stopped (final chunk) |
| `usage` | Token counts (final chunk) |
| `parsed` | Validated JSON when `response_model` is set (final chunk) |
| `is_final` | `True` only on the last chunk |
| `raw` | The underlying provider event |

Anthropic streams now report input tokens correctly (0.3.0). On Bedrock, models that
can't stream tool use are called without streaming, and the result is replayed as
chunks, so your loop doesn't change.

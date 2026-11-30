# Native Thinking API Reference

## ChatConfig fields

```{eval-rst}
.. autoclass:: ractogateway._models.chat.ChatConfig
   :members: native_thinking, thinking_budget
   :noindex:
```

---

## StreamDelta

```{eval-rst}
.. autoclass:: ractogateway._models.stream.StreamDelta
   :members:
   :noindex:
```

| Field | Type | Description |
| --- | --- | --- |
| `text` | `str` | Answer token delta (same as always) |
| `thinking` | `str` | Reasoning token delta (non-empty only on thinking chunks) |

---

## StreamChunk

```{eval-rst}
.. autoclass:: ractogateway._models.stream.StreamChunk
   :members:
   :noindex:
```

| Field | Type | Description |
| --- | --- | --- |
| `delta` | `StreamDelta` | Incremental content (`.text` or `.thinking`) |
| `accumulated_text` | `str` | All answer text received so far |
| `accumulated_thinking` | `str` | All reasoning text received so far |
| `is_thinking` | `bool` | `True` when this chunk carries only reasoning text |
| `is_final` | `bool` | `True` on the last event in the stream |
| `usage` | `dict[str, int]` | Token counts on the final chunk |

---

## LLMResponse

```{eval-rst}
.. autoclass:: ractogateway.adapters.base.LLMResponse
   :members: thinking
   :noindex:
```

| Field | Type | Description |
| --- | --- | --- |
| `content` | `str \| None` | Final answer text |
| `thinking` | `str \| None` | Complete reasoning text (Anthropic / Google) |
| `usage` | `dict[str, int]` | Token counts; OpenAI o-series adds `reasoning_tokens` key |

---

## Provider behaviour summary

### Anthropic

- Supported models: Claude 3.7 Sonnet and later.
- Claude Opus/Sonnet 4.6+, Claude 5.x and Fable models: `thinking={"type": "adaptive"}`
  (plus `"display": "summarized"` where the model hides thinking by default).
  `thinking_budget` is ignored and `temperature`/`top_p`/`top_k` are omitted,
  because these models reject them.
- Older models: `thinking={"type": "enabled", "budget_tokens": N}`, with `N` clamped
  to `>= 1024` and `< max_tokens`; temperature is forced to `1`.
- `reasoning_effort` maps to `output_config.effort`.
- Stream events: `thinking_delta` events carry `delta.thinking`; `text_delta` events
  carry `delta.text`. Both can interleave in the same stream.
- Non-streaming: `LLMResponse.thinking` contains the complete reasoning block.

### Google

- Supported models: Gemini 2.5 and Gemini 3+.
- Gemini 2.x: `ThinkingConfig(thinking_budget=N, include_thoughts=True)`.
- Gemini 3+: `ThinkingConfig(thinking_level=..., include_thoughts=True)`; `thinking_level`
  comes from `reasoning_effort` (default `"high"`). The two are never sent together.
- Thought parts are identified by `part.thought == True` in the response candidates.
- Streaming: thought parts arrive as `is_thinking=True` chunks before answer parts.
- Non-streaming: `LLMResponse.thinking` contains all joined thought parts.

### OpenAI

- Supported models: o-series and GPT-5+ (except `*-chat*` variants).
- These models get `max_completion_tokens` instead of `max_tokens` and no `temperature`;
  `reasoning_effort` is forwarded (`max` → `xhigh`).
- `native_thinking` / `thinking_budget` are silently ignored (OpenAI does not expose
  reasoning text in the Chat Completions API).
- Reasoning token count is exposed automatically in
  `response.usage["reasoning_tokens"]` whenever the model returns
  `completion_tokens_details.reasoning_tokens`.

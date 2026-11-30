# Quick Start

Install the core package and one provider:

```bash
pip install "ractogateway[openai]"      # or [anthropic], [google], [bedrock], [all]
```

## 1. Your first structured answer

Every kit takes a `ChatConfig` and returns an `LLMResponse`. Put the behaviour in a
`RactoPrompt` and the expected shape in a Pydantic model:

```python
from pydantic import BaseModel
from ractogateway import RactoPrompt
from ractogateway import openai_developer_kit as gpt


class Answer(BaseModel):
    text: str
    confidence: float


prompt = RactoPrompt(
    role="You are a concise science tutor.",
    aim="Answer the user's question in one or two sentences.",
    constraints=["Use only the facts in the context.", "Never invent sources."],
    tone="Friendly and precise",
    output_format=Answer,
    context="The sky looks blue because air scatters short (blue) wavelengths more (Rayleigh scattering).",
)

kit = gpt.Chat(model="gpt-4o")          # reads OPENAI_API_KEY
response = kit.chat(
    gpt.ChatConfig(
        user_message="Why is the sky blue?",
        prompt=prompt,
        response_model=Answer,
    )
)

print(response.content)                 # raw text
print(Answer.model_validate(response.parsed))  # Answer(text=..., confidence=...)
print(response.usage)                   # token counts
```

## 2. Switch provider: same code, different kit

```python
from ractogateway import anthropic_developer_kit as claude
from ractogateway import bedrock_developer_kit as bedrock
from ractogateway import google_developer_kit as gemini

config = claude.ChatConfig(user_message="Why is the sky blue?", prompt=prompt)

claude.Chat(model="claude-sonnet-5-5").chat(config)              # ANTHROPIC_API_KEY
gemini.Chat(model="gemini-2.5-flash").chat(config)               # GEMINI_API_KEY
bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1").chat(config)  # AWS credentials
```

## 3. Edit the prompt at runtime (new in 0.3.0)

```python
is_premium_user = True

prompt.add_constraint("Cite the context sentence you used.")
prompt.add_constraint("Offer a follow-up experiment.", when=is_premium_user)
prompt.drop_constraint(0)                 # list indexing, negatives work too
prompt.set_tone("Playful")
prompt.lock()                             # freeze it before sharing across requests
```

See the [Prompt Engine guide](guide/prompt_engine.md) for the full editing API.

## 4. Stream tokens

```python
for chunk in kit.stream(gpt.ChatConfig(user_message="Write a haiku about rain.")):
    print(chunk.delta.text, end="", flush=True)
```

## 5. Ask for deeper reasoning

```python
config = claude.ChatConfig(
    user_message="How many trailing zeros does 100! have?",
    native_thinking=True,          # return the model's thinking where the API exposes it
    reasoning_effort="high",       # one setting, mapped per provider
)
response = claude.Chat().chat(config)
print(response.thinking)
print(response.content)
```

## 6. Pick a model with one string, survive outages (new in 0.4.0)

```python
import ractogateway as rg
from ractogateway import FallbackKit, RetryPolicy

response = rg.chat("anthropic/claude-sonnet-5-5", "Explain TCP slow start in two lines.")
print(response.content, response.cost_usd)        # estimated USD cost of this call

kit = FallbackKit(["openai/gpt-4o", "anthropic/claude-sonnet-5-5"], retry=RetryPolicy())
print(kit.chat(rg.ChatConfig(user_message="Hi")).model)   # which provider answered
```

Or serve every provider behind one OpenAI-compatible URL:

```bash
pip install "ractogateway[server,openai,anthropic]"
ractogateway serve --port 8000 --model smart=anthropic/claude-sonnet-5-5,openai/gpt-4o
```

## Next steps

- [Developer Kits](guide/developer_kits.md): all six providers and their methods.
- [Gateway](guide/gateway.md): retries, fallback, cost, prompt caching, guardrails, the HTTP proxy and CLI.
- [Amazon Bedrock](guide/bedrock.md): Nova, Claude, Llama, Mistral and more on AWS.
- [Tools](guide/tools.md), [Streaming](guide/streaming.md), [RAG](guide/rag.md), [Pipelines](guide/pipelines.md).
- [Security](guide/security.md): defaults to know before going to production.

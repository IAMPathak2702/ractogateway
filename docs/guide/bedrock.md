# Amazon Bedrock

*New in 0.3.0.* `BedrockDeveloperKit` gives every model on Amazon Bedrock the same
interface as the other RactoGateway kits. It uses the Bedrock **Converse API**, so one
kit covers Amazon Nova, Anthropic Claude, Meta Llama, Mistral, Cohere, DeepSeek and the
other families Bedrock hosts.

```bash
pip install "ractogateway[bedrock]"
```

## Credentials and region

The kit uses the standard AWS credential chain (environment variables, `~/.aws`
profiles, SSO, or an instance/task role). You only pass settings you want to override:

```python
from ractogateway import bedrock_developer_kit as bedrock

kit = bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1")

# Named profile, explicit keys, a custom endpoint, or your own boto3 client:
kit = bedrock.Chat(profile_name="prod", region_name="eu-west-1")
kit = bedrock.Chat(aws_access_key_id="...", aws_secret_access_key="...", aws_session_token="...")
kit = bedrock.Chat(client=boto3.client("bedrock-runtime", region_name="us-west-2"))
```

The IAM identity needs `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream`
for chat, plus `bedrock:ListFoundationModels` / `bedrock:ListInferenceProfiles` for
`list_models()`. You must also enable access to each model in the Bedrock console.

## Model IDs

`model` accepts any of:

| Form | Example |
| --- | --- |
| Foundation model ID | `amazon.nova-pro-v1:0`, `meta.llama3-70b-instruct-v1:0` |
| Cross-region inference profile | `us.anthropic.claude-sonnet-4-5-20250929-v1:0`, `eu.…`, `global.…` |
| ARN | `arn:aws:bedrock:us-east-1:123456789012:inference-profile/…` |

Many newer models are only available through an inference profile. Use
`list_models()` to see what your account can call in a region:

```python
for m in kit.list_models(output_modality="TEXT"):
    print(m.model_id, m.provider, "streaming" if m.streaming else "", m.is_inference_profile)
```

Pricing and context-limit lookups (`telemetry`, `truncation`) understand these IDs:
region prefixes, vendor prefixes, version suffixes and ARNs are stripped before the lookup.

## Chat, streaming and async

```python
from ractogateway import RactoPrompt

prompt = RactoPrompt(
    role="You are a cloud cost analyst.",
    aim="Explain AWS bills in plain English.",
    constraints=["Only use numbers from the user's message."],
    tone="Clear",
    output_format="markdown",
)

response = kit.chat(bedrock.ChatConfig(user_message="Why did my S3 bill double?", prompt=prompt))
print(response.content, response.usage)

for chunk in kit.stream(bedrock.ChatConfig(user_message="Summarise EC2 pricing models.")):
    print(chunk.delta.text, end="")

response = await kit.achat(bedrock.ChatConfig(user_message="Hi"))
async for chunk in kit.astream(bedrock.ChatConfig(user_message="Hi")):
    ...
```

The kit adjusts requests for Converse's rules automatically:

- History is cleaned so turns alternate user/assistant, and system messages are moved
  to the system block.
- Models without system-prompt support (Titan Text, Mistral 7B, Mixtral 8x7B, Cohere
  Command Text, AI21 J2) get the system prompt folded into the first user turn.
- Models that can't stream tool use fall back to a normal Converse call, and the
  result is replayed as stream events.

## Tools

```python
from ractogateway import ToolRegistry, tool

@tool
def get_ec2_price(instance_type: str) -> str:
    """Return the on-demand hourly price for an EC2 instance type."""
    return {"m7g.large": "$0.0816"}.get(instance_type, "unknown")

tools = ToolRegistry()
tools.register(get_ec2_price)

response = kit.chat(bedrock.ChatConfig(
    user_message="What does an m7g.large cost per hour?",
    tools=tools,
    auto_execute_tools=True,
))
```

## Images, documents and video

```python
from ractogateway import RactoFile

response = kit.chat(bedrock.ChatConfig(
    user_message="List the line items on this invoice.",
    attachments=[RactoFile.from_path("invoice.pdf"), RactoFile.from_path("receipt.png")],
))
```

Images become `image` blocks, PDFs and office files become `document` blocks (with
sanitised, unique names as Converse requires), and video becomes `video` blocks for
models that accept it (for example Nova Pro / Lite).

## Reasoning, Guardrails and prompt caching

```python
# Reasoning output from models that return it (e.g. Claude on Bedrock)
config = bedrock.ChatConfig(user_message="...", native_thinking=True, thinking_budget=4000)

# Bedrock Guardrails, applied to every request from this kit
kit = bedrock.Chat(guardrail_config={"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"})

# Prompt caching (cachePoint after the system prompt and history)
config = bedrock.ChatConfig(user_message="...", prompt_caching=True)
# (0.3.x spelling extra={"prompt_caching": True} still works)

# Any model-specific field
config = bedrock.ChatConfig(user_message="...",
                            extra={"additional_model_request_fields": {"top_k": 50}})
```

`reasoning_effort` has no portable Converse equivalent and is ignored on Bedrock. To
use Claude's effort setting, call Claude through
`AnthropicDeveloperKit(platform="bedrock")` instead (see {doc}`developer_kits`).

## Embeddings

```python
emb = kit.embed(bedrock.EmbeddingConfig(texts=["hello", "world"]))   # Titan Text v2 by default
print(len(emb.vectors), len(emb.vectors[0].embedding))

kit.embed(bedrock.EmbeddingConfig(texts=["hello"], model="cohere.embed-english-v3"))
kit.embed(bedrock.EmbeddingConfig(texts=["hello"], dimensions=512))   # Titan v2 sizes: 256/512/1024
```

Supported: Titan Text Embeddings v1/v2, Titan Multimodal Embeddings, Cohere Embed v3 and
v4. Cohere requests are batched in groups of 96.

## Image generation

```python
img = kit.generate_image(bedrock.ImageGenerationConfig(
    prompt="A watercolor lighthouse at dawn",
    negative_prompt="text, watermark",
    width=1024, height=1024, number_of_images=2, seed=42,
))
for i, data in enumerate(img.images):
    open(f"lighthouse_{i}.png", "wb").write(data)
```

The default model is `amazon.nova-canvas-v1:0`. Titan Image Generator and Stability
models are also supported (`model="stability.…"`).

## Reranking

```python
ranked = kit.rerank(bedrock.RerankConfig(
    query="How do I rotate IAM keys?",
    documents=["Rotate access keys every 90 days...", "S3 lifecycle rules...", "Use IAM Identity Center..."],
    top_n=2,
))
for r in ranked.results:
    print(r.index, round(r.relevance_score, 3), r.document[:40])
```

The default model is `cohere.rerank-v3-5:0`; `amazon.rerank-v1:0` also works.

## Middleware

Like the other kits, Bedrock accepts `default_prompt`, `exact_cache`, `semantic_cache`,
`router` (with `model="auto"`), `truncator`, `tracer` and `metrics`:

```python
from ractogateway.routing import CostAwareRouter, RoutingTier

kit = bedrock.Chat(
    model="auto",
    router=CostAwareRouter([
        RoutingTier(model="amazon.nova-micro-v1:0", max_score=30),
        RoutingTier(model="amazon.nova-pro-v1:0", max_score=100),
    ]),
)
```

## Errors

Botocore errors are raised as RactoGateway exceptions: `RactoGatewayAuthError` for
access-denied and credential problems, `RactoGatewayTimeoutError` for timeouts, and
`RactoGatewayAPIError` for everything else (throttling, validation, model not enabled).

See {doc}`../api/bedrock_kit` for the full API.

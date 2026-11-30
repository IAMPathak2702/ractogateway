# Bedrock Developer Kit

*New in 0.3.0.* Install with `pip install "ractogateway[bedrock]"`. Usage guide: {doc}`../guide/bedrock`.

```{eval-rst}
.. autoclass:: ractogateway.bedrock_developer_kit.BedrockDeveloperKit
   :members:
   :undoc-members:
   :show-inheritance:
```

## Short alias

`Chat` is an alias for `BedrockDeveloperKit`:

```python
from ractogateway import bedrock_developer_kit as bedrock

kit = bedrock.Chat(model="amazon.nova-pro-v1:0", region_name="us-east-1")
```

## Defaults

| Constant | Value |
| --- | --- |
| `DEFAULT_BEDROCK_MODEL` | `amazon.nova-pro-v1:0` |
| `DEFAULT_BEDROCK_EMBEDDING_MODEL` | `amazon.titan-embed-text-v2:0` |
| `DEFAULT_BEDROCK_IMAGE_MODEL` | `amazon.nova-canvas-v1:0` |
| `DEFAULT_BEDROCK_RERANK_MODEL` | `cohere.rerank-v3-5:0` |

## Models

```{eval-rst}
.. autoclass:: ractogateway.bedrock_developer_kit.ImageGenerationConfig
   :members:

.. autoclass:: ractogateway.bedrock_developer_kit.ImageGenerationResponse
   :members:

.. autoclass:: ractogateway.bedrock_developer_kit.RerankConfig
   :members:

.. autoclass:: ractogateway.bedrock_developer_kit.RerankResponse
   :members:

.. autoclass:: ractogateway.bedrock_developer_kit.RerankResult
   :members:

.. autoclass:: ractogateway.bedrock_developer_kit.BedrockModelInfo
   :members:
```

## Adapter

```{eval-rst}
.. autoclass:: ractogateway.adapters.bedrock_kit.BedrockLLMKit
   :members:
   :show-inheritance:
```

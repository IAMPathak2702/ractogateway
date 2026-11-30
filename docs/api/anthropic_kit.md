# Anthropic Developer Kit

```{eval-rst}
.. autoclass:: ractogateway.anthropic_developer_kit.AnthropicDeveloperKit
   :members:
   :undoc-members:
   :show-inheritance:
```

## Short alias

`Chat` is an alias for `AnthropicDeveloperKit`:

```python
from ractogateway import anthropic_developer_kit as claude

kit = claude.Chat(model="claude-sonnet-5-5")          # default: claude-opus-5-5

# Claude through a cloud platform (new in 0.3.0)
kit = claude.Chat(platform="bedrock", client_kwargs={"aws_region": "us-east-1"})
kit = claude.Chat(platform="vertex", client_kwargs={"project_id": "my-project", "region": "us-east5"})
kit = claude.Chat(platform="foundry", client_kwargs={"resource": "my-resource"})
```

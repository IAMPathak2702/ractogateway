# Model Factory

*New in 0.4.0.* Pick a developer kit with a `"provider/model"` string. Guide:
{doc}`../guide/gateway`.

```python
import ractogateway as rg

kit = rg.get_kit("anthropic/claude-sonnet-5-5")
response = rg.chat("groq/llama-3.3-70b-versatile", "Hi", temperature=0.2)
```

```{eval-rst}
.. automodule:: ractogateway.factory
   :members:
   :show-inheritance:
```

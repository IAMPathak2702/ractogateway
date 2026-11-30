# Tool Calling

Use the `@tool` decorator and `ToolRegistry` to register Python functions as LLM-callable
tools. The same registry works with every kit; each adapter converts it to the provider's
own tool format (OpenAI functions, Anthropic tools, Gemini function declarations,
Bedrock `toolConfig`, ...).

```python
from ractogateway import ToolRegistry, tool
from ractogateway import openai_developer_kit as gpt

registry = ToolRegistry()


@tool(registry)
def get_weather(city: str, unit: str = "celsius") -> str:
    """Return the current weather for a city."""
    return f"22 degrees {unit} and sunny in {city}"


kit = gpt.Chat(model="gpt-4o")
response = kit.chat(
    gpt.ChatConfig(
        user_message="What's the weather in Pune?",
        tools=registry,
        auto_execute_tools=True,   # run tools and feed results back automatically
        max_tool_turns=5,
    )
)
print(response.content)
```

The JSON Schema for each tool comes from its type hints and docstring. Register
functions with `@tool(registry)`, `@tool(registry=registry)` or
`registry.register(fn)`. A Pydantic model class can also be registered as a tool.

With `auto_execute_tools=False` (the default), the kit returns the requested calls in
`response.tool_calls` (a list of `ToolCallResult`) for you to run yourself.

On OpenAI, malformed tool-call arguments no longer crash the response (0.3.0);
the call is returned with `arguments == {"_raw": "<original text>"}` so you can decide what to do.

For multi-step agents that pick tools in a loop, see {doc}`pipelines/agent`.

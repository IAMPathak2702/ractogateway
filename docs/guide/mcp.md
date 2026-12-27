# MCP — Model Context Protocol

RactoGateway's `mcp` package lets you expose tools as an MCP server, connect to any MCP server as a client, and run a provider-agnostic agentic loop.

## Expose Tools as an MCP Server

```python
from ractogateway import ToolRegistry
from ractogateway.mcp import RactoMCPServer

registry = ToolRegistry()

@registry.register
def get_weather(city: str) -> str:
    """Return current weather for a city."""
    return f"Sunny in {city}"

server = RactoMCPServer.from_registry(registry, name="weather-tools")
server.run()   # stdio transport — add to claude_desktop_config.json / Cursor
```

Over HTTP, use the current `streamable-http` transport (endpoint `/mcp`) or the older
`sse` transport (endpoint `/sse`):

```python
server.run("streamable-http", port=8000)                 # 127.0.0.1 only
app = server.get_asgi_app("streamable-http", auth_token="change-me")
```

Arguments are validated and coerced to the function's type hints (Pydantic models
included), results that are not strings are sent as JSON, and sync tools run in worker
threads. `print()` in a stdio tool goes to stderr and cannot corrupt the protocol.

### Decorators, resources and prompts

```python
from ractogateway.mcp import MCPContext, RactoMCPServer

server = RactoMCPServer("shop")

@server.tool
def add_to_cart(item: str, ctx: MCPContext) -> str:
    """Add an item to this session's cart."""
    cart = ctx.state.setdefault("cart", [])
    cart.append(item)
    return f"{len(cart)} item(s)"

@server.resource("orders://{order_id}", mime_type="application/json")
def order(order_id: int) -> dict:
    """One order."""
    return {"id": order_id}

@server.prompt
def summarise(topic: str) -> str:
    """Ask for a summary."""
    return f"Summarise {topic} in three bullets."
```

A client reads them with `await client.read_resource("orders://7")` and
`await client.get_prompt("summarise", {"topic": "MCP"})`.

### Remembering callers

Add a parameter annotated `MCPContext` to any tool, resource or prompt. The server
fills it in, and clients never see it.

| Attribute | Meaning |
| --- | --- |
| `ctx.session_id`, `ctx.state` | This connection and its memory |
| `ctx.user`, `ctx.user_state` | The authenticated user and their memory across sessions |
| `ctx.call_number`, `ctx.user_call_number` | 1 on the first tool call, 2 on the second, ... |
| `await ctx.report_progress(1, 10)` | Progress for clients that ask for it |

Users come from the token, never from what the client says about itself:

```python
server.run("streamable-http", host="0.0.0.0", auth_tokens={"token-a": "alice", "token-b": "bob"})
# or check a JWT / database; return the user id, or None to reject
server.run("streamable-http", host="0.0.0.0", token_verifier=verify_jwt)
```

Memory is held in the server process. It is lost on restart, and is forgotten after
`session_ttl` idle seconds. With several workers use sticky sessions, or keep durable
data in your own database keyed by `ctx.user`.

A registry from `RactoMCPClient` opens a new connection for each call, so every call
looks like a new client. Use `MCPSession` to stay the same client:

```python
from ractogateway.mcp import MCPAgent, MCPSession

with MCPSession(cfg) as session:
    agent = MCPAgent(kit, session.to_registry())
```

### Running a call exactly once

- A request that is resent in the same session with the same JSON-RPC id is not run
  again. The client gets the first result.
- For retries after a timeout or a lost connection, send an idempotency key. It works
  across connections and is private to each user:

```python
await client.call_tool("charge", {"order": "A1"}, idempotency_key="charge-A1")
```

Without a token the key is private to the client's network address, so clients behind the
same NAT share keys. Use `auth_tokens` when keys must be separate.

Failed calls are not remembered, so they can be retried. Results are kept in memory for
`dedupe_ttl` seconds. For payments and similar actions, also enforce the key in your
database, because server memory does not survive a restart.

### Production settings

```python
from ractogateway.mcp import MCPServerSettings, RactoMCPServer

server = RactoMCPServer("shop", settings=MCPServerSettings(
    tool_timeout=30,
    max_concurrency=50,
    rate_limit_per_minute=120,   # per user, or per session when anonymous
    max_output_chars=20_000,
    mask_errors=True,            # the default over HTTP; off for stdio
))
```

- **Errors:** with `mask_errors`, clients get a general message and never the exception
  text. The log records the exception type; set the logger to `DEBUG` for the details.
- **Rate limit:** counts calls that run. A repeated request answered from memory is free.
- **Concurrency:** Python cannot stop a running thread, so a sync tool that times out keeps
  its slot until it returns. A call that finds no free slot within `tool_timeout` is told
  the server is busy.
- **Several processes:** sessions, limits and remembered results live in one process. With
  more than one worker, use sticky routing.
- **Behind a proxy:** limits for anonymous callers use the client address. Set
  `FORWARDED_ALLOW_IPS` to your proxy's address, or every caller looks like the proxy.

`GET /health` answers without a token. Each tool call is logged on
`ractogateway.mcp.server` with tool, user, session, outcome and duration, never its
arguments. `stateless=True` serves streamable HTTP without sessions, for load balancers
without sticky routing.

## Connect to an MCP Server (Client)

```python
from ractogateway.mcp import RactoMCPClient, MCPClientConfig

cfg = MCPClientConfig(
    transport="stdio",
    command="python",
    args=["-m", "my_server"],
)
registry = RactoMCPClient(cfg).to_registry_sync()   # for kits and MCPAgent
```

`list_tools_sync()` returns only the tool schemas; `to_registry_sync()` returns a
callable `ToolRegistry`. In async code use `async with RactoMCPClient(cfg) as client:`
and `await client.to_registry()`.

A tool that reports an error raises `MCPToolError` when called through the registry.
`client.call_tool()` returns it as `MCPToolResult(is_error=True)` instead. A server
that cannot be reached raises `ConnectionError`.

stdio servers receive only a safe subset of your environment (`PATH`, home, temp).
API keys are not passed on unless you list them in `env={...}`.

SSE and streamable-HTTP transports, with auth headers and a response timeout:

```python
cfg = MCPClientConfig(
    transport="streamable-http",
    url="http://localhost:8001/mcp",
    headers={"Authorization": "Bearer <token>"},
    timeout=30,
)
```

## Agentic Loop

`MCPAgent` runs the LLM → tool call → execute → continue loop and works the same with every developer kit:

```python
from ractogateway.mcp import MCPAgent
from ractogateway.openai_developer_kit import OpenAIDeveloperKit
from ractogateway._models.chat import ChatConfig

kit = OpenAIDeveloperKit(model="gpt-4o")
agent = MCPAgent(kit, registry, max_turns=6)
result = agent.run(ChatConfig(user_message="What is the weather in Tokyo?"))
print(result.content)
```

In `arun()` each tool call may take 30 seconds. Change it with
`MCPAgent(kit, registry, tool_timeout=120)`, or `None` for no limit. In `run()`, set
`MCPClientConfig(timeout=...)` to limit remote calls (60 seconds by default).

## Aggregate Multiple Servers

```python
from ractogateway.mcp import MCPMultiClient, MCPClientConfig

configs = [
    MCPClientConfig(transport="stdio", command="python", args=["-m", "math_server"]),
    MCPClientConfig(transport="sse",   url="http://localhost:8001/sse"),
]

async with MCPMultiClient(configs) as multi:
    registry = await multi.to_registry()
```

## Installation

```bash
pip install ractogateway[mcp]        # core (stdio server, all client transports)
pip install ractogateway[mcp-sse]    # HTTP server transports (starlette + uvicorn)
```

MCP SDK 1.x (1.30+) and 2.x are both supported.

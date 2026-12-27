# What's New in 0.5.0 (and How to Upgrade)

0.5.0 is the MCP release. Every transport now works end to end on MCP SDK 1.x and
2.x, servers can remember who is calling, and a request that is sent twice runs once.

```bash
pip install --upgrade ractogateway
```

## Do I need to change my code?

| If you... | Do this |
| --- | --- |
| Pass `RactoMCPClient(cfg).list_tools_sync()` to `MCPAgent` or a kit | Use `to_registry_sync()`. The old call returned a plain list and never worked |
| Read a remote tool's error text from a registry call | Catch `MCPToolError`; failures now raise |
| Run remote tools longer than 30 seconds in `MCPAgent.arun()` | Pass `MCPAgent(..., tool_timeout=None)` or a larger number |
| Parse results of tools that return dicts or lists | They are now JSON instead of Python `repr` |
| Catch SDK errors when an MCP server is unreachable | Catch `ConnectionError` |

Outside MCP, one thing changes: tools registered from functions or models now send their
whole docstring to the model (up to 1,024 characters), not only the first line. Parameter
sections become the parameter descriptions. Pass `description=` to keep it short.
`AgentPipeline(tools=[...])` still uses the first line. See {doc}`tools`.

## Highlights

- **Works on every transport.** `streamable-http` for client and server, auth `headers`,
  a `timeout`, and clean failure when a server cannot be reached.
- **Remembers callers.** `MCPContext` gives tools the session, the authenticated user,
  their stored state and their call count. `MCPSession` keeps one connection open.
- **Runs once.** Resent requests return the first result, and `idempotency_key=` makes
  retries safe across connections.
- **Decorators.** `@server.tool`, `@server.resource` and `@server.prompt`.
- **Production settings.** Per-user tokens or your own token check, rate limits,
  timeouts, concurrency caps, error masking, `/health` and stateless mode.
- **Newer packages.** `mcp` 2, `pandas` 3, `pypdf` 7, `plotly` 7, `rapidfuzz` 4,
  `imagehash` 5 and `huggingface_hub` 2 are allowed.

## Known limits

Server memory and duplicate suppression live in one process. They are lost on restart
and are not shared between workers. Use sticky sessions, and enforce payment keys in
your own database.

Details: {doc}`mcp`.

# RactoGateway: guide for Claude Code

Instructions for working **on** this repository. For using the library, see
[src/ractogateway/AGENTS.md](src/ractogateway/AGENTS.md), which ships in the package.
Review rules and the release process are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Commands

```bash
pip install -e ".[dev]"
pytest                                   # full suite; never calls real providers
ruff check src tests scripts && ruff format --check src tests scripts
mypy src                                 # strict, no per-module exemptions
bandit -r src -ll -q
python tests/test_public_api.py --update # after an intended public API change
```

## Version: one file

Edit `__version__` in `src/ractogateway/_version.py`, then run
`python scripts/sync_version.py`. Never edit the version anywhere else.
The script updates the docs, `SECURITY.md`, `AGENTS.md` and the changelog
headings; `tests/test_sync_version.py` fails when they drift. Put release notes
under `[Unreleased]` in `CHANGELOG.md` first.

## Where things live

| Area | Path |
| --- | --- |
| Shared chat / stream pipeline of all six kits | `src/ractogateway/_chat_pipeline.py` |
| Provider request / response translation | `src/ractogateway/adapters/` |
| Tool schemas and argument validation | `src/ractogateway/tools/registry.py` |
| Tool execution (timeouts, output caps) | `src/ractogateway/_tool_runtime.py` |
| Hardened core module list | `src/ractogateway/_core.py` |
| MCP | `src/ractogateway/mcp/` |

## Rules

- Change shared chat behaviour in `_chat_pipeline.py`, never in a single kit.
- The core imports only Pydantic. Import optional packages lazily in a
  `_require_x()` helper with an install hint.
- Keep sync and async methods in step (`chat` / `achat`, `run` / `arun`).
- A broad `except Exception` needs a reason on the same line. The total is capped
  by `tests/test_exception_policy.py`, and the cap is reached: narrow the type.
- New caches and stores state their scope key (user, session, tenant).
- Tests that need an optional package use `pytest.importorskip`.
- Remove public API only through `ractogateway._deprecation`
  (`docs/guide/versioning.md`).

## MCP notes

- Both SDK majors are supported (`mcp>=1.30,<3`). Put differences in
  `mcp/_compat.py`; read SDK attributes with `sdk_attr(obj, "camelName", "snake_name")`.
- `_runtime.py` holds sessions, users, duplicate suppression and limits;
  `server.py` holds registration, transports and authentication; `session.py` holds
  the persistent client.
- Mocks hid real MCP bugs before. Test MCP changes over real transports in
  `tests/test_mcp_integration.py` and `tests/test_mcp_production.py`, on both majors.
- Trust `mcp-session-id` only where the transport validated it, and take the user
  only from the token, never from client-supplied names.
- Enter and exit an MCP connection in the same asyncio task.

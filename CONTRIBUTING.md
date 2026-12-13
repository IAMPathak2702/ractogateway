# Contributing to RactoGateway

Thanks for helping. This page covers setup, the checks every change must pass,
and the review rules that keep the gateway core correct.

## Setup

```bash
git clone https://github.com/IAMPathak2702/RactoGateway
cd RactoGateway
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -e ".[dev]" pytest-cov
```

## Checks (CI runs all of these)

```bash
ruff format --check src/ tests/
ruff check src/ tests/
mypy src/                      # strict
pytest tests/ -m "not integration" --cov
python -m sphinx -W --keep-going -b html docs docs/_build/html   # needs .[docs]
```

`tests/test_docs.py` checks every Python example in `README.md` and `docs/`:
it must parse, its `ractogateway` imports must exist, and its keyword
arguments must match the real signatures. If you rename a parameter, update
the docs in the same pull request.

Tests never call real provider APIs. Replace the adapter's `run` **and**
`arun` (or the kit's SDK client) with fakes; an unpatched `arun` will try the
network.

## Where code goes

- **Chat and streaming pipeline**: `src/ractogateway/_chat_pipeline.py`
  (`ChatPipelineMixin`). Every developer kit shares it. A kit only provides
  provider specifics: `_get_adapter`, `_chat_run_kwargs`, and
  `_stream_events` / `_astream_events`.
- **Provider request/response translation**: `src/ractogateway/adapters/`.
- **Tool results sent back to models**: `adapters/_tool_messages.py`.

## Review rules

These come from the 0.4.0 deep audit. A pull request that breaks one is sent back.

1. A change to the chat or stream flow lands in `_chat_pipeline.py`, not in a
   single kit. A pull request that edits only one kit's copy of shared behaviour
   is rejected.
2. Every guarantee in a docstring ("safe", "atomic", "blocks", "identical",
   "isolated") has a test that would fail if the guarantee broke. If you
   cannot test it, say "best-effort".
3. No `except Exception: pass`. Narrow the exception type, or log with
   context (`logger.warning(...)` for operational failures, `logger.debug`
   for expected fallbacks).
4. Every new cache, store or limiter states its **scope key** (tenant?
   conversation? model?) in its constructor or docstring.
5. Cost and usage are summed by the framework (`accumulate_response`) and are
   never overwritten by a retry or a tool turn.
6. Coverage is measured on the whole `ractogateway` package with a ratchet:
   `fail_under` in `pyproject.toml` may only go up.
7. User-visible behaviour changes get a CHANGELOG entry; breaking ones are
   listed under **Changed**.

## Releasing

1. Bump `src/ractogateway/_version.py` and the version line in
   `src/ractogateway/AGENTS.md`.
2. Move the `[Unreleased]` CHANGELOG notes under the new version heading and
   add it to `docs/guide/changelogs.md`.
3. Tag `vX.Y.Z`; the publish workflow builds from a clean `dist/`.

## Reporting security problems

See [SECURITY.md](SECURITY.md). Please do not open public issues for them.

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
mypy src/                      # strict, no per-module exemptions
bandit -r src -ll -q           # medium+ findings fail
pip-audit                      # CI: core with no ignores, extras with .github/pip-audit-ignore.txt
pytest tests/ -m "not integration" --cov --cov-report=json:coverage.json
python scripts/check_core_coverage.py coverage.json            # core gate: 85%
python -m sphinx -W --keep-going -b html docs docs/_build/html   # needs .[docs], Python 3.13+
```

The suite includes property-based tests (`tests/test_properties.py`,
hypothesis), chaos tests that inject random provider faults
(`tests/test_chaos.py`), provider contract tests against the real SDKs
(`tests/test_provider_contracts.py`), the core import boundary
(`tests/test_core_boundary.py`) and the public API snapshot
(`tests/test_public_api.py`; refresh it with
`python tests/test_public_api.py --update` after an intended API change).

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
3. No `except Exception: pass`. Narrow the exception type. A broad
   `except Exception` / `except BaseException` must say why on the same line:
   `# noqa: BLE001 - <reason>` when it does not re-raise (user callback
   isolation, best-effort telemetry), or a plain comment when it cleans up
   and re-raises. `tests/test_exception_policy.py` enforces this and caps
   the count.
4. Every new cache, store or limiter states its **scope key** (tenant?
   conversation? model?) in its constructor or docstring.
5. Cost and usage are summed by the framework (`accumulate_response`) and are
   never overwritten by a retry or a tool turn.
6. Coverage is measured on the whole `ractogateway` package with a ratchet:
   `fail_under` in `pyproject.toml` may only go up.
7. User-visible behaviour changes get a CHANGELOG entry; breaking ones are
   listed under **Changed**.
8. Removing or renaming anything public follows the
   [deprecation policy](docs/guide/versioning.md): warn with
   `ractogateway._deprecation.warn_deprecated(...)` first, remove no earlier
   than two minor releases later.
9. Core modules (`ractogateway._core.CORE_MODULES`) import only the standard
   library, Pydantic and other core modules at module level.

## Releasing

1. Check that the release notes are under `[Unreleased]` in `CHANGELOG.md`.
2. Edit `src/ractogateway/_version.py`, the only place the version is set, and run
   `python scripts/sync_version.py`. It updates the docs, `SECURITY.md`,
   `AGENTS.md` and the changelog headings. `--check` reports drift.
3. Review `.github/pip-audit-ignore.txt`: drop entries that now have a fix.
4. Tag `vX.Y.Z` on `main`; the publish workflow builds from a clean `dist/`,
   attests provenance, writes SBOMs, signs with Sigstore and publishes. See
   [GOVERNANCE.md](GOVERNANCE.md#releases).

## Reporting security problems

See [SECURITY.md](SECURITY.md). Please do not open public issues for them.

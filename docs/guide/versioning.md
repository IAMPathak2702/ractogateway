# Versioning, Stability and Deprecation

This page says what you can rely on when you upgrade RactoGateway, and how
anything you rely on is changed or removed.

## Semantic versioning

Versions are `MAJOR.MINOR.PATCH` ([SemVer 2.0](https://semver.org/)). While the
major version is `0`, the rules are:

| Release | May contain | Example |
| --- | --- | --- |
| **Patch** `0.4.x` | Bug and security fixes, new features that change nothing existing, new deprecations (warnings only) | 0.4.2 → 0.4.3 |
| **Minor** `0.x.0` | Everything a patch may contain, plus removal of APIs whose deprecation period has ended | 0.4 → 0.5 |
| **Major** `1.0.0` | The first release with the full stability promise below applied to majors instead of minors | |

A **security fix may tighten a default in a patch release** (for example,
refusing an unsafe configuration). Such a change is listed under **Security**
in the changelog, with the setting that restores the old behaviour when one
exists.

## What is covered: the core and the extras

`pip install ractogateway` installs the **core**; everything else is an
**extra** (`pip install "ractogateway[rag]"` and so on). The two have
different promises.

**Core (stable).** The modules listed in `ractogateway._core.CORE_MODULES`:
`ChatConfig` and the other request/response models, `LLMResponse`,
`RactoPrompt`, `ToolRegistry`, the shared chat pipeline, `RetryPolicy`,
`RetryBudget`, `FallbackKit`, `GuardedKit` and the guardrails, `SpendBudget`,
`UnknownPricePolicy` and pricing, the exact and semantic caches, routing,
truncation, `ractogateway.identifiers` and the exceptions. The core:

- depends only on Pydantic (checked by `tests/test_core_boundary.py`);
- has at least 85% branch coverage, enforced in CI
  (`scripts/check_core_coverage.py`);
- passes strict mypy, bandit and `pip-audit` with no ignored advisories;
- has its public surface recorded in `tests/data/public_api.json`; CI fails
  if a name or parameter disappears without going through the deprecation
  process below.

**Extras (evolving).** Provider kits, RAG, pipelines, evaluation, mail, the
HTTP gateway server, Redis / Celery / Kafka / MCP integrations and
telemetry. They follow the same deprecation process, but their deprecation
period may be one minor release instead of two, and behaviour that depends on
a third-party service (a provider's models, a vector database's API) changes
when that service changes. Provider kits are tested against each SDK's newest
allowed major on every pull request (`tests/test_provider_contracts.py`).

Names that start with `_` (modules, functions, attributes) are internal and
may change in any release.

## Deprecation policy

1. **Announce.** A deprecated public name, parameter or behaviour keeps
   working and emits a `RactoGatewayDeprecationWarning` (a subclass of
   `DeprecationWarning`) that names the release that will remove it and what
   to use instead. It is listed under **Deprecated** in the changelog and in
   the "What's new" page of that release.
2. **Wait.** It is removed no earlier than **two minor releases later and at
   least 90 days after** the deprecating release (one minor release for
   extras). A deprecation made in 0.4.3 can be removed in 0.6.0 at the
   earliest.
3. **Remove.** The removal is listed under **Removed** in the changelog of the
   release that does it, with the migration.

Turn the warnings into errors in your test suite to find deprecated calls
early:

```python
import warnings
from ractogateway import RactoGatewayDeprecationWarning

warnings.simplefilter("error", RactoGatewayDeprecationWarning)
```

or in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
filterwarnings = ["error::ractogateway.RactoGatewayDeprecationWarning"]
```

### Current deprecations

| Deprecated | Since | Removal | Use instead |
| --- | --- | --- | --- |
| `SpendBudget(unknown_cost_usd=x)` | 0.4.3 | 0.6.0 | `SpendBudget(unknown_price=UnknownPricePolicy("fixed", x))` |
| `SpendBudget(strict_unknown_price=True)` | 0.4.3 | 0.6.0 | `SpendBudget(unknown_price="reject")` |

## Supported versions

Security fixes go to the latest minor release line (currently 0.4.x). See
`SECURITY.md` for the reporting process.

## Provider SDK versions

Each provider extra pins a range (for example `openai>=1.0,<4.0`). A new SDK
major is allowed only after the contract tests pass against it; Dependabot
proposes the bump and CI runs the contract job on the newest allowed
versions.

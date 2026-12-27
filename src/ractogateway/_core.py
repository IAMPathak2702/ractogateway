"""The hardened core: the modules covered by the 0.x stability promise.

``pip install ractogateway`` (no extras) depends only on Pydantic.  The modules
listed here form the gateway core: request/response models, the prompt
engine, tools, the shared chat pipeline, retries / fallback, caching,
routing, truncation, pricing, budgets and guardrails.  They are held to a
stricter bar than the extras:

* no module-level import outside the standard library, Pydantic and other
  core modules (``tests/test_core_boundary.py``);
* branch coverage of at least :data:`CORE_COVERAGE_GATE` percent
  (``scripts/check_core_coverage.py``, run in CI);
* strict mypy, bandit, and the public-API snapshot
  (``tests/test_public_api.py``);
* the semver and deprecation policy in ``docs/guide/versioning.md``.

Everything else (provider kits, RAG, pipelines, evaluation, mail, servers,
integrations) is an **extra**: optional, installed with ``ractogateway[...]``
and allowed to move faster.  Provider kits are tested against the real SDKs in
``tests/test_provider_contracts.py``.
"""

from __future__ import annotations

__all__ = ["CORE_COVERAGE_GATE", "CORE_MODULES", "CORE_THIRD_PARTY"]

#: Minimum branch coverage (percent) for the core, enforced in CI.
CORE_COVERAGE_GATE = 85.0

#: Third-party top-level packages a core module may import at module level.
CORE_THIRD_PARTY = frozenset({"pydantic", "pydantic_core", "typing_extensions"})

#: Core modules (dotted names; a trailing ``.*`` means the whole package).
CORE_MODULES: tuple[str, ...] = (
    "ractogateway._chat_pipeline",
    "ractogateway._core",
    "ractogateway._cot",
    "ractogateway._deprecation",
    "ractogateway._lazy",
    "ractogateway._model_caps",
    "ractogateway._models.*",
    "ractogateway._security",
    "ractogateway._steps",
    "ractogateway._tool_runtime",
    "ractogateway._validation",
    "ractogateway._version",
    "ractogateway.adapters.base",
    "ractogateway.adapters._client_cache",
    "ractogateway.adapters._openai_schema",
    "ractogateway.adapters._request",
    "ractogateway.adapters._sdk_compat",
    "ractogateway.adapters._tool_messages",
    "ractogateway.budget",
    "ractogateway.cache.*",
    "ractogateway.exceptions",
    "ractogateway.factory",
    "ractogateway.fallback",
    "ractogateway.guardrails",
    "ractogateway.identifiers",
    "ractogateway.pricing",
    "ractogateway.prompts.*",
    "ractogateway.resilience",
    "ractogateway.routing.*",
    "ractogateway.tools.*",
    "ractogateway.truncation.*",
)

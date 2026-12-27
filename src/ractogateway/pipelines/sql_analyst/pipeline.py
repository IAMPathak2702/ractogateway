"""SQLAnalystPipeline — natural-language → SQL → pandas → answer + chart.

Two classes are exported:

- :class:`SQLAnalystPipeline` — ``run()`` is **sync**, ``arun()`` is **async**.
- :class:`AsyncSQLAnalystPipeline` — ``run()`` is **async** (no sync variant).
  Designed for FastAPI / async frameworks where you just ``await pipeline.run(...)``.

Per-step model control
----------------------
You can assign a different LLM kit (provider + model) to each pipeline step::

    pipeline = SQLAnalystPipeline(
        kit=Chat(model="gpt-4o"),                       # default fallback
        sql_kit=Chat(model="gpt-4o"),                   # SQL generation
        pandas_kit=Chat(model="gpt-3.5-turbo"),         # cheaper for pandas
        answer_kit=Chat(model="gpt-4o"),                # rich markdown answer
    )

When a per-step kit is ``None`` the default ``kit`` is used for that step.

Production features
-------------------
- **SQL retry loop** — on DB execution error the LLM is re-prompted with the
  error message to auto-fix the SQL (up to ``max_sql_retries`` times).
- **Pre-built engine** — pass a pre-configured SQLAlchemy ``Engine`` (with
  connection pooling) directly via the ``engine`` parameter.
- **Row limit cap** — ``max_rows`` auto-injects ``LIMIT`` to prevent unbounded
  result sets from overwhelming memory.
- **Schema cache** — schema introspection results are cached in-process for
  ``schema_cache_ttl`` seconds to avoid repeated DB round-trips.
- **Table RBAC** — ``allowed_tables`` hides all other tables from the LLM.
- **Column blocking** — ``blocked_columns`` removes sensitive columns from the
  schema shown to the LLM.
- **Data masking** — ``mask_columns`` replaces values with ``"***MASKED***"``
  in result rows before passing them to the LLM or returning to the caller.
- **Custom docs** — ``table_docs`` / ``column_docs`` annotate the schema with
  business descriptions so the LLM generates more accurate SQL.
- **Conversation memory** — ``memory`` (any object with ``get_history`` /
  ``append`` methods, e.g. :class:`~ractogateway.redis.RedisChatMemory`) +
  ``session_id`` appends prior Q&A context to each SQL prompt.
- **Rate limiting** — ``rate_limiter`` (any object with ``check_and_consume``
  / ``get_remaining`` methods, e.g.
  :class:`~ractogateway.redis.RedisRateLimiter`) + ``user_id`` gates requests.
- **Safe mode** — ``safe_mode=True`` catches all exceptions and returns a
  :class:`~ractogateway.pipelines.SQLAnalystResult` with the ``error`` field
  set instead of raising.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any

from ractogateway._best_effort import best_effort
from ractogateway._models.chat import ChatConfig
from ractogateway._steps import Steps, adrive, drive
from ractogateway.pipelines._shared import ConversationPipeline, check_rate_limit
from ractogateway.pipelines.sql_analyst._guard import ReadOnlySQLGuard, SQLAccessPolicy
from ractogateway.pipelines.sql_analyst._models import (
    PipelineUsage,
    RateLimitExceededError,
    SQLAnalystResult,
)
from ractogateway.pipelines.sql_analyst._schema import (
    SchemaFetcher,
    _build_connection_string,
    _execute_pandas,
    _execute_polars,
    _extract_code,
    _extract_sql,
    _filter_schema,
    _get_cached_schema,
    _inject_limit,
    _mask_rows,
    _put_cached_schema,
    _require_pandas,
    _require_polars,
    _require_sqlalchemy,
)
from ractogateway.pipelines.sql_analyst._viz import (
    ChartSpec,
    build_figure,
    infer_spec,
)
from ractogateway.prompts.engine import RactoPrompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sentinel — distinguishes "not passed" from "explicitly None"
# ---------------------------------------------------------------------------

_UNSET: Any = object()

# ---------------------------------------------------------------------------
# Default prompts
# ---------------------------------------------------------------------------

_DEFAULT_SQL_PROMPT = RactoPrompt(
    role=(
        "You are a senior database engineer who writes precise, optimised SQL "
        "queries that do all heavy lifting inside the database."
    ),
    aim=(
        "Analyse the user's question and the provided database schema, then "
        "produce a single SQL SELECT query that DIRECTLY returns the exact data "
        "needed — with every filter, join, aggregation, and sort handled in SQL "
        "itself.  The result set must be small, focused, and immediately usable."
    ),
    constraints=[
        # ── Security ────────────────────────────────────────────────────
        (
            "SECURITY: Only produce SELECT statements — never INSERT, UPDATE, DELETE, "
            "DROP, CREATE, ALTER, TRUNCATE, EXEC, MERGE, CALL, GRANT, REVOKE, "
            "REPLACE, or any other DDL/DML statement."
        ),
        # ── Schema fidelity ─────────────────────────────────────────────
        (
            "SCHEMA: Use column and table names EXACTLY as they appear in the schema — "
            "no invented names, no assumptions about columns that are not listed."
        ),
        # ── Filtering ───────────────────────────────────────────────────
        (
            "FILTERING: Apply ALL row filters as SQL WHERE conditions. "
            "Never return unfiltered rows expecting Python/pandas to filter them later. "
            "If the question says 'active customers', add WHERE status = 'active' in SQL. "
            "If it says 'last 30 days', add WHERE created_at >= NOW() - INTERVAL '30 days'."
        ),
        # ── Aggregation ─────────────────────────────────────────────────
        (
            "AGGREGATION: Perform all counting, summing, averaging, and other "
            "aggregations with SQL GROUP BY + aggregate functions (SUM, COUNT, AVG, "
            "MAX, MIN, etc.). Never return raw rows for aggregation in Python."
        ),
        # ── Post-group filtering ─────────────────────────────────────────
        (
            "HAVING: Use HAVING to filter on aggregated values "
            "(e.g. customers with more than 5 orders → HAVING COUNT(*) > 5)."
        ),
        # ── Joins ───────────────────────────────────────────────────────
        (
            "JOINS: Use SQL JOINs to combine tables when the question spans multiple "
            "tables. Never return separate tables for Python to merge. "
            "Use the foreign key relationships shown in the schema as join hints."
        ),
        # ── Ordering & ranking ───────────────────────────────────────────
        (
            "ORDERING: Always add ORDER BY for 'top N', 'highest', 'lowest', 'most', "
            "'least', 'newest', 'oldest', or any ranking question. "
            "Combine ORDER BY with LIMIT to return ONLY the required rows."
        ),
        # ── Column selection ─────────────────────────────────────────────
        (
            "COLUMNS: Select ONLY the columns the question needs. "
            "Never use SELECT * — name each column explicitly."
        ),
        # ── CTEs and subqueries ──────────────────────────────────────────
        (
            "READABILITY: Use Common Table Expressions (CTEs with WITH …) or "
            "subqueries when the logic involves multiple steps — they make the query "
            "correct and easy to verify."
        ),
        # ── NULL handling ────────────────────────────────────────────────
        (
            "NULLS: Handle NULLs explicitly where relevant "
            "(e.g. use IS NOT NULL, COALESCE, or NULLIF as needed)."
        ),
        # ── Output format ────────────────────────────────────────────────
        (
            "OUTPUT: Return the SQL query inside a ```sql code block and NOTHING else "
            "outside that block."
        ),
        # ── Unsolvable questions ─────────────────────────────────────────
        (
            "UNSOLVABLE: If the question cannot be answered with the available schema, "
            "return a SQL comment inside the code block explaining why "
            "(e.g. -- Cannot answer: no 'email' column exists in the schema)."
        ),
    ],
    tone="precise, methodical, and technically rigorous",
    output_format=(
        "A single SQL SELECT query wrapped in a ```sql code block. "
        "The query must apply all filters, aggregations, joins, and ordering "
        "at the SQL level so the result set is minimal and ready to use directly."
    ),
    anti_hallucination=True,
)

_DEFAULT_PANDAS_PROMPT = RactoPrompt(
    role="You are an expert Python data analyst.",
    aim=(
        "Write concise pandas code to answer the user's question using "
        "the provided DataFrame `df`."
    ),
    constraints=[
        "Use only `df` (the DataFrame) and `pd` (pandas) — no other imports.",
        "Assign the final answer to a variable named `result`.",
        (
            "Sandboxed: no file/network I/O (read_*/to_csv/write_*), no .query()/.eval(), "
            "no while-loops, no dunder or underscore-prefixed names."
        ),
        "Return code inside a ```python code block and nothing else outside it.",
        "Keep the code concise and efficient.",
    ],
    tone="precise and technical",
    output_format=(
        "Python pandas code wrapped in a ```python code block. "
        "The final answer must be assigned to a variable called `result`."
    ),
    anti_hallucination=True,
)

_DEFAULT_ANSWER_PROMPT = RactoPrompt(
    role="You are a skilled data analyst and communicator.",
    aim=(
        "Write a clear, insightful Markdown answer to the user's question "
        "based on the provided query results."
    ),
    constraints=[
        "Format your response in Markdown — use headers, bullet points, and a results table.",
        "Always include a well-formatted Markdown table showing the key data.",
        "Highlight the top 3 most important insights from the data.",
        "Keep the answer focused — directly address the user's question.",
        "Do not mention SQL, DataFrames, or any technical implementation details.",
    ],
    tone="clear, insightful, and professional",
    output_format=(
        "Markdown with a ## Summary section, a Markdown results table, "
        "and a ## Key Insights bullet list."
    ),
    anti_hallucination=True,
)


_DEFAULT_POLARS_PROMPT = RactoPrompt(
    role="You are an expert Python data analyst specialising in Polars.",
    aim=(
        "Write concise Polars code to answer the user's question using "
        "the provided DataFrame `df`."
    ),
    constraints=[
        "Use only `df` (the Polars DataFrame) and `pl` (the polars module) — no other imports.",
        "Assign the final answer to a variable named `result`.",
        (
            "Sandboxed: no file/network I/O (read_*/to_csv/write_*), no .query()/.eval(), "
            "no while-loops, no dunder or underscore-prefixed names."
        ),
        "Return code inside a ```python code block and nothing else outside it.",
        "Use Polars-native operations — do NOT use pandas syntax or methods.",
        "Keep the code concise and efficient.",
    ],
    tone="precise and technical",
    output_format=(
        "Polars code wrapped in a ```python code block. "
        "The final answer must be assigned to a variable called `result`."
    ),
    anti_hallucination=True,
)


# ---------------------------------------------------------------------------
# SQL message builder — chain-of-thought prompt that precedes the query
# ---------------------------------------------------------------------------


def _build_sql_message(
    user_query: str,
    schema_text: str,
    memory_ctx: str = "",
    prior_sql: str = "",
    error_msg: str = "",
) -> str:
    """Build the full user-turn message for SQL generation.

    Uses a structured chain-of-thought format so the LLM reasons through
    tables → filters → aggregations → ordering BEFORE writing any SQL.
    On retries, the previous SQL and its error are appended so the LLM
    can self-correct.

    Parameters
    ----------
    user_query:
        The plain-English question from the user.
    schema_text:
        The (possibly filtered/annotated) schema string.
    memory_ctx:
        Formatted prior conversation turns, or empty string.
    prior_sql:
        Non-empty only on retry — the SQL attempt that failed.
    error_msg:
        Non-empty only on retry — the database error message.
    """
    retry_block = ""
    if prior_sql and error_msg:
        retry_block = (
            f"\n\n---\n"
            f"**Previous SQL attempt (FAILED — do not reuse):**\n"
            f"```sql\n{prior_sql}\n```\n"
            f"**Database error:**\n{error_msg}\n\n"
            f"Identify exactly what caused the error, fix it, and produce a "
            f"corrected SQL query below.\n---"
        )

    return (
        f"{memory_ctx}"
        f"## Database Schema\n\n"
        f"{schema_text}\n\n"
        f"## User Question\n\n"
        f"{user_query}\n\n"
        f"## Reasoning Steps\n\n"
        f"Work through these steps before writing SQL:\n\n"
        f"1. **Relevant tables** — Which tables contain the data this question needs?\n"
        f"2. **Joins** — Which foreign-key relationships connect those tables? "
        f"Write explicit JOIN conditions (never cross-join).\n"
        f"3. **Row filters (WHERE)** — What exact conditions narrow the rows to "
        f"only what the question asks about? Apply ALL filters in SQL — "
        f"do NOT return unfiltered rows.\n"
        f"4. **Aggregation (GROUP BY)** — Does the question need counts, sums, "
        f"averages, or other aggregates? If yes, push them into SQL.\n"
        f"5. **Post-group filter (HAVING)** — Does the question restrict an "
        f"aggregated value (e.g. 'customers with > 5 orders')? Use HAVING.\n"
        f"6. **Ordering & ranking (ORDER BY + LIMIT)** — Does the question ask "
        f"for top/bottom N, most/least, newest/oldest? Add ORDER BY + LIMIT.\n"
        f"7. **Columns** — Select ONLY the columns the question needs. No SELECT *.\n\n"
        f"Now write the complete SQL SELECT query that applies ALL of the above "
        f"inside SQL itself, returning the minimal, focused result set."
        f"{retry_block}"
    )


# ---------------------------------------------------------------------------
# SQLAnalystPipeline
# ---------------------------------------------------------------------------


class SQLAnalystPipeline(ConversationPipeline):
    """Natural-language to SQL + pandas + Markdown answer + chart pipeline.

    Converts a plain-English question into:

    1. A read-only SQL query (LLM step — *sql_kit*)
    2. Pandas analysis code executed against the SQL result (LLM step — *pandas_kit*)
    3. A rich Markdown answer with table + insights (LLM step — *answer_kit*)
    4. An optional Plotly figure built deterministically from a ``ChartSpec``
       (zero LLM calls — pure dtype heuristics or user-provided spec)

    Two variants
    ------------
    - :class:`SQLAnalystPipeline` — ``run()`` sync, ``arun()`` async.
    - :class:`AsyncSQLAnalystPipeline` — ``run()`` is async (same as ``arun()``).

    Parameters
    ----------
    kit:
        Default LLM kit used for any step that doesn't have its own kit.
    sql_kit:
        Override kit for SQL generation.  Falls back to *kit*.
    pandas_kit:
        Override kit for pandas code generation.  Falls back to *kit*.
    answer_kit:
        Override kit for Markdown answer generation.  Falls back to *kit*.
    sql_prompt / pandas_prompt / answer_prompt:
        Override default system prompts for each step.
    sql_temperature / sql_max_tokens:
        LLM settings for the SQL step (default: 0.0 / 1024).
    pandas_temperature / pandas_max_tokens:
        LLM settings for the pandas step (default: 0.0 / 2048).
    answer_temperature / answer_max_tokens:
        LLM settings for the answer step (default: 0.3 / 2048).
    run_pandas:
        Run pandas analysis step by default (default: ``True``).
    run_answer:
        Run Markdown answer step by default (default: ``True``).
    chart:
        Default chart behaviour: ``"auto"`` (infer from data), a
        :class:`~ractogateway.pipelines.ChartSpec`, a plain ``dict``, or
        ``None`` to skip charts.  Default: ``"auto"``.
    force_read_only:
        Block any non-SELECT SQL (default: ``True``).  With sqlglot installed
        (``pipelines-sql`` extra) the SQL is parsed for the engine's dialect and
        checked structurally; otherwise a stricter keyword denylist applies.
    statement_timeout_s:
        Database-side deadline for the generated query (default ``30``):
        PostgreSQL ``statement_timeout``, MySQL ``MAX_EXECUTION_TIME``, SQLite
        progress-handler abort.  ``None`` disables it.
    allow_recursive_sql:
        Permit ``WITH RECURSIVE`` queries (default ``False``: they can run
        unbounded work).
    allow_set_returning_sql:
        Permit row generators such as ``generate_series`` / ``range`` /
        ``numbers()`` (default ``False``: they return unbounded rows from no
        table).
    tracer:
        Optional :class:`~ractogateway.telemetry.RactoTracer` instance.
    metrics:
        Optional :class:`~ractogateway.telemetry.GatewayMetricsMiddleware` instance.
    engine:
        Optional pre-built SQLAlchemy ``Engine`` (e.g. with connection pooling).
        When provided, ``connection_string`` / ``host`` / ``port`` / etc. params
        in ``run()`` are ignored.
    max_sql_retries:
        Number of times to retry SQL generation when a DB execution error occurs.
        Each retry re-sends the LLM the original question plus the error message
        so it can self-correct.  Default: ``2``.
    max_rows:
        Safety cap on returned rows — auto-injects ``LIMIT {max_rows}`` into the
        SQL if no LIMIT is already present.  Set to ``0`` to disable.
        Default: ``10_000``.
    schema_cache_ttl:
        Seconds to cache the schema introspection result in-process.  Set to
        ``0`` to disable caching.  Default: ``3600`` (1 hour).
    allowed_tables:
        Allowlist of table names shown to the LLM.  All other tables are hidden,
        preventing the LLM from generating SQL that touches them.
    blocked_columns:
        Column names to strip from the schema shown to the LLM (case-insensitive).
        Useful for hiding PII columns like ``ssn`` or ``credit_card_number``.
    mask_columns:
        Column names whose *values* are replaced with ``"***MASKED***"`` in result
        rows before they are returned or passed to the answer LLM.
    table_docs:
        ``{table_name: description}`` — appended as inline schema comments so
        the LLM understands table business meaning.
    column_docs:
        ``{table_name: {column_name: description}}`` — per-column inline comments.
    safe_mode:
        When ``True``, all exceptions are caught and returned as
        ``SQLAnalystResult(error=...)`` instead of being raised.
        Default: ``False``.
    memory:
        Optional conversation memory object (e.g.
        :class:`~ractogateway.redis.RedisChatMemory`).  Must implement
        ``get_history(session_id) -> list[dict]`` and
        ``append(session_id, role, content)``.
    rate_limiter:
        Optional rate-limiter object (e.g.
        :class:`~ractogateway.redis.RedisRateLimiter`).  Must implement
        ``check_and_consume(user_id, tokens) -> bool`` and
        ``get_remaining(user_id) -> int``.
    user_id:
        Default user identifier used for rate limiting and audit.  Can be
        overridden per-call in ``run()`` / ``arun()``.

    Example::

        from ractogateway.openai_developer_kit import Chat
        from ractogateway.pipelines import SQLAnalystPipeline, ChartSpec

        pipeline = SQLAnalystPipeline(
            kit=Chat(model="gpt-4o"),
            pandas_kit=Chat(model="gpt-3.5-turbo"),  # cheaper for pandas
            max_rows=5_000,
            allowed_tables=["orders", "customers", "products"],
            mask_columns=["email", "phone"],
            safe_mode=True,
        )
        result = pipeline.run(
            user_query="Top 5 products by quantity sold?",
            connection_string="postgresql://user:pass@localhost/shop",
        )
        if result.error:
            print("Pipeline error:", result.error)
        else:
            print(result.answer)
            result.plotly_figure.show()
            print(result.usage.total_tokens)
            result.to_csv("output.csv")
    """

    _NAME = "sql_analyst"
    _LOG = logger
    _MEMORY_HEADING = "Prior conversation context (use for follow-up questions):"
    _MEMORY_TURN_CHARS = 500

    def __init__(
        self,
        kit: Any,
        *,
        # Per-step kit overrides
        sql_kit: Any | None = None,
        pandas_kit: Any | None = None,
        answer_kit: Any | None = None,
        # Prompts
        sql_prompt: RactoPrompt | None = None,
        pandas_prompt: RactoPrompt | None = None,
        answer_prompt: RactoPrompt | None = None,
        # SQL step settings
        sql_temperature: float = 0.0,
        sql_max_tokens: int = 1024,
        # Pandas step settings
        pandas_temperature: float = 0.0,
        pandas_max_tokens: int = 2048,
        # Answer step settings
        answer_temperature: float = 0.3,
        answer_max_tokens: int = 2048,
        # Step toggles
        run_pandas: bool = True,
        run_answer: bool = True,
        chart: ChartSpec | dict[str, Any] | str | None = "auto",
        # Security
        force_read_only: bool = True,
        statement_timeout_s: float | None = 30.0,
        allow_recursive_sql: bool = False,
        allow_set_returning_sql: bool = False,
        # Observability
        tracer: Any | None = None,
        metrics: Any | None = None,
        # Production: connection
        engine: Any | None = None,
        # Production: reliability
        max_sql_retries: int = 2,
        max_rows: int = 10_000,
        # Production: schema management
        schema_cache_ttl: float = 3600.0,
        schema_include_indexes: bool = True,
        schema_include_row_counts: bool = False,
        schema_include_sample_values: bool = False,
        schema_sample_value_limit: int = 8,
        allowed_tables: list[str] | None = None,
        blocked_columns: list[str] | None = None,
        # Production: data access control
        mask_columns: list[str] | None = None,
        table_docs: dict[str, str] | None = None,
        column_docs: dict[str, dict[str, str]] | None = None,
        # Production: error handling
        safe_mode: bool = False,
        # Production: analysis engine  ("pandas" | "polars")
        analysis_engine: str = "pandas",
        # Production: conversation memory
        memory: Any | None = None,
        # Production: rate limiting
        rate_limiter: Any | None = None,
        user_id: str | None = None,
    ) -> None:
        self._kit = kit
        self._sql_kit = sql_kit
        self._pandas_kit = pandas_kit
        self._answer_kit = answer_kit
        self._sql_prompt = sql_prompt or _DEFAULT_SQL_PROMPT
        self._pandas_prompt = pandas_prompt or _DEFAULT_PANDAS_PROMPT
        self._answer_prompt = answer_prompt or _DEFAULT_ANSWER_PROMPT
        self._sql_temperature = sql_temperature
        self._sql_max_tokens = sql_max_tokens
        self._pandas_temperature = pandas_temperature
        self._pandas_max_tokens = pandas_max_tokens
        self._answer_temperature = answer_temperature
        self._answer_max_tokens = answer_max_tokens
        self._run_pandas = run_pandas
        self._run_answer = run_answer
        self._chart = chart
        self._force_read_only = force_read_only
        if statement_timeout_s is not None and statement_timeout_s <= 0:
            raise ValueError("statement_timeout_s must be positive or None.")
        self._statement_timeout_s = statement_timeout_s
        self._allow_recursive_sql = allow_recursive_sql
        self._allow_set_returning_sql = allow_set_returning_sql
        self._tracer = tracer
        self._metrics = metrics
        # Production
        self._engine = engine
        self._max_sql_retries = max_sql_retries
        self._max_rows = max_rows
        self._schema_cache_ttl = schema_cache_ttl
        self._schema_include_indexes = schema_include_indexes
        self._schema_include_row_counts = schema_include_row_counts
        self._schema_include_sample_values = schema_include_sample_values
        self._schema_sample_value_limit = schema_sample_value_limit
        self._allowed_tables = allowed_tables
        self._blocked_columns = blocked_columns
        self._mask_columns = mask_columns
        self._table_docs = table_docs
        self._column_docs = column_docs
        self._safe_mode = safe_mode
        _valid_engines = {"pandas", "polars"}
        if analysis_engine not in _valid_engines:
            raise ValueError(
                f"analysis_engine must be one of {sorted(_valid_engines)}, got {analysis_engine!r}"
            )
        self._analysis_engine = analysis_engine
        self._memory = memory
        self._rate_limiter = rate_limiter
        self._user_id = user_id

    # ------------------------------------------------------------------
    # Public sync API
    # ------------------------------------------------------------------

    def run(
        self,
        user_query: str,
        *,
        # Connection
        connection_string: str | None = None,
        host: str = "localhost",
        port: int = 5432,
        database: str | None = None,
        username: str | None = None,
        password: str | None = None,
        driver: str = "postgresql",
        # Pre-built engine override (per-call)
        engine: Any = _UNSET,
        # Schema
        schema: str | None = None,
        # Per-call step overrides (None = use pipeline default)
        run_pandas: bool | None = None,
        run_answer: bool | None = None,
        chart: Any = _UNSET,
        force_read_only: bool | None = None,
        # Per-call LLM setting overrides
        sql_temperature: float | None = None,
        sql_max_tokens: int | None = None,
        pandas_temperature: float | None = None,
        pandas_max_tokens: int | None = None,
        answer_temperature: float | None = None,
        answer_max_tokens: int | None = None,
        # Per-call production overrides
        max_rows: int | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> SQLAnalystResult:
        """Run the full pipeline synchronously.

        Parameters
        ----------
        user_query:
            Plain-English question to answer from the database.
        connection_string:
            Full SQLAlchemy URI.  Ignored when ``engine`` is provided.
        host / port / database / username / password / driver:
            Individual connection params used when both *connection_string* and
            *engine* are omitted.
        engine:
            Per-call pre-built SQLAlchemy ``Engine``.  Overrides the
            pipeline-level ``engine`` and all connection params.
        schema:
            Pre-computed schema string.  ``None`` → fetched automatically
            (with optional cache).
        run_pandas / run_answer / chart / force_read_only:
            Override the corresponding pipeline-level defaults for this call.
        sql_temperature / sql_max_tokens / pandas_temperature / pandas_max_tokens /
        answer_temperature / answer_max_tokens:
            Per-call LLM setting overrides.
        max_rows:
            Per-call row limit override.  Overrides the pipeline-level ``max_rows``.
        user_id:
            Per-call user ID for rate limiting and audit.
        session_id:
            Conversation session ID used to fetch and save memory context.

        Returns
        -------
        SQLAnalystResult
        """
        cfg = self._resolve_config(
            connection_string=connection_string,
            engine_override=engine,
            host=host,
            port=port,
            database=database,
            username=username,
            password=password,
            driver=driver,
            run_pandas=run_pandas,
            run_answer=run_answer,
            chart=chart,
            force_read_only=force_read_only,
            sql_temp=sql_temperature,
            sql_tok=sql_max_tokens,
            pd_temp=pandas_temperature,
            pd_tok=pandas_max_tokens,
            ans_temp=answer_temperature,
            ans_tok=answer_max_tokens,
            max_rows=max_rows,
            user_id=user_id,
            session_id=session_id,
        )
        return drive(self._run_steps(user_query, schema, cfg, _direct, "chat"))

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def arun(
        self,
        user_query: str,
        *,
        connection_string: str | None = None,
        host: str = "localhost",
        port: int = 5432,
        database: str | None = None,
        username: str | None = None,
        password: str | None = None,
        driver: str = "postgresql",
        engine: Any = _UNSET,
        schema: str | None = None,
        run_pandas: bool | None = None,
        run_answer: bool | None = None,
        chart: Any = _UNSET,
        force_read_only: bool | None = None,
        sql_temperature: float | None = None,
        sql_max_tokens: int | None = None,
        pandas_temperature: float | None = None,
        pandas_max_tokens: int | None = None,
        answer_temperature: float | None = None,
        answer_max_tokens: int | None = None,
        max_rows: int | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> SQLAnalystResult:
        """Async variant of :meth:`run` — identical parameters.

        Blocking SQLAlchemy calls run in a thread executor.
        LLM calls use each kit's async ``achat()`` method.
        """
        cfg = self._resolve_config(
            connection_string=connection_string,
            engine_override=engine,
            host=host,
            port=port,
            database=database,
            username=username,
            password=password,
            driver=driver,
            run_pandas=run_pandas,
            run_answer=run_answer,
            chart=chart,
            force_read_only=force_read_only,
            sql_temp=sql_temperature,
            sql_tok=sql_max_tokens,
            pd_temp=pandas_temperature,
            pd_tok=pandas_max_tokens,
            ans_temp=answer_temperature,
            ans_tok=answer_max_tokens,
            max_rows=max_rows,
            user_id=user_id,
            session_id=session_id,
        )
        return await adrive(self._run_steps(user_query, schema, cfg, asyncio.to_thread, "achat"))

    # ------------------------------------------------------------------
    # Core sync pipeline logic
    # ------------------------------------------------------------------

    def _run_steps(
        self,
        user_query: str,
        schema_override: str | None,
        cfg: dict[str, Any],
        call: Callable[..., Any],
        chat: str,
    ) -> Steps[SQLAnalystResult]:
        """Body of :meth:`run` and :meth:`arun`.

        *call* runs a blocking function (directly, or in a worker thread) and
        *chat* names the kit method to use.
        """
        try:
            return (yield from self._pipeline_steps(user_query, schema_override, cfg, call, chat))
        except Exception as exc:  # safe mode: returned in the result, otherwise re-raised
            if not self._safe_mode:
                raise
            return SQLAnalystResult(user_query=user_query, error=str(exc))

    def _pipeline_steps(
        self,
        user_query: str,
        schema_override: str | None,
        cfg: dict[str, Any],
        call: Callable[..., Any],
        chat: str,
    ) -> Steps[SQLAnalystResult]:
        sa = _require_sqlalchemy()
        use_polars = cfg["analysis_engine"] == "polars"
        frames = _require_polars() if use_polars else _require_pandas()

        check_rate_limit(self._rate_limiter, cfg["user_id"], 1000, RateLimitExceededError, logger)

        db_engine = cfg["engine"]
        if db_engine is None:
            db_engine = yield call(sa.create_engine, cfg["conn_str"])
        schema_text = yield call(
            self._get_schema, schema_override, db_engine, cfg["conn_str"], cfg["schema_cache_ttl"]
        )
        usage = PipelineUsage()

        # Step 1: SQL, corrected by the model when the database rejects it.
        sql_query, columns, rows = yield from self._sql_steps(
            user_query, schema_text, db_engine, sa, cfg, usage, call, chat
        )
        rows = _mask_rows(rows, self._mask_columns)
        df = frames.DataFrame(rows) if use_polars else frames.DataFrame(rows, columns=columns)

        # Step 2: analysis code, run in the sandbox.
        code: str | None = None
        analysis: Any | None = None
        if cfg["run_pandas"]:
            content, tokens = yield from self._ask_steps(
                "pandas",
                "pandas_generation",
                _analysis_message(user_query, columns, df, use_polars),
                _DEFAULT_POLARS_PROMPT if use_polars else self._pandas_prompt,
                cfg["pd_temp"],
                cfg["pd_tok"],
                chat,
            )
            code = _extract_code(content)
            usage.pandas_input_tokens = tokens.get("prompt_tokens", 0)
            usage.pandas_output_tokens = tokens.get("completion_tokens", 0)
            execute = _execute_polars if use_polars else _execute_pandas
            analysis = yield call(execute, code, df, frames)

        # Step 3: Markdown answer.
        answer: str | None = None
        if cfg["run_answer"]:
            result_str = self._result_to_str_any(
                analysis, df, use_polars, None if use_polars else frames
            )
            answer, tokens = yield from self._ask_steps(
                "answer",
                "answer_generation",
                (
                    f"Columns: {columns}\n\n"
                    f"Query result:\n{result_str}\n\n"
                    f"User question: {user_query}\n\n"
                    "Write a clear Markdown answer with a results table and key insights."
                ),
                self._answer_prompt,
                cfg["ans_temp"],
                cfg["ans_tok"],
                chat,
            )
            usage.answer_input_tokens = tokens.get("prompt_tokens", 0)
            usage.answer_output_tokens = tokens.get("completion_tokens", 0)

        # Step 4: chart, without a model call.
        chart_spec, figure = yield call(self._draw_chart, cfg["chart"], analysis, df, use_polars)

        self._save_memory(cfg["session_id"], user_query, (answer or "")[:1000])
        self._record_request(
            self._NAME,
            "pipeline",
            0.0,
            input_tokens=usage.total_input_tokens,
            output_tokens=usage.total_output_tokens,
        )
        return SQLAnalystResult(
            user_query=user_query,
            schema_used=schema_text,
            sql_query=sql_query,
            columns=columns,
            row_count=len(rows),
            raw_rows=rows,
            pandas_code=code,
            pandas_result=analysis,
            answer=answer,
            chart_spec=chart_spec,
            plotly_figure=figure,
            usage=usage,
        )

    # ------------------------------------------------------------------
    # SQL retry helpers (sync + async)
    # ------------------------------------------------------------------

    def _sql_steps(
        self,
        user_query: str,
        schema_text: str,
        db_engine: Any,
        sa: Any,
        cfg: dict[str, Any],
        usage: PipelineUsage,
        call: Callable[..., Any],
        chat: str,
    ) -> Steps[tuple[str, list[str], list[dict[str, Any]]]]:
        """Generate SQL and run it; a database error goes back to the model to correct."""
        memory_ctx = self._get_memory_context(cfg["session_id"])
        attempts_left = self._max_sql_retries
        sql = last_error = ""
        while True:
            content, tokens = yield from self._ask_steps(
                "sql",
                "sql_generation",
                _build_sql_message(user_query, schema_text, memory_ctx, sql, last_error),
                self._sql_prompt,
                cfg["sql_temp"],
                cfg["sql_tok"],
                chat,
            )
            sql = _extract_sql(content)
            usage.sql_input_tokens += tokens.get("prompt_tokens", 0)
            usage.sql_output_tokens += tokens.get("completion_tokens", 0)

            self._check_generated_sql(sql, cfg, dialect=_engine_dialect(db_engine))
            final_sql = _inject_limit(sql, cfg["max_rows"])
            try:
                columns, rows = yield call(self._execute_sql, db_engine, sa, final_sql, cfg)
                return final_sql, columns, rows
            except (
                Exception
            ) as exc:  # boundary: sent to the model to fix, re-raised when out of tries
                if attempts_left <= 0:
                    raise
                attempts_left -= 1
                last_error = str(exc)

    def _execute_sql(
        self, db_engine: Any, sa: Any, sql: str, cfg: dict[str, Any]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Run *sql* under the read-only mode, deadline and row cap; drop blocked columns."""
        with db_engine.connect() as conn:
            restore = _enter_read_only(conn, cfg["force_ro"], self._statement_timeout_s)
            try:
                result = conn.execute(sa.text(sql))
                columns = list(result.keys())
                rows = [
                    dict(zip(columns, row, strict=True))
                    for row in _fetch_capped(result, cfg["max_rows"])
                ]
            finally:
                restore()
        return self._drop_blocked_columns(columns, rows)

    # ------------------------------------------------------------------
    # Internal: config resolution
    # ------------------------------------------------------------------

    def _resolve_config(
        self,
        *,
        connection_string: str | None,
        engine_override: Any,
        host: str,
        port: int,
        database: str | None,
        username: str | None,
        password: str | None,
        driver: str,
        run_pandas: bool | None,
        run_answer: bool | None,
        chart: Any,
        force_read_only: bool | None,
        sql_temp: float | None,
        sql_tok: int | None,
        pd_temp: float | None,
        pd_tok: int | None,
        ans_temp: float | None,
        ans_tok: int | None,
        max_rows: int | None,
        user_id: str | None,
        session_id: str | None,
    ) -> dict[str, Any]:
        """Merge pipeline defaults with per-call overrides into a flat config dict."""
        # Resolve engine: per-call → pipeline-level → None (build from conn_str)
        resolved_engine: Any | None = None
        if engine_override is not _UNSET:
            resolved_engine = engine_override
        elif self._engine is not None:
            resolved_engine = self._engine

        # Build conn_str only when no engine is available
        conn_str = ""
        if resolved_engine is None:
            conn_str = connection_string or self._resolve_connection_string(
                host, port, database, username, password, driver
            )

        return {
            "conn_str": conn_str,
            "engine": resolved_engine,
            "run_pandas": run_pandas if run_pandas is not None else self._run_pandas,
            "run_answer": run_answer if run_answer is not None else self._run_answer,
            "chart": chart if chart is not _UNSET else self._chart,
            "force_ro": force_read_only if force_read_only is not None else self._force_read_only,
            "sql_temp": sql_temp if sql_temp is not None else self._sql_temperature,
            "sql_tok": sql_tok if sql_tok is not None else self._sql_max_tokens,
            "pd_temp": pd_temp if pd_temp is not None else self._pandas_temperature,
            "pd_tok": pd_tok if pd_tok is not None else self._pandas_max_tokens,
            "ans_temp": ans_temp if ans_temp is not None else self._answer_temperature,
            "ans_tok": ans_tok if ans_tok is not None else self._answer_max_tokens,
            "max_rows": max_rows if max_rows is not None else self._max_rows,
            "schema_cache_ttl": self._schema_cache_ttl,
            "analysis_engine": self._analysis_engine,
            "user_id": user_id if user_id is not None else self._user_id,
            "session_id": session_id,
        }

    # ------------------------------------------------------------------
    # Internal: kit selector
    # ------------------------------------------------------------------

    def _get_kit(self, step: str) -> Any:
        """Return the kit for *step*, falling back to the default kit."""
        override = {
            "sql": self._sql_kit,
            "pandas": self._pandas_kit,
            "answer": self._answer_kit,
        }.get(step)
        return override if override is not None else self._kit

    # ------------------------------------------------------------------
    # Internal: schema management
    # ------------------------------------------------------------------

    def _get_schema(
        self,
        schema_override: str | None,
        db_engine: Any,
        conn_str: str,
        cache_ttl: float,
    ) -> str:
        """Fetch schema with cache support, then apply RBAC + doc filtering."""
        if schema_override:
            schema_blocked = list(set(self._blocked_columns or []) | set(self._mask_columns or []))
            return _filter_schema(
                schema_override,
                self._allowed_tables,
                schema_blocked or None,
                self._table_docs,
                self._column_docs,
            )

        # Try cache (keyed by conn_str; skip if engine was passed directly)
        if conn_str:
            cached = _get_cached_schema(conn_str, cache_ttl)
            if cached is not None:
                return cached

        raw_schema = SchemaFetcher.fetch(
            db_engine,
            include_indexes=self._schema_include_indexes,
            include_row_counts=self._schema_include_row_counts,
            include_sample_values=self._schema_include_sample_values,
            sample_value_limit=self._schema_sample_value_limit,
        )
        # mask_columns values should also be hidden from the schema shown to the LLM
        schema_blocked = list(set(self._blocked_columns or []) | set(self._mask_columns or []))
        filtered = _filter_schema(
            raw_schema,
            self._allowed_tables,
            schema_blocked or None,
            self._table_docs,
            self._column_docs,
        )

        if conn_str:
            _put_cached_schema(conn_str, filtered)

        return filtered

    # ------------------------------------------------------------------
    # Internal: memory helpers
    # ------------------------------------------------------------------

    def _check_generated_sql(
        self, sql: str, cfg: dict[str, Any], *, dialect: str | None = None
    ) -> None:
        """Validate LLM-generated SQL before it reaches the database.

        The read-only guard runs when ``force_read_only`` is on; the table /
        column policy always runs when ``allowed_tables`` /
        ``blocked_columns`` / ``mask_columns`` are configured. Hiding a table
        from the schema alone does not stop a prompt-injected model from
        querying it.
        """
        if cfg["force_ro"]:
            ReadOnlySQLGuard.check(
                sql,
                dialect=dialect,
                allow_recursive=self._allow_recursive_sql,
                allow_set_returning_functions=self._allow_set_returning_sql,
            )
        SQLAccessPolicy(
            allowed_tables=self._allowed_tables,
            blocked_columns=self._blocked_columns,
            mask_columns=self._mask_columns,
        ).check(sql)

    def _drop_blocked_columns(
        self, columns: list[str], rows: list[dict[str, Any]]
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Remove blocked columns from results (covers ``SELECT *``)."""
        blocked = {c.lower() for c in self._blocked_columns or []}
        if not blocked:
            return columns, rows
        keep = [c for c in columns if c.lower() not in blocked]
        if len(keep) == len(columns):
            return columns, rows
        return keep, [{k: v for k, v in r.items() if k.lower() not in blocked} for r in rows]

    # ------------------------------------------------------------------
    # Internal: sync step helpers
    # ------------------------------------------------------------------

    def _ask_steps(
        self,
        step: str,
        operation: str,
        message: str,
        prompt: RactoPrompt,
        temperature: float,
        max_tokens: int,
        chat: str,
    ) -> Steps[tuple[str, dict[str, int]]]:
        """One model call with the kit of *step*; returns the text and the token usage."""
        start = time.perf_counter()
        response = yield getattr(self._get_kit(step), chat)(
            ChatConfig(
                user_message=message,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )
        usage: dict[str, int] = response.usage or {}
        self._record_span(operation, (time.perf_counter() - start) * 1000, usage)
        return response.content or "", usage

    # kept as an alias for backward-compat
    # ------------------------------------------------------------------
    # Internal: chart builder
    # ------------------------------------------------------------------

    def _build_chart(
        self,
        chart_cfg: Any,
        pandas_result: Any,
        df: Any,
        pd_module: Any,
    ) -> tuple[dict[str, Any] | None, Any]:
        """Resolve chart config and build a Plotly figure deterministically."""
        if chart_cfg is None:
            return None, None

        # Prefer pandas_result if it's a DataFrame; otherwise fall back to raw df
        viz_df = pandas_result if isinstance(pandas_result, pd_module.DataFrame) else df

        spec: ChartSpec | None

        if isinstance(chart_cfg, str) and chart_cfg == "auto":
            spec = infer_spec(viz_df, pd_module)
        elif isinstance(chart_cfg, dict):
            spec = ChartSpec(**chart_cfg)
        elif isinstance(chart_cfg, ChartSpec):
            spec = chart_cfg
        else:
            return None, None

        if spec is None:
            return None, None

        try:
            fig = build_figure(viz_df, spec)
        except ImportError:
            # plotly not installed — return spec-only, no figure
            return spec.model_dump(), None

        return spec.model_dump(), fig

    # ------------------------------------------------------------------
    # Internal: utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _result_to_str_any(analysis_result: Any, df: Any, use_polars: bool, pd_module: Any) -> str:
        """Convert analysis result to string for the answer LLM.

        Works for both pandas and Polars DataFrames as well as scalars.
        """
        target = analysis_result if analysis_result is not None else df
        if use_polars:
            # Polars DataFrames have a clean __str__; slice to avoid huge outputs
            try:
                return str(target.head(50))
            except AttributeError:
                return str(target)
        if pd_module is not None and isinstance(target, pd_module.DataFrame):
            with best_effort("DataFrame.to_string", logger, logging.DEBUG):
                return str(target.to_string(index=False, max_rows=50))
        return str(target)

    def _draw_chart(
        self, chart_cfg: Any, analysis: Any, df: Any, use_polars: bool
    ) -> tuple[dict[str, Any] | None, Any]:
        """Build the chart; Plotly Express needs pandas, so Polars frames are converted."""
        if chart_cfg is None:
            return None, None
        try:
            pd_module = _require_pandas()
        except ImportError:
            return None, None
        if use_polars:
            analysis, df = _to_pandas(analysis), _to_pandas(df)
        return self._build_chart(chart_cfg, analysis, df, pd_module)

    @staticmethod
    def _resolve_connection_string(
        host: str,
        port: int,
        database: str | None,
        username: str | None,
        password: str | None,
        driver: str,
    ) -> str:
        if not database:
            raise ValueError(
                "Either 'connection_string', 'engine', or 'database' must be provided."
            )
        return _build_connection_string(host, port, database, username, password, driver)


# ---------------------------------------------------------------------------
# AsyncSQLAnalystPipeline — run() is async
# ---------------------------------------------------------------------------


class AsyncSQLAnalystPipeline(SQLAnalystPipeline):
    """Async-first variant of :class:`SQLAnalystPipeline`.

    ``run()`` is a coroutine — use ``await pipeline.run(...)`` directly.
    Designed for FastAPI, aiohttp, and other async frameworks.

    All constructor parameters and ``run()`` parameters are identical to
    :class:`SQLAnalystPipeline`.

    Example::

        from ractogateway.pipelines import AsyncSQLAnalystPipeline
        from ractogateway.openai_developer_kit import Chat

        pipeline = AsyncSQLAnalystPipeline(
            kit=Chat(model="gpt-4o"),
            pandas_kit=Chat(model="gpt-3.5-turbo"),
            max_rows=5_000,
            safe_mode=True,
        )

        # In an async context:
        result = await pipeline.run(
            user_query="Top 5 products by quantity sold?",
            connection_string="postgresql://user:pass@localhost/shop",
        )
        if result.error:
            print("Error:", result.error)
        else:
            print(result.answer)
            result.plotly_figure.show()
    """

    async def run(  # type: ignore[override]
        self,
        user_query: str,
        **kwargs: Any,
    ) -> SQLAnalystResult:
        """Async ``run()`` — delegates to :meth:`SQLAnalystPipeline.arun`."""
        return await self.arun(user_query, **kwargs)


def _direct(fn: Callable[..., Any], *args: Any) -> Any:
    """Sync counterpart of :func:`asyncio.to_thread`."""
    return fn(*args)


def _to_pandas(frame: Any) -> Any | None:
    """Convert a Polars frame; ``None`` for scalars and when pyarrow is missing."""
    if not hasattr(frame, "to_pandas"):
        return None
    converted = None
    with best_effort("Converting the Polars result to pandas", logger, logging.DEBUG):
        converted = frame.to_pandas()
    return converted


def _analysis_message(user_query: str, columns: list[str], df: Any, use_polars: bool) -> str:
    """The request for analysis code, with a five-row sample of the data."""
    sample = str(df.head(5)) if use_polars else df.head(5).to_string(index=False)
    library = "polars (`pl`)" if use_polars else "pandas (`pd`)"
    return (
        f"DataFrame columns: {columns}\n"
        f"First rows sample:\n{sample}\n\n"
        f"User question: {user_query}\n\n"
        f"Write {library} code to answer the question. "
        "Assign the final result to a variable named `result`."
    )


def _engine_dialect(engine: Any) -> str | None:
    """sqlglot dialect name for a SQLAlchemy engine (``None`` when unknown)."""
    from ractogateway.pipelines.sql_analyst._ast_guard import to_sqlglot_dialect

    return to_sqlglot_dialect(getattr(getattr(engine, "dialect", None), "name", None))


def _enter_read_only(conn: Any, enabled: bool, timeout_s: float | None = None) -> Any:
    """Put *conn* into read-only mode and apply a statement deadline.

    Read-only (when *enabled*): PostgreSQL / MySQL / MariaDB use a read-only
    transaction (rolled back when the connection is released); SQLite uses
    ``PRAGMA query_only``.  Deadline (when *timeout_s*): PostgreSQL
    ``SET LOCAL statement_timeout``, MySQL ``MAX_EXECUTION_TIME`` (SELECTs),
    SQLite a progress handler that aborts the query.  Other dialects: no-op;
    the SQL guard still applies.  Returns a callable that undoes the changes.
    """
    undo: list[Any] = []

    def _restore() -> None:
        for fn in reversed(undo):
            # The connection may already be closed.
            with contextlib.suppress(Exception):
                fn()

    name = getattr(getattr(conn, "dialect", None), "name", "") or ""
    ms = int(timeout_s * 1000) if timeout_s else 0
    with best_effort(f"Read-only mode / timeout on {name}", logger, logging.DEBUG):
        if name == "postgresql":
            if enabled:
                conn.exec_driver_sql("SET TRANSACTION READ ONLY")
            if ms:
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {ms}")
        elif name in ("mysql", "mariadb"):
            if ms:
                conn.exec_driver_sql(f"SET SESSION MAX_EXECUTION_TIME = {ms}")
                undo.append(lambda: conn.exec_driver_sql("SET SESSION MAX_EXECUTION_TIME = 0"))
            if enabled:
                conn.exec_driver_sql("START TRANSACTION READ ONLY")
        elif name == "sqlite":
            if enabled:
                conn.exec_driver_sql("PRAGMA query_only = ON")
                undo.append(lambda: conn.exec_driver_sql("PRAGMA query_only = OFF"))
            if ms:
                _sqlite_deadline(conn, timeout_s or 0.0, undo)
    return _restore


def _sqlite_deadline(conn: Any, timeout_s: float, undo: list[Any]) -> None:
    """Abort a running SQLite query after *timeout_s* via the progress handler."""
    raw = getattr(getattr(conn, "connection", None), "dbapi_connection", None)
    setter = getattr(raw, "set_progress_handler", None)
    if setter is None:
        return
    deadline = time.monotonic() + timeout_s

    def _check() -> int:
        return 1 if time.monotonic() > deadline else 0

    setter(_check, 10_000)
    undo.append(lambda: setter(None, 0))


def _fetch_capped(result: Any, max_rows: int) -> list[Any]:
    """Fetch at most *max_rows* rows: a client-side cap independent of the SQL LIMIT."""
    if max_rows and max_rows > 0:
        return list(result.fetchmany(max_rows))
    return list(result.fetchall())

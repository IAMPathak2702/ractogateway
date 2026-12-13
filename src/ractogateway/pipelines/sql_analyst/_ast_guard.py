"""Parser-based (sqlglot) checks for LLM-generated SQL.

The lexical guard in :mod:`._guard` is a keyword denylist: it rejects ordinary
queries that merely *mention* a keyword (``REPLACE(name, ...)``, a column
called ``comment`` / ``release`` / ``lock``) and cannot see query shape.  When
`sqlglot <https://github.com/tobymao/sqlglot>`_ is installed (it ships with the
``pipelines-sql`` extra) the generated SQL is parsed for the target dialect and
checked structurally:

* exactly one statement whose root is a query (SELECT / set operation / VALUES);
* no write, DDL, session or admin node anywhere in the tree (``SELECT ... INTO``,
  data-modifying CTEs, ``COPY``, ``SET`` ...);
* no system catalogs (``pg_catalog``, ``information_schema``, ``pg_*`` tables,
  ``sqlite_master``, ``mysql.*`` ...) and no server-introspection functions
  (``version()``, ``current_setting()``, ``pg_*()``, ``lo_*()`` ...);
* no recursive CTEs (unbounded work) unless explicitly allowed;
* at most ``max_unconditioned_joins`` joins without ``ON`` / ``USING``
  (cartesian-product blow-ups).

Cost is bounded separately by the pipeline's ``statement_timeout_s`` and
``max_rows``.  None of this replaces a least-privilege, read-only database role.
"""

from __future__ import annotations

from typing import Any

from ractogateway.pipelines.sql_analyst._models import ReadOnlyViolationError

#: SQLAlchemy dialect name -> sqlglot dialect name.
_DIALECTS: dict[str, str] = {
    "postgresql": "postgres",
    "mysql": "mysql",
    "mariadb": "mysql",
    "sqlite": "sqlite",
    "mssql": "tsql",
    "oracle": "oracle",
    "snowflake": "snowflake",
    "bigquery": "bigquery",
    "duckdb": "duckdb",
    "redshift": "redshift",
    "trino": "trino",
    "clickhouse": "clickhouse",
    "databricks": "databricks",
}

_FORBIDDEN_NODES: tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Drop",
    "Alter",
    "Command",
    "Into",
    "Copy",
    "Lock",
    "Set",
    "Pragma",
    "Use",
    "Transaction",
    "Commit",
    "Rollback",
    "LoadData",
    "Grant",
    "Kill",
    "Describe",
    "Show",
)

_SYSTEM_SCHEMAS = frozenset(
    {"pg_catalog", "information_schema", "mysql", "sys", "performance_schema", "pg_toast"}
)
_SYSTEM_TABLES = frozenset({"sqlite_master", "sqlite_schema", "sqlite_temp_master"})

_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "version",
        "currentversion",
        "current_setting",
        "set_config",
        "inet_server_addr",
        "inet_server_port",
        "load_file",
        "sys_exec",
        "sys_eval",
        "sleep",
        "benchmark",
        "query_to_xml",
        "query_to_json",
        "database_to_xml",
        "table_to_xml",
    }
)
_FORBIDDEN_FUNCTION_PREFIXES: tuple[str, ...] = ("pg_", "lo_", "dblink", "xp_", "sp_", "dbms_")


def sqlglot_available() -> bool:
    """``True`` when sqlglot can be imported."""
    try:
        import sqlglot  # noqa: F401
    except ImportError:
        return False
    return True


def to_sqlglot_dialect(sqlalchemy_name: str | None) -> str | None:
    """Map a SQLAlchemy dialect name to sqlglot's (``None`` = generic SQL)."""
    if not sqlalchemy_name:
        return None
    return _DIALECTS.get(sqlalchemy_name.lower())


def _function_name(node: Any, exp: Any) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return type(node).__name__.lower()


def _parse_single(sql: str, dialect: str | None) -> Any | None:
    """The one parsed statement, ``None`` if sqlglot is missing or cannot parse."""
    try:
        import sqlglot
        from sqlglot.errors import ParseError, TokenError
    except ImportError:
        return None
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except (ParseError, TokenError, ValueError):
        return None
    if len(statements) != 1:
        raise ReadOnlyViolationError(
            "Generated SQL contains multiple statements; only a single query is permitted."
        )
    return statements[0]


def _check_table(node: Any, dialect: str | None) -> None:
    name = str(node.name).lower()
    schema = str(node.args.get("db") or "").lower().strip('"')
    if (
        schema in _SYSTEM_SCHEMAS
        or name in _SYSTEM_TABLES
        or name in _SYSTEM_SCHEMAS
        or name.startswith("pg_")
    ):
        raise ReadOnlyViolationError(
            f"Generated SQL reads system catalog {node.sql(dialect=dialect)!r}."
        )


def _check_function(node: Any, exp: Any) -> None:
    fname = _function_name(node, exp)
    if fname in _FORBIDDEN_FUNCTIONS or fname.startswith(_FORBIDDEN_FUNCTION_PREFIXES):
        raise ReadOnlyViolationError(
            f"Generated SQL calls a disallowed server function: {fname!r}."
        )


def _check_node(
    node: Any, exp: Any, forbidden: tuple[type, ...], dialect: str | None, allow_recursive: bool
) -> None:
    if isinstance(node, forbidden):
        raise ReadOnlyViolationError(
            f"Generated SQL contains a disallowed operation: {type(node).__name__.upper()}."
        )
    if isinstance(node, exp.With) and node.args.get("recursive") and not allow_recursive:
        raise ReadOnlyViolationError(
            "Generated SQL uses a recursive CTE, which can run unbounded work."
        )
    if isinstance(node, exp.Table):
        _check_table(node, dialect)
    if isinstance(node, exp.Func):
        _check_function(node, exp)


def _check_joins(root: Any, exp: Any, max_unconditioned_joins: int) -> None:
    unconditioned = sum(
        1 for j in root.find_all(exp.Join) if not j.args.get("on") and not j.args.get("using")
    )
    if unconditioned > max_unconditioned_joins:
        raise ReadOnlyViolationError(
            f"Generated SQL has {unconditioned} joins without ON/USING (cartesian products); "
            f"at most {max_unconditioned_joins} allowed."
        )


def check_sql_ast(
    sql: str,
    *,
    dialect: str | None = None,
    allow_recursive: bool = False,
    max_unconditioned_joins: int = 1,
) -> bool:
    """Structurally validate *sql*.

    Returns ``True`` when the SQL was parsed and passed every check, ``False``
    when sqlglot is unavailable or cannot parse it (the caller then keeps the
    stricter lexical keyword check).  Raises :class:`ReadOnlyViolationError`
    on a violation.
    """
    root = _parse_single(sql, dialect)
    if root is None:
        return False
    from sqlglot import exp

    if not isinstance(root, (exp.Query, exp.Values)):
        raise ReadOnlyViolationError(
            f"Generated SQL must be a single SELECT query, got {type(root).__name__}."
        )
    forbidden = tuple(getattr(exp, n) for n in _FORBIDDEN_NODES if hasattr(exp, n))
    for node in root.walk():
        _check_node(node, exp, forbidden, dialect, allow_recursive)
    _check_joins(root, exp, max_unconditioned_joins)
    return True


__all__ = ["check_sql_ast", "sqlglot_available", "to_sqlglot_dialect"]

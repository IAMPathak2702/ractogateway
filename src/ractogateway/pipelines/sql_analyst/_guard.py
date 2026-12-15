"""SQL guards for LLM-generated queries.

Two layers, both applied **to the generated SQL itself** (not just to the
schema shown to the LLM, which a prompt-injected model can ignore):

* :class:`ReadOnlySQLGuard` — single read-only statement, no write / DDL /
  admin keywords, no dangerous server functions (file read/write, sleep,
  dblink, dynamic SQL, ...).
* :class:`SQLAccessPolicy` — best-effort table and column RBAC
  (``allowed_tables`` / ``blocked_columns`` / ``mask_columns``).

When sqlglot is installed (``pipelines-sql`` extra) :class:`ReadOnlySQLGuard`
first parses the SQL for the target dialect (:mod:`._ast_guard`): query shape,
write/DDL nodes, system catalogs, introspection functions, recursive CTEs and
cartesian joins are checked on the syntax tree, and the keyword denylist (which
rejects ordinary queries such as ``SELECT REPLACE(name, ...)`` or a column named
``comment``) is skipped.  The lexical statement-count, first-keyword and
dangerous-function checks always run.  Without sqlglot, or if it cannot parse
the SQL, the stricter lexical denylist applies.

These are defence in depth. The authoritative
control is always a least-privilege, read-only database role (and views for
column-level restrictions). The pipeline additionally opens a read-only
transaction where the dialect supports it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ractogateway.pipelines.sql_analyst._ast_guard import check_sql_ast
from ractogateway.pipelines.sql_analyst._models import ReadOnlyViolationError

# ---------------------------------------------------------------------------
# Lexing helpers
# ---------------------------------------------------------------------------

# ``--`` is a comment in every dialect only when followed by whitespace/EOL
# (MySQL treats ``1--1`` as arithmetic). ``#`` comments are MySQL-only and
# ``/*! ... */`` is *executable* in MySQL, so neither is ever stripped —
# leaving text visible only makes the checks stricter.
_LINE_COMMENT = re.compile(r"--(?:[ \t\r\f\v][^\n]*)?(?=\n|$)")
_BLOCK_COMMENT = re.compile(r"/\*(?!!).*?\*/", re.DOTALL)
_DOLLAR_QUOTED = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)?\$.*?\$\1\$", re.DOTALL)
_SQ_STANDARD = re.compile(r"'(?:[^']|'')*'")
_SQ_BACKSLASH = re.compile(r"'(?:[^'\\]|\\.|'')*'", re.DOTALL)
_DQ_STANDARD = re.compile(r'"((?:[^"]|"")*)"')
_DQ_BACKSLASH = re.compile(r'"((?:[^"\\]|\\.|"")*)"', re.DOTALL)
_BACKTICK_QUOTED = re.compile(r"`([^`]*)`")


def _ident(m: re.Match[str]) -> str:
    return " " + (re.sub(r"\W", "_", m.group(1)) or "_") + " "


def _strip_literals(sql: str, *, backslash_escapes: bool = False) -> str:
    """Remove comments and string literals; unquote identifiers.

    ``backslash_escapes=False`` follows standard SQL / PostgreSQL / SQLite
    (``''`` escapes, ``$$`` dollar quoting); ``True`` follows MySQL
    (backslash escapes, no dollar quoting). Callers check **both** lexings so
    a literal that one dialect would end early cannot hide code.
    """
    out = _BLOCK_COMMENT.sub(" ", sql)
    if backslash_escapes:
        out = _SQ_BACKSLASH.sub(" '' ", out)
        out = _DQ_BACKSLASH.sub(_ident, out)
    else:
        out = _DOLLAR_QUOTED.sub(" '' ", out)
        out = _SQ_STANDARD.sub(" '' ", out)
        out = _DQ_STANDARD.sub(_ident, out)
    out = _LINE_COMMENT.sub(" ", out)
    return _BACKTICK_QUOTED.sub(_ident, out)


def _lexings(sql: str) -> list[str]:
    return [_strip_literals(sql), _strip_literals(sql, backslash_escapes=True)]


_FROM_FUNCS = re.compile(r"\b(EXTRACT|SUBSTRING|TRIM|OVERLAY|POSITION)\s*\(", re.IGNORECASE)


def _neutralise_from_keywords(stripped: str) -> str:
    """Hide non-table uses of FROM (``EXTRACT(YEAR FROM d)``, ``IS DISTINCT FROM``)."""
    out = re.sub(r"\bDISTINCT\s+FROM\b", " DISTINCT_FROM ", stripped, flags=re.IGNORECASE)
    while True:
        m = _FROM_FUNCS.search(out)
        if not m:
            return out
        depth, i = 1, m.end()
        while i < len(out) and depth:
            depth += {"(": 1, ")": -1}.get(out[i], 0)
            i += 1
        out = out[: m.start()] + f" {m.group(1).lower()}_fn() " + out[i:]


# ---------------------------------------------------------------------------
# Read-only guard
# ---------------------------------------------------------------------------

# ``TABLE x`` (PostgreSQL shorthand for SELECT * FROM x) is deliberately not
# allowed: it names a table without FROM, which the RBAC policy keys on.
_ALLOWED_FIRST_KEYWORDS = frozenset({"SELECT", "WITH", "VALUES"})

_WRITE_PATTERN: re.Pattern[str] = re.compile(
    r"\b("
    # DML / DDL
    r"INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE|MERGE|UPSERT|REPLACE|RENAME|"
    r"GRANT|REVOKE|COMMENT|SECURITY|REFRESH|REINDEX|CLUSTER|VACUUM|DISCARD|"
    # Procedural / dynamic execution
    r"EXEC(?:UTE)?|CALL|DO|PREPARE|DEALLOCATE|DECLARE|HANDLER|"
    # Server-side file I/O and data loading
    r"COPY|LOAD|INTO|OUTFILE|DUMPFILE|IMPORT|EXPORT|BACKUP|RESTORE|"
    # Session / transaction / admin
    r"ATTACH|DETACH|PRAGMA|SET|RESET|LOCK|UNLOCK|LISTEN|NOTIFY|UNLISTEN|"
    r"BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|USE|SHUTDOWN|KILL"
    r")\b",
    re.IGNORECASE,
)

_DANGEROUS_FUNCTIONS: re.Pattern[str] = re.compile(
    r"\b("
    r"pg_read_file|pg_read_binary_file|pg_ls_\w+|pg_stat_file|pg_file_\w+|"
    r"lo_import|lo_export|lo_from_bytea|lo_put|lo_get|lo_create|lo_unlink|"
    r"dblink\w*|pg_sleep\w*|sleep|benchmark|waitfor|load_file|"
    r"query_to_xml\w*|cursor_to_xml|table_to_xml\w*|database_to_xml\w*|schema_to_xml\w*|"
    r"set_config|pg_terminate_backend|pg_cancel_backend|pg_reload_conf|pg_rotate_logfile|"
    r"pg_promote|pg_switch_wal|pg_create_\w+|pg_drop_\w+|nextval|setval|"
    r"xp_\w+|sp_\w+|openrowset|opendatasource|openquery|bulk|"
    r"dbms_\w+|utl_\w+|sys_exec|sys_eval|readfile|writefile|edit|load_extension|fts3_tokenizer"
    r")\s*\(",
    re.IGNORECASE,
)


#: Row generators (see ``_ast_guard.SET_RETURNING_FUNCTIONS``); checked
#: lexically too, so the block also holds without sqlglot.
_GENERATOR_FUNCTIONS: re.Pattern[str] = re.compile(
    r"\b(generate_series|generate_subscripts|generate_array|generate_date_array|"
    r"generate_timestamp_array|generaterandom|generate_random|numbers_mt|numbers|"
    r"zeros_mt|zeros|sequence|range)\s*\(|\bsystem\s*\.\s*(numbers|numbers_mt|zeros)\b",
    re.IGNORECASE,
)


class ReadOnlySQLGuard:
    """Validate that a SQL string is a single, read-only query.

    Example::

        ReadOnlySQLGuard.check("SELECT * FROM users")   # passes silently
        ReadOnlySQLGuard.check("DROP TABLE users")       # raises ReadOnlyViolationError
    """

    @staticmethod
    def check(
        sql: str,
        *,
        dialect: str | None = None,
        allow_recursive: bool = False,
        max_unconditioned_joins: int = 1,
        allow_set_returning_functions: bool = False,
    ) -> None:
        """Raise :exc:`ReadOnlyViolationError` unless *sql* is one read-only query.

        Parameters
        ----------
        dialect:
            sqlglot dialect (``"postgres"``, ``"mysql"``, ``"sqlite"`` ...) for
            the parser-based checks; ``None`` = generic SQL.
        allow_recursive:
            Permit ``WITH RECURSIVE`` (parser mode only).
        max_unconditioned_joins:
            Joins without ``ON`` / ``USING`` allowed (parser mode only).
        allow_set_returning_functions:
            Permit row generators such as ``generate_series`` (blocked by
            default: they can return unbounded rows from no table at all).
        """
        if not isinstance(sql, str) or not sql.strip():
            raise ReadOnlyViolationError("Generated SQL is empty.")
        if "\x00" in sql:
            raise ReadOnlyViolationError("Generated SQL contains a NUL byte.")
        parsed_ok = check_sql_ast(
            sql,
            dialect=dialect,
            allow_recursive=allow_recursive,
            max_unconditioned_joins=max_unconditioned_joins,
            allow_set_returning_functions=allow_set_returning_functions,
        )
        for stripped in _lexings(sql):
            ReadOnlySQLGuard._check_lexed(stripped, keyword_check=not parsed_ok)
            if not allow_set_returning_functions:
                gen = _GENERATOR_FUNCTIONS.search(stripped)
                if gen:
                    raise ReadOnlyViolationError(
                        f"Generated SQL calls the row generator '{gen.group(0).strip()}', "
                        "which can return unbounded rows."
                    )

    @staticmethod
    def _check_lexed(stripped: str, *, keyword_check: bool = True) -> None:
        statements = [s for s in stripped.split(";") if s.strip()]
        if len(statements) != 1:
            raise ReadOnlyViolationError(
                "Generated SQL contains multiple statements; only a single SELECT "
                "query is permitted when force_read_only=True."
            )

        first = re.match(r"\s*\(*\s*([A-Za-z]+)", statements[0])
        if not first or first.group(1).upper() not in _ALLOWED_FIRST_KEYWORDS:
            word = first.group(1).upper() if first else "?"
            raise ReadOnlyViolationError(
                f"Generated SQL must start with SELECT/WITH/VALUES, got {word!r}."
            )

        match = _WRITE_PATTERN.search(stripped) if keyword_check else None
        if match:
            raise ReadOnlyViolationError(
                f"Generated SQL contains a disallowed write operation: "
                f"'{match.group().upper()}'. Only SELECT queries are permitted "
                f"when force_read_only=True."
            )

        func = _DANGEROUS_FUNCTIONS.search(stripped)
        if func:
            raise ReadOnlyViolationError(
                f"Generated SQL calls a disallowed function: '{func.group(1)}'."
            )


# ---------------------------------------------------------------------------
# Table / column access policy
# ---------------------------------------------------------------------------

_IDENT = r"[A-Za-z_][A-Za-z0-9_$]*"
_QUALIFIED = rf"{_IDENT}(?:\s*\.\s*{_IDENT}){{0,2}}"
_FROM_JOIN = re.compile(rf"\b(?:FROM|JOIN)\s+(?:LATERAL\s+|ONLY\s+)?({_QUALIFIED})", re.IGNORECASE)
_TABLE_STMT = re.compile(
    rf"(?:^|[(;]|\bUNION(?:\s+ALL)?|\bINTERSECT|\bEXCEPT)\s*TABLE\s+(?:ONLY\s+)?({_QUALIFIED})",
    re.IGNORECASE,
)
_FROM_LIST = re.compile(
    r"\bFROM\b(.*?)(?=\bWHERE\b|\bGROUP\b|\bORDER\b|\bLIMIT\b|\bHAVING\b|"
    r"\bUNION\b|\bJOIN\b|\)|$)",
    re.IGNORECASE | re.DOTALL,
)
_CTE_NAMES = re.compile(
    rf"(?:\bWITH\s+(?:RECURSIVE\s+)?|,\s*)({_IDENT})\s*(?:\([^)]*\)\s*)?AS\s*\(", re.IGNORECASE
)
_ALIAS = re.compile(rf"\b(?:FROM|JOIN)\s+{_QUALIFIED}\s+(?:AS\s+)?({_IDENT})", re.IGNORECASE)
_PROJECTION = re.compile(r"\bSELECT\b(.*?)\bFROM\b", re.IGNORECASE | re.DOTALL)
_WORD = re.compile(_IDENT)
_SQL_WORDS = frozenset(
    {
        "on",
        "where",
        "group",
        "order",
        "limit",
        "having",
        "union",
        "join",
        "left",
        "right",
        "inner",
        "outer",
        "full",
        "cross",
        "natural",
        "using",
        "lateral",
        "offset",
        "fetch",
        "window",
        "as",
        "select",
        "intersect",
        "except",
    }
)


def _norm(name: str) -> str:
    return re.sub(r"\s+", "", name).lower()


def _split_top_level(text: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            items.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    items.append("".join(cur))
    return [i.strip() for i in items if i.strip()]


class SQLAccessPolicy:
    """Best-effort table/column RBAC applied to generated SQL.

    Parameters
    ----------
    allowed_tables:
        When set, every table referenced after ``FROM`` / ``JOIN`` must be in
        this list (CTE names are allowed). Schema-qualified names match on
        their last part.
    blocked_columns:
        Column names that may not be referenced anywhere in the query.
        (``SELECT *`` results are filtered by the pipeline afterwards.)
    mask_columns:
        Columns whose values are masked in results. They may be referenced
        (e.g. in ``WHERE``) and selected as a bare column, but not wrapped in
        expressions or aliased — that would bypass masking.

    When blocked or masked columns are configured, whole-row references
    (``SELECT u``, ``row_to_json(u)``, ``u::text``) are rejected too, since
    they would leak every column of the row.
    """

    def __init__(
        self,
        *,
        allowed_tables: Iterable[str] | None = None,
        blocked_columns: Iterable[str] | None = None,
        mask_columns: Iterable[str] | None = None,
    ) -> None:
        self.allowed = {t.lower() for t in allowed_tables} if allowed_tables else None
        self.blocked = {c.lower() for c in blocked_columns or []}
        self.masked = {c.lower() for c in mask_columns or []}

    @property
    def active(self) -> bool:
        return bool(self.allowed is not None or self.blocked or self.masked)

    def check(self, sql: str) -> None:
        if not self.active:
            return
        for lexed in _lexings(sql):
            self._check_lexed(_neutralise_from_keywords(lexed))

    def _check_lexed(self, stripped: str) -> None:
        ctes = {m.group(1).lower() for m in _CTE_NAMES.finditer(stripped)}
        tables = self._referenced_tables(stripped)

        if self.allowed is not None:
            for table in tables:
                last = table.rsplit(".", 1)[-1]
                if last in ctes:
                    continue
                if last not in self.allowed:
                    raise ReadOnlyViolationError(
                        f"Generated SQL references table {table!r}, which is not in "
                        f"allowed_tables."
                    )

        words = {w.lower() for w in _WORD.findall(stripped)}
        hit = words & self.blocked
        if hit:
            raise ReadOnlyViolationError(
                f"Generated SQL references blocked column(s): {sorted(hit)}."
            )

        if self.blocked or self.masked:
            self._check_whole_row(stripped, tables)
        if self.masked:
            self._check_masked_projection(stripped)

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _referenced_tables(stripped: str) -> set[str]:
        tables = {_norm(m.group(1)) for m in _FROM_JOIN.finditer(stripped)}
        # ``TABLE x`` can also appear inside UNION / subqueries on PostgreSQL.
        tables |= {_norm(m.group(1)) for m in _TABLE_STMT.finditer(stripped)}
        # Comma joins: FROM a, b x, c
        for m in _FROM_LIST.finditer(stripped):
            for item in _split_top_level(m.group(1)):
                if item.startswith("("):
                    continue
                first = _WORD.match(item)
                if first:
                    name = re.match(_QUALIFIED, item)
                    tables.add(_norm(name.group(0) if name else first.group(0)))
        return {t for t in tables if t and t not in _SQL_WORDS}

    @staticmethod
    def _check_whole_row(stripped: str, tables: set[str]) -> None:
        row_names = {t.rsplit(".", 1)[-1] for t in tables}
        row_names |= {
            m.group(1).lower()
            for m in _ALIAS.finditer(stripped)
            if m.group(1).lower() not in _SQL_WORDS
        }
        if not row_names:
            return
        alt = "|".join(re.escape(n) for n in sorted(row_names, key=len, reverse=True))
        whole_row = re.compile(
            rf"(?:\w+\s*\(\s*(?:{alt})\s*\)"  # f(u)
            rf"|\b(?:{alt})\s*::"  # u::text
            rf"|CAST\s*\(\s*(?:{alt})\s+AS\b)",  # CAST(u AS text)
            re.IGNORECASE,
        )
        if whole_row.search(stripped):
            raise ReadOnlyViolationError(
                "Generated SQL converts a whole table row to a value, which would expose "
                "blocked/masked columns."
            )
        for proj in _PROJECTION.finditer(stripped):
            for item in _split_top_level(proj.group(1)):
                bare = item.split()[0].lower() if item.split() else ""
                if bare in row_names and not item.lower().startswith(f"{bare}."):
                    raise ReadOnlyViolationError(
                        f"Generated SQL selects the whole row {bare!r}, which would expose "
                        "blocked/masked columns."
                    )

    def _check_masked_projection(self, stripped: str) -> None:
        bare_col = re.compile(rf"^(?:{_IDENT}\s*\.\s*)?({_IDENT})$")
        for proj in _PROJECTION.finditer(stripped):
            for item in _split_top_level(proj.group(1)):
                item_words = {w.lower() for w in _WORD.findall(item)}
                if not item_words & self.masked:
                    continue
                m = bare_col.match(item.strip())
                if m and m.group(1).lower() in self.masked:
                    continue  # plain `email` / `u.email` keeps its name → gets masked
                raise ReadOnlyViolationError(
                    f"Generated SQL transforms or aliases a masked column in {item.strip()!r}; "
                    "masked columns may only be selected as plain columns."
                )

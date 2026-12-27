# Security

RactoGateway runs LLM-generated SQL, LLM-generated dataframe code and LLM-chosen HTTP
requests. Version 0.3.0 hardened all of these after an internal red-team review. This
page lists the protections, the defaults that changed, and the risks you still need
to handle in your deployment.

## Breaking changes in 0.3.0

| Area | Old behaviour | New default | How to restore / adapt |
| --- | --- | --- | --- |
| MCP SSE server | Bound `0.0.0.0`, no auth | Binds `127.0.0.1`; non-loopback binds need `auth_token` | `run("sse", host="0.0.0.0", auth_token="...")` |
| Prometheus exporter | Bound all interfaces | `addr="127.0.0.1"` | `PrometheusExporter(addr="0.0.0.0")` behind a firewall |
| `FAISSStore.load()` | Unpickled the chunk file | Reads JSON (`.chunks.json`); refuses pickles | `load(path, allow_pickle=True)` once for a trusted legacy index, then `save()` to convert |
| SQL analyst `allowed_tables` | Only hid tables from the LLM | Rejects SQL that touches other tables | Add the tables you need to `allowed_tables` |
| Agent HTTP / video downloads | Any URL | Public addresses only, size-capped | `RACTOGATEWAY_ALLOW_PRIVATE_URLS=1` or `make_http_tool(allow_private=True)` |

## SQL analyst

`SQLAnalystPipeline` checks every generated query before it runs and runs it in a
read-only transaction:

1. **Read-only guard** (`ReadOnlySQLGuard`): one statement only; it must start with
   `SELECT`, `WITH` or `VALUES`. Write keywords, `INTO OUTFILE`, `COPY … TO PROGRAM`,
   `ATTACH`, `DO $$ … $$` and dangerous functions (`pg_read_file`, `dblink`,
   `query_to_xml`, `pg_sleep`, `load_file`, …) are rejected. The query is analysed
   twice, once with standard SQL string rules and once with MySQL backslash escapes,
   so a payload that hides inside a string for one dialect is still seen by the other.
   **Since 0.4.2**, when `sqlglot` is installed (it ships with the `pipelines-sql`
   extras) the query is also parsed for the engine's dialect and checked on the
   syntax tree: no write/DDL node anywhere (`SELECT … INTO`, data-modifying CTEs),
   no system catalogs (`pg_catalog`, `information_schema`, `pg_*`, `sqlite_master`),
   no introspection functions (`version()`, `current_setting()`, `pg_*()`, `lo_*()`),
   no `WITH RECURSIVE` unless `allow_recursive_sql=True`, and at most one join
   without `ON`/`USING`. Parsing also removes the keyword-denylist false positives,
   so `SELECT REPLACE(name, …)` or a column named `comment` / `release` / `lock` works.
   **Since 0.4.3**, unbounded row generators are blocked too: `generate_series`,
   `generate_subscripts`, BigQuery `GENERATE_ARRAY`, ClickHouse `numbers()` /
   `system.numbers`, Snowflake `GENERATOR`, DuckDB `range()` and similar, whether
   called in the select list or used as a table in `FROM`; and string amplifiers
   (`repeat`, `lpad`, `rpad`, `space`, `replicate`) are allowed only with a
   constant length up to 10,000. These create rows or bytes from nothing, so a
   `LIMIT` on the outer query does not bound the work. Opt in with
   `SQLAnalystPipeline(allow_set_returning_sql=True)` (or
   `ReadOnlySQLGuard.check(sql, allow_set_returning_functions=True)`). The lexical
   guard blocks the generator names even without sqlglot. The guard also accepts
   SQLAlchemy dialect names (`"postgresql"`, `"mssql"`).
2. **Access policy** (`SQLAccessPolicy`): `allowed_tables`, `blocked_columns` and
   `mask_columns` are enforced on the SQL itself, not only on the schema shown to the
   model. Blocked columns are stripped from `SELECT *` results. Masked columns can't
   be renamed with an alias or read through whole-row conversions.
3. **Database-enforced read-only**: PostgreSQL `SET TRANSACTION READ ONLY`, MySQL /
   MariaDB `START TRANSACTION READ ONLY`, SQLite `PRAGMA query_only`.
4. **Row cap**: `max_rows` is enforced client-side with `fetchmany`, even if the
   query has its own `LIMIT` in a subquery, string or comment.
5. **Statement timeout** (0.4.2): `statement_timeout_s=30` by default. PostgreSQL
   `SET LOCAL statement_timeout`, MySQL `MAX_EXECUTION_TIME`, SQLite a progress
   handler that aborts the query. `None` disables it.

```python
from ractogateway.pipelines import SQLAnalystPipeline

pipeline = SQLAnalystPipeline(
    kit=kit,
    allowed_tables=["orders", "customers"],
    blocked_columns=["password_hash"],   # column names, case-insensitive
    mask_columns=["email"],
    max_rows=5_000,
    force_read_only=True,      # default
    statement_timeout_s=30,    # default; database-side deadline
)
```

**Still your job:** connect with a database user that has `SELECT` on exactly the
tables the pipeline may read. The guard is a second layer; database permissions are
the boundary.

## Generated pandas / polars code

The analysis step runs model-written code. Before it runs, the code is parsed and
rejected if it contains imports, dunder or private names, frame/code attributes,
file or network I/O methods (`to_csv`, `read_pickle`, `tofile`, …), `eval` /
`query`, `.format`, `while` loops, or constants big enough to exhaust memory. The
builtins allowlist excludes `getattr`, `hasattr` and `type`.

```python
from ractogateway.pipelines.sql_analyst._schema import UnsafeCodeError, validate_dataframe_code

validate_dataframe_code("result = df.groupby('region')['revenue'].sum()")   # OK
validate_dataframe_code("result = ().__class__.__base__.__subclasses__()")  # UnsafeCodeError
```

**Still your job:** in-process `exec` is not a full sandbox. If users you don't trust
can reach the pipeline, run it in an isolated container with no credentials, or set
`run_pandas=False`.

## Outbound HTTP (SSRF)

The agent's `http_get` tool (`make_http_tool`) and video URL downloads resolve the
host and refuse loopback, private, link-local and cloud-metadata addresses. The check
runs again on every redirect, and responses are size-capped.

```python
from ractogateway.pipelines.agent import make_http_tool

http = make_http_tool(max_bytes=2_000_000, timeout=15.0)   # public internet only
```

| Variable | Effect |
| --- | --- |
| `RACTOGATEWAY_ALLOW_PRIVATE_URLS=1` | Allow private/loopback targets (internal tools) |
| `RACTOGATEWAY_MAX_VIDEO_BYTES` | Cap for video downloads (default 2 GiB) |

YouTube routing matches the URL **host** (`youtube.com`, `youtu.be`, …), so a URL
that only contains `youtube.com` in its path or query goes through the SSRF checks.

**Still your job:** DNS rebinding between the check and the connection is mitigated
but not eliminated. Use an egress proxy or firewall for strict environments.

## MCP server

```python
server.run("sse")                                        # 127.0.0.1 only
server.run("sse", host="0.0.0.0", auth_token="s3cret",   # remote access needs a token
           allowed_origins=["https://app.example.com"])
app = server.get_asgi_app(auth_token="s3cret", allowed_hosts=["mcp.example.com"])
```

- The same options apply to `"streamable-http"`.
- Bearer-token auth (`auth_token=` or `RACTOGATEWAY_MCP_TOKEN`). Clients send it with
  `MCPClientConfig(headers={"Authorization": "Bearer ..."})`.
- `Host` and `Origin` header checks block DNS-rebinding attacks from browsers.
- A non-loopback bind without a token is refused unless you pass
  `allow_unauthenticated=True`.

## Vector stores

- `PGVectorStore`: filter keys are bound parameters; table names and distance metrics
  are validated.
- `MilvusStore`: filter values and IDs are escaped, so an ID can no longer turn
  `delete()` into delete-all.
- `FAISSStore`: JSON persistence. Legacy pickle files need `allow_pickle=True`; only
  set it for files you created yourself.
- `RactoRAG.ingest_dir` / `PageIndexRAG.ingest_dir` skip symlinks that point outside
  the directory.

## Prompts and agents

- `RactoPrompt.lock()` prevents accidental edits. It is not a security boundary.
- Text from tools, retrieved documents and web pages can contain prompt injection.
  Give agents only the tools they need and keep `max_steps` low.
- Agent checkpoint files (`FileCheckpointStore`) contain the goal and every tool
  observation. Store them where only the service can read them. `run_id` values
  are restricted to letters, digits, `_`, `.` and `-`, so they cannot escape the
  checkpoint directory.

## Guardrails (0.4.0)

`GuardedKit` checks text before it reaches the provider and after it returns
(see {doc}`gateway`):

- `PIIRedactor` replaces emails, card numbers (Luhn-checked), SSNs, IBANs, IP
  addresses and phone numbers with placeholders, plus Indian identifiers:
  Aadhaar numbers and Aadhaar Virtual IDs (16 digits, `AADHAAR_VID`), both
  Verhoeff-checked so order numbers are not redacted, PAN, passport and UPI ids.
  It is pattern-based: it will miss free-text personal data such as names and
  addresses.
- `ractogateway.identifiers` has the checksums (`verhoeff_valid`, `luhn_valid`,
  `iban_valid`, `is_valid_aadhaar`) and an `AadhaarNumber` Pydantic type for
  your own models. It validates shape and checksum, stores the digits, and
  serialises **masked** (`XXXX XXXX 1234`) unless you ask for the raw value:

  ```python
  from pydantic import BaseModel
  from ractogateway import AadhaarNumber

  class Customer(BaseModel):
      name: str
      aadhaar: AadhaarNumber

  c = Customer(name="Asha", aadhaar="2345 6789 0124")
  c.model_dump()                                  # {'aadhaar': 'XXXX XXXX 0124', ...}
  c.model_dump(context={"reveal_pii": True})      # {'aadhaar': '234567890124', ...}
  ```

  Pydantic echoes invalid input in validation errors; set
  `model_config = ConfigDict(hide_input_in_errors=True)` on models that take
  identity numbers so a mistyped number is not logged.
- `PromptInjectionGuard` blocks common override phrasings. It reduces risk; it
  does not replace least-privilege tools.
- `SpendBudget` caps USD spend per user over a rolling window, limiting the
  damage from a leaked key or a runaway loop.

## Gateway server (0.4.0)

`ractogateway serve` spends your provider credits on behalf of whoever can
reach it.

- It binds `127.0.0.1` by default. It **refuses** to bind another address
  without `--api-key`, unless you pass `--allow-unauthenticated` (for a proxy
  that enforces auth itself).
- API keys are compared in constant time. With keys set, a client's identity
  (for budgets and rate limits) is derived from its key, never from the
  request body.
- Only configured aliases are served by default (`allow_any_model: false`), so
  clients cannot request arbitrary, possibly expensive, models.
- Request bodies are capped (`max_body_bytes`), non-streaming requests have a
  deadline (`request_timeout_s`) and `max_requests_per_minute` limits each
  client. Upstream error text is not returned to clients.
- Remote image URLs are refused, so clients cannot make the server fetch
  internal addresses (SSRF). Images must be base64 `data:` URLs.
- Combine `--budget-usd-per-day`, `--pii` and `--block-injection` for
  multi-tenant use, and put TLS in front (a reverse proxy).

## Dependencies

`pip install ractogateway` needs only Pydantic. Every pull request runs:

- `pip-audit` on the core install with **no** ignores, and on the all-extras
  install with a short, reviewed list of advisories that have no fixed release
  (`.github/pip-audit-ignore.txt`, each with its reason);
- `bandit -r src -ll` (medium and high findings fail the build; each accepted
  finding has an inline `# nosec BXXX - reason`);
- strict mypy over the whole package and the provider-SDK contract tests.

Run `pip-audit` in your own CI too: your extras and pins are not ours.

## Verifying a release (0.4.3+)

Each release is built by GitHub Actions from the tagged commit and published
with PyPI trusted publishing. The GitHub release carries, for the wheel, the
sdist and the SBOMs:

- **Sigstore signatures** (`*.sigstore.json`), keyless, bound to the release
  workflow:

  ```bash
  pip install sigstore
  python -m sigstore verify github ractogateway-0.5.1-py3-none-any.whl \
      --repository IAMPathak2702/RactoGateway
  ```

- **SLSA build provenance** stored by GitHub:

  ```bash
  gh attestation verify ractogateway-0.5.1-py3-none-any.whl --repo IAMPathak2702/RactoGateway
  ```

- **CycloneDX SBOMs** of the core install (`*.core.cdx.json`) and of the
  all-extras install (`*.all.cdx.json`).

PyPI also shows PEP 740 attestations for files uploaded by the workflow.

## Reporting a vulnerability

Please report security issues privately through GitHub Security Advisories on the
repository instead of opening a public issue. See `SECURITY.md` for response times
and the supported versions.

## Review status

The code has had an internal deep audit (of 0.4.0, all findings fixed in
0.4.2) and the automated gates above. **It has not yet had an independent
external security review.** Until it has, treat the SQL analyst, the HTTP
gateway and the guardrails as defence in depth behind your own controls
(least-privilege database roles, an authenticating proxy, real DLP).

# Pricing

*New in 0.4.0* as a core module (previously `ractogateway.telemetry._pricing`,
which still re-exports these names). Drives `LLMResponse.cost_usd`.

## Keeping prices current (0.4.2)

The built-in table records when it was last checked (`PRICING_AS_OF`) and logs a
warning once when it is more than `STALE_AFTER_DAYS` (120) days old. Override or
extend it without waiting for a release:

```bash
export RACTOGATEWAY_PRICE_TABLE=/etc/ractogateway/prices.json
```

```json
{
  "gpt-4o": {"input_per_million": 2.5, "output_per_million": 10.0},
  "my-local-model": {"input_per_million": 0.0001, "output_per_million": 0.0001}
}
```

The file (JSON, or YAML with PyYAML) is re-read when it changes. Precedence:
built-in table < environment file < `extra_table=` / `price_table=` arguments.
`active_cost_table()` returns the table in effect.

```{eval-rst}
.. automodule:: ractogateway.pricing
   :members:
   :show-inheritance:
```

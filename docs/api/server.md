# Gateway Server and CLI

*New in 0.4.0.* Install with `pip install "ractogateway[server]"`. Guide:
{doc}`../guide/gateway`.

## Server

```{eval-rst}
.. automodule:: ractogateway.server
   :members:
   :show-inheritance:
```

```{eval-rst}
.. autoclass:: ractogateway.server._config.GatewayServerConfig
   :members:
   :noindex:
```

## Command line

```text
ractogateway chat MODEL [MESSAGE] [--system TEXT] [--temperature T] [--max-tokens N]
                                  [--retries N] [--stream] [--json]
ractogateway serve [--host H] [--port P] [--config FILE] [--model ALIAS=SPEC[,SPEC...]]
                   [--only-aliases | --allow-any-model] [--allow-unauthenticated]
                   [--api-key KEY] [--retries N] [--pii]
                   [--block-injection] [--prompt-caching] [--budget-usd-per-day USD]
ractogateway providers
ractogateway version
```

`python -m ractogateway` is equivalent.

```{eval-rst}
.. automodule:: ractogateway.cli
   :members: main
```

# Exceptions

Every provider error is raised as a `RactoGatewayError` subclass:

```text
RactoGatewayError
├── RactoGatewayAuthError
├── RactoGatewayTimeoutError
├── RactoGatewayAPIError                 (.status_code)
│   ├── RactoGatewayRateLimitError       (.retry_after)       new in 0.4.0
│   └── RactoGatewayConnectionError                           new in 0.4.0
├── ResponseModelValidationError         (.attempts, .last_error, .raw_response)
├── AllProvidersFailedError              (.errors)            ractogateway.fallback, 0.4.0
├── GuardrailViolation                   (.guard, .stage, .findings)  ractogateway.guardrails, 0.4.0
└── BudgetExceededError                  (.user_id, .spent_usd, .limit_usd)  ractogateway.budget, 0.4.0
```

```{eval-rst}
.. automodule:: ractogateway.exceptions
   :members: RactoGatewayError, RactoGatewayAuthError, RactoGatewayTimeoutError,
             RactoGatewayAPIError, RactoGatewayRateLimitError,
             RactoGatewayConnectionError, ResponseModelValidationError
   :show-inheritance:
```

## Deprecation warnings (0.4.3)

See {doc}`../guide/versioning`.

```{eval-rst}
.. automodule:: ractogateway._deprecation
   :members:
   :show-inheritance:
```

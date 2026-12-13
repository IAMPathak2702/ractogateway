# Security policy

## Supported versions

| Version | Security fixes |
| --- | --- |
| 0.4.x (latest: 0.4.2) | Yes |
| < 0.4 | No: please upgrade |

## Reporting a vulnerability

Please **do not open a public issue** for a security problem.

Report it privately through GitHub: open the repository's **Security** tab and
choose **Report a vulnerability** (GitHub private vulnerability reporting).
Include:

- the affected version and component (for example `ExactMatchCache`,
  `ractogateway serve`, `SQLAnalystPipeline`);
- steps or a minimal script that reproduces the issue (fake provider
  functions are fine; please do not include real API keys);
- the impact you expect (data exposure, spend, code execution, ...).

You can expect an acknowledgement within 7 days. Fixes are released as a patch
version with a CHANGELOG entry under **Security**, and the reporter is
credited unless they ask not to be.

## Scope and deployment guidance

RactoGateway is a library; some protections depend on how you deploy it.

- **Caches**: set `ChatConfig.cache_namespace` to a tenant / user id in
  multi-user applications. Caches hold full model responses.
- **HTTP gateway** (`ractogateway serve`): always set API keys for anything
  other than localhost, keep `allow_any_model` off, and run behind a reverse
  proxy that terminates TLS.
- **SQL analyst pipeline**: connect with a least-privilege, read-only database
  role. The SQL guard and read-only transaction are defence in depth.
- **Guardrails** (`PIIRedactor`, `PromptInjectionGuard`) are best-effort
  filters, not a compliance control.
- **Tools**: tool output is passed to the model as untrusted data, but keep the
  tools themselves least-privilege.

# Security policy

## Supported versions

| Version | Security fixes |
| --- | --- |
| 0.5.x (latest: 0.5.0) | Yes |
| < 0.5 | No: please upgrade |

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

## Verifying releases

From 0.4.3, every wheel, sdist and SBOM on the GitHub release has a Sigstore
bundle (`*.sigstore.json`) and a GitHub build-provenance attestation, and PyPI
shows PEP 740 attestations. See the
[security guide](docs/guide/security.md#verifying-a-release-043) for the
commands.

## Automated checks

Every pull request runs bandit, pip-audit (the core install with no ignored
advisories; the extras with the reviewed list in
`.github/pip-audit-ignore.txt`), strict mypy and the full test suite,
including property-based and fault-injection tests.

## External review

RactoGateway has **not yet had an independent external security review**.
One is planned for the core, the HTTP gateway (`ractogateway serve`) and the
SQL analyst before 1.0 (see GOVERNANCE.md). Reviewers are welcome; please get
in touch through a private advisory.

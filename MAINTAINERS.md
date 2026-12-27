# Maintainers

| Name | GitHub | Role | Areas |
| --- | --- | --- | --- |
| Ved Prakash Pathak | IAMPathak2702 | Lead maintainer, release manager | Everything |
| *open seat* | — | Second maintainer (core reviewer) | Gateway core, security |

## The second seat (bus factor)

RactoGateway has **one** maintainer today. That is the project's largest
operational risk: one person holds the PyPI trusted-publisher configuration,
the release tag rights and all review decisions.

The plan (tracked in [GOVERNANCE.md](GOVERNANCE.md#path-to-a-second-maintainer)):

1. Invite a contributor with sustained, reviewed contributions to the core
   (`ractogateway._core.CORE_MODULES`) to become a **core reviewer**: their
   approval is required on core pull requests via `.github/CODEOWNERS`.
2. After one release cycle as reviewer, grant **maintainer**: merge rights,
   a second PyPI owner on the project, and admin on the GitHub repository.
3. From then on, a release needs one maintainer to tag and the other to
   approve the release pull request.

Interested? Open a discussion or contribute to issues labelled
`core` / `good first issue`, and say so in your pull request.

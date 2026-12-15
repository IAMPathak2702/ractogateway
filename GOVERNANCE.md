# Governance

## Decisions

RactoGateway is maintained by the people in [MAINTAINERS.md](MAINTAINERS.md).
Day-to-day decisions happen in pull requests. A change is merged when CI is
green and a maintainer approves it; changes to the core
(`ractogateway._core.CORE_MODULES`), the public API snapshot, the release
workflows or the security ignore list also need a code-owner approval
(`.github/CODEOWNERS`).

Breaking changes follow the [versioning and deprecation policy](docs/guide/versioning.md).

## Releases

1. A release pull request bumps `src/ractogateway/_version.py`, adds the
   `CHANGELOG.md` section and the docs "What's new" page.
2. CI must pass: ruff, strict mypy, bandit, pip-audit (core: no ignores),
   tests on Python 3.10–3.15, the core-only install, the provider contract
   tests on the newest SDKs, the core coverage gate (85%), Sphinx with
   warnings as errors and the build.
3. After merge, a maintainer pushes an annotated tag `vX.Y.Z` on `main`. The
   publish workflow verifies the tag matches the version, builds once, attests
   build provenance, generates CycloneDX SBOMs, signs every artifact with
   Sigstore, publishes to PyPI via trusted publishing (no long-lived tokens)
   and creates the GitHub release with all of the above attached.

## Security

See [SECURITY.md](SECURITY.md). Advisories are handled privately and fixed in
a patch release of the latest minor line.

## Path to a second maintainer

Tracked openly because it is the main project risk:

- [x] Review rules and code owners written down (CONTRIBUTING.md, CODEOWNERS)
- [x] Releases reproducible from CI alone (no local builds, no API tokens)
- [ ] A core reviewer appointed (needs a person; see MAINTAINERS.md)
- [ ] Second PyPI owner and GitHub admin
- [ ] Two-person rule for releases

## Outstanding items that need people, not code

These are part of the 1.0 bar and cannot be completed by a code change:

| Item | Status | Owner |
| --- | --- | --- |
| Independent external security review of the core, the HTTP gateway and the SQL analyst | Not started; scope = core modules + `server/` + `pipelines/sql_analyst/` | Maintainers |
| Second maintainer | Seat open | Maintainers |
| Named production users (listed with their permission in `ADOPTERS.md`) | None listed yet | Users: open a PR |
| A period with no serious (security or data-loss) defects | Clock starts at 0.4.3; target 90 days | Maintainers |

# Contributing to Winnow

Thank you for contributing to Winnow!

## Development Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Build

```bash
git clone https://github.com/lgtm-hq/winnow.git
cd winnow
make setup
```

## Linting and Testing

We use [lintro](https://github.com/lgtm-hq/py-lintro) for linting and formatting.

```bash
make lint    # uv run lintro chk
make fmt     # uv run lintro fmt
make test    # pytest with 85% coverage gate
```

Tests run in parallel, one process per core. To run one test in a single process, for
example to use a debugger, add `-n 0`: `uv run pytest -n 0 tests/path/test_file.py`.

### CI tooling pins

The workflows in `.github/workflows/` call reusables from
[lgtm-ci](https://github.com/lgtm-hq/lgtm-ci). Those pins are bumped manually, not by
Renovate: every `uses:` and `tooling-ref:` line moves together to the same commit SHA in
one PR, with a `# vX.Y.Z` comment naming the release. Before opening the PR, check that
exactly one SHA remains:

```bash
grep -rhoE "lgtm-ci[^@]*@[0-9a-f]{40}|tooling-ref: '[0-9a-f]{40}'" .github/workflows \
  | grep -oE "[0-9a-f]{40}" | sort -u
```

## Commits and Pull Requests

- Use [Conventional Commits](https://www.conventionalcommits.org/) in PR titles
- Squash merge is required; the PR title becomes the merge commit
- Sign commits with `-s` per [DCO.md](DCO.md)
- Every PR must pass CI before merge

## Release Process

Releases are automated via CI on `main` using semantic versioning from conventional
commit PR titles.

## Questions

Open a [GitHub issue](https://github.com/lgtm-hq/winnow/issues) or see
[SECURITY.md](SECURITY.md) for security reports.

# Contributing to fast-agent

For bugs, include the fast-agent version, operating system, steps to reproduce and
expected behavior. Remove private data from logs. For vulnerabilities, use
[private reporting](SECURITY.md) instead of opening an issue.

For larger changes, discuss the approach in an issue before starting. For a
focused fix, a pull request with a regression test is welcome.

## Local checks

From a trusted checkout with [uv](https://docs.astral.sh/uv/) installed:

```sh
uv sync --locked --group dev
uv run scripts/format.py --check
uv run scripts/lint.py
uv run pytest tests/unit -q
```

Run the relevant integration tests for changes that cross process or network
boundaries. Do not run untrusted PR code with provider keys or other credentials
available. If you change a private SDK workaround, update
[the exceptions log](docs/update-exceptions.md).

## Pull requests

- Follow the [contributor notes](AGENTS.md), including the repository star and
  contributor question.
- Explain the user-visible change and how you tested it. Prefer tests of observable
  behavior and avoid unrelated formatting changes.
- A maintainer may need to approve CI for a fork. Resolve review comments before
  merging. See [maintainer responsibilities](MAINTAINERS.md) for review policy.

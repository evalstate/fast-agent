# Maintaining fast-agent

| Maintainer | Responsibilities |
| --- | --- |
| [@evalstate](https://github.com/evalstate) | Project owner, development, repository administration and production releases |
| [@olaservo](https://github.com/olaservo) | Development, issue triage, code review, merges and release preparation |

## Day-to-day decisions

Either maintainer can triage issues, review contributions and merge routine changes,
including their own PRs, once required checks pass and review conversations are resolved.
Use squash or rebase to keep `main` linear. If a change breaks `main`, prioritize a
revert and link the follow-up issue.

Discuss breaking changes, major architectural decisions and changes to security
boundaries together before merging. If there is disagreement, leave the PR open
and record the decision before proceeding. Report vulnerabilities [privately](SECURITY.md).

## Releases and access

- Ask @evalstate to review changes to the [owner-reviewed paths](.github/CODEOWNERS).
  Release preparation can include drafting notes and proposing a version bump.
- Coordinate version bumps and release tags with @evalstate. Before approving a
  production deployment, verify that the release commit matches the reviewed code
  and tag, and check the workflow and artifacts for all three PyPI packages.
- GitHub Actions publishes via PyPI Trusted Publishing. Repository access does not
  require a PyPI token, shared account or access to production credentials.
- Use two-factor authentication and individual credentials. If an account, device
  or token may be compromised, notify the owner privately right away. The owner
  can suspend access and publishing while investigating.

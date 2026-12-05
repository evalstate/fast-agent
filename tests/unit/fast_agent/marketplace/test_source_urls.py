from __future__ import annotations

import pytest

from fast_agent.marketplace import source_urls

_RAW = "https://raw.githubusercontent.com"
_EXAMPLE_SKILLS_DEFAULT_CANDIDATES = [
    f"{_RAW}/example/skills/main/.claude-plugin/marketplace.json",
    f"{_RAW}/example/skills/main/marketplace.json",
    f"{_RAW}/example/skills/master/.claude-plugin/marketplace.json",
    f"{_RAW}/example/skills/master/marketplace.json",
]


def _marketplace_candidates(base: str) -> list[str]:
    return [f"{base}/.claude-plugin/marketplace.json", f"{base}/marketplace.json"]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        pytest.param(
            "https://github.com/example/skills",
            _EXAMPLE_SKILLS_DEFAULT_CANDIDATES,
            id="github_repo",
        ),
        pytest.param(
            "https://GitHub.com/example/skills",
            _EXAMPLE_SKILLS_DEFAULT_CANDIDATES,
            id="normalize_github_host_case",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/main/examples/skills/foo",
            _marketplace_candidates(f"{_RAW}/org/repo/main/examples/skills/foo"),
            id="keep_default_branch_before_nested_skill_path",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/feature/demo/skills/foo",
            _marketplace_candidates(f"{_RAW}/org/repo/feature/demo/skills/foo"),
            id="preserve_slash_branch_for_skill_path",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/feature/skills/foo",
            _marketplace_candidates(f"{_RAW}/org/repo/feature/skills/foo"),
            id="preserve_anchor_named_slash_branch",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/main/catalog/MARKETPLACE.JSON",
            [f"{_RAW}/org/repo/main/catalog/MARKETPLACE.JSON"],
            id="detects_uppercase_marketplace_filename",
        ),
    ],
)
def test_candidate_marketplace_urls(url: str, expected: list[str]) -> None:
    assert source_urls.candidate_marketplace_urls(url) == expected


def test_github_host_helpers_normalize_case_and_padding() -> None:
    assert source_urls.is_github_web_host(" GitHub.com ")
    assert source_urls.is_github_web_host(" WWW.GITHUB.COM ")
    assert source_urls.is_github_raw_host(" RAW.GITHUBUSERCONTENT.COM ")
    assert not source_urls.is_github_web_host("raw.githubusercontent.com")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        pytest.param(
            "  https://github.com/example/skills/blob/main/skills/alpha/marketplace.json  ",
            f"{_RAW}/example/skills/main/skills/alpha/marketplace.json",
            id="strips_outer_whitespace_for_github_blob",
        ),
        pytest.param(
            "https://github.com/example/skills/blob/feature/demo/skills/alpha/marketplace.json",
            f"{_RAW}/example/skills/feature/demo/skills/alpha/marketplace.json",
            id="preserves_slash_branch_for_github_blob",
        ),
        pytest.param(
            f"{_RAW}/example/skills/release/candidate/.claude-plugin/marketplace.json",
            f"{_RAW}/example/skills/release/candidate/.claude-plugin/marketplace.json",
            id="keeps_raw_github_url_stable",
        ),
        pytest.param(
            "https://github.com/example/skills/tree/main/plugins/example",
            "https://github.com/example/skills/tree/main/plugins/example",
            id="leaves_github_tree_url_for_candidate_expansion",
        ),
    ],
)
def test_normalize_marketplace_url(url: str, expected: str) -> None:
    assert source_urls.normalize_marketplace_url(url) == expected


@pytest.mark.parametrize(
    ("url", "repo_url", "repo_ref", "repo_path"),
    [
        pytest.param(
            "  https://github.com/example/skills/tree/main/skills/alpha  ",
            "https://github.com/example/skills",
            "main",
            "skills/alpha",
            id="strips_outer_whitespace",
        ),
        pytest.param(
            "https://github.com/example/skills/blob/feature/demo/skills/alpha/SKILL.md",
            "https://github.com/example/skills",
            "feature/demo",
            "skills/alpha/SKILL.md",
            id="preserves_slash_branch_for_skill_path",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/main/examples/skills/foo",
            "https://github.com/org/repo",
            "main",
            "examples/skills/foo",
            id="tree_keeps_default_branch_before_nested_skill_path",
        ),
        pytest.param(
            "https://github.com/org/repo/blob/main/examples/skills/foo",
            "https://github.com/org/repo",
            "main",
            "examples/skills/foo",
            id="blob_keeps_default_branch_before_nested_skill_path",
        ),
        pytest.param(
            "https://github.com/example/skills/tree/dev/examples/skills/alpha",
            "https://github.com/example/skills",
            "dev",
            "examples/skills/alpha",
            id="keeps_common_branch_dev_before_nested_skill_path",
        ),
        pytest.param(
            "https://github.com/example/skills/tree/gh-pages/examples/skills/alpha",
            "https://github.com/example/skills",
            "gh-pages",
            "examples/skills/alpha",
            id="keeps_common_branch_gh_pages_before_nested_skill_path",
        ),
        pytest.param(
            "https://github.com/example/skills/tree/candidate/examples/skills/alpha",
            "https://github.com/example/skills",
            "candidate",
            "examples/skills/alpha",
            id="keeps_single_segment_branch_before_common_path_prefix",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/feature/examples/skills/foo",
            "https://github.com/org/repo",
            "feature/examples",
            "skills/foo",
            id="preserves_namespaced_branch_before_common_path_prefix",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/feature/demo/examples/skills/foo",
            "https://github.com/org/repo",
            "feature/demo",
            "examples/skills/foo",
            id="preserves_slash_branch_before_common_path_prefix",
        ),
        pytest.param(
            "https://github.com/org/repo/tree/feature/skills/foo",
            "https://github.com/org/repo",
            "feature/skills",
            "foo",
            id="preserves_anchor_named_slash_branch",
        ),
        pytest.param(
            f"{_RAW}/org/repo/main/examples/skills/foo/SKILL.md",
            "https://github.com/org/repo",
            "main",
            "examples/skills/foo/SKILL.md",
            id="raw_keeps_main_ref_for_nested_skill_path",
        ),
        pytest.param(
            f"{_RAW}/org/repo/feature/demo/examples/skills/foo/SKILL.md",
            "https://github.com/org/repo",
            "feature/demo",
            "examples/skills/foo/SKILL.md",
            id="raw_preserves_slash_branch_before_common_path_prefix",
        ),
        pytest.param(
            "https://RAW.GitHubUserContent.com/org/repo/main/skills/foo/SKILL.md",
            "https://github.com/org/repo",
            "main",
            "skills/foo/SKILL.md",
            id="raw_normalizes_host_case",
        ),
        pytest.param(
            f"{_RAW}/example/skills/release/candidate/.claude-plugin/marketplace.json",
            "https://github.com/example/skills",
            "release/candidate",
            ".claude-plugin/marketplace.json",
            id="raw_preserves_slash_branch_for_marketplace_path",
        ),
        pytest.param(
            f"{_RAW}/example/skills/8671bab1e33273e60b5f5931ea83da92de00a6dd/catalog/marketplace.json",
            "https://github.com/example/skills",
            "8671bab1e33273e60b5f5931ea83da92de00a6dd",
            "catalog/marketplace.json",
            id="raw_splits_commit_sha_before_nested_marketplace_path",
        ),
        pytest.param(
            "https://github.com/example/skills/blob/8671bab1e33273e60b5f5931ea83da92de00a6dd/catalog/marketplace.json",
            "https://github.com/example/skills",
            "8671bab1e33273e60b5f5931ea83da92de00a6dd",
            "catalog/marketplace.json",
            id="blob_splits_commit_sha_before_nested_marketplace_path",
        ),
    ],
)
def test_parse_github_url(url: str, repo_url: str, repo_ref: str, repo_path: str) -> None:
    parsed = source_urls.parse_github_url(url)

    assert parsed is not None
    assert (parsed.repo_url, parsed.repo_ref, parsed.repo_path) == (repo_url, repo_ref, repo_path)


@pytest.mark.parametrize(
    ("value", "probable_url", "git_source_url"),
    [
        ("https://github.com/example/skills", True, True),
        ("file:///tmp/marketplace.json", False, None),
        ("git@github.com:example/skills.git", False, True),
        ("plugins/finder", False, False),
        ("", False, False),
    ],
    ids=["https", "file_uri", "scp_style", "relative_path", "empty"],
)
def test_url_kind_detection(value: str, probable_url: bool, git_source_url: bool | None) -> None:
    """is_probable_url requires scheme+host; is_git_source_url also accepts scp-style."""
    assert source_urls.is_probable_url(value) is probable_url
    if git_source_url is not None:
        assert source_urls.is_git_source_url(value) is git_source_url


@pytest.mark.parametrize(
    ("repo_url", "expected"),
    [
        (
            "https://github.com/example/skills",
            f"{_RAW}/example/skills/release/v1/skills/alpha/SKILL.md",
        ),
        ("https://gitlab.com/example/skills", None),
    ],
    ids=["github_repo", "rejects_non_github_repo"],
)
def test_github_raw_file_url(repo_url: str, expected: str | None) -> None:
    assert (
        source_urls.github_raw_file_url(
            repo_url=repo_url,
            repo_ref="release/v1",
            repo_path="skills/alpha/SKILL.md",
        )
        == expected
    )


def test_first_nonempty_str_returns_first_trimmed_string() -> None:
    payload: dict[str, object] = {
        "name": "   ",
        "slug": " finder ",
        "title": "Ignored",
        "count": 3,
    }

    assert source_urls.first_nonempty_str(payload, "name", "slug", "title") == "finder"
    assert source_urls.first_nonempty_str(payload, "count", "missing") is None


def test_explicit_entry_source_url_excludes_context_source_url() -> None:
    payload = {
        "source_url": "https://example.com/marketplace.json",
        "url": "https://github.com/example/skills",
    }

    assert (
        source_urls.explicit_entry_source_url(
            {"source_url": "https://example.com/marketplace.json"},
            "source_url",
            default_source_url="https://example.com/marketplace.json",
        )
        is None
    )
    assert (
        source_urls.explicit_entry_source_url(
            payload,
            "source_url",
            "url",
            default_source_url="https://example.com/marketplace.json",
        )
        == "https://github.com/example/skills"
    )


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param(
            {"repo_url": "https://github.com/org/repo/tree/main/examples/skills/foo"},
            ("https://github.com/org/repo", "main", "examples/skills/foo"),
            id="normalizes_github_tree_repo_url",
        ),
        pytest.param(
            {"repo_url": "https://github.com/org/repo/tree/feature/demo/examples/skills/foo"},
            ("https://github.com/org/repo", "feature/demo", "examples/skills/foo"),
            id="preserves_slash_branch_before_common_path_prefix",
        ),
        pytest.param(
            {
                "repo": "https://github.com/org/repo/tree/main/examples/skills/foo",
                "ref": "release/v1",
                "repo_path": "skills/bar",
            },
            ("https://github.com/org/repo", "release/v1", "skills/bar"),
            id="preserves_explicit_ref_and_path",
        ),
    ],
)
def test_marketplace_repo_fields(payload: dict[str, str], expected: tuple[str, str, str]) -> None:
    fields = source_urls.marketplace_repo_fields(payload, repo_path_keys=("path", "repo_path"))

    assert (fields.repo_url, fields.repo_ref, fields.repo_path) == expected

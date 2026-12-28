"""Unit tests for HuggingFace authentication utilities."""

import pytest

from fast_agent.mcp.hf_auth import (
    HF_CLI_AMBIENT_AUTH_POLICY,
    HF_EXPLICIT_BEARER_AUTH_POLICY,
    add_explicit_bearer_auth_header,
    add_hf_auth_header,
    get_hf_token_from_env,
    is_hf_space_url,
    is_huggingface_url,
)

TOKEN = "test_token_123"
BASE_HEADERS = {"Content-Type": "application/json", "User-Agent": "test"}


def _no_hub_token() -> None:
    """Token provider that always returns None (no huggingface_hub token)."""
    return None


@pytest.fixture
def set_hf_token(monkeypatch: pytest.MonkeyPatch):
    """Set (or clear, with ``None``) HF_TOKEN for the duration of a test."""

    def _set(value: str | None) -> None:
        if value is None:
            monkeypatch.delenv("HF_TOKEN", raising=False)
        else:
            monkeypatch.setenv("HF_TOKEN", value)

    return _set


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://hf.co/some/path", True),
        ("https://hf.co/some/path", True),
        ("http://huggingface.co/some/path", True),
        ("https://huggingface.co/some/path", True),
        ("https://api.hf.co/some/path", False),
        ("https://api.huggingface.co/some/path", False),
        ("https://example.com/some/path", False),
        ("https://github.com/some/repo", False),
        ("not-a-url", False),
        ("", False),
        ("https://hf.co:8080/path", True),
        ("https://hf.co/models/gpt2?revision=main", True),
        ("https://space-name.hf.space", True),
        ("https://evalstate-parler-tts-expresso.hf.space/api/v1", True),
        ("https://my-awesome-space.hf.space", True),
        ("https://space123.hf.space", True),
        ("http://test-space.hf.space", True),
        ("https://space.hf.space:8080/path", True),
        # Hostnames are case-insensitive.
        ("https://SPACE.hf.space", True),
        ("https://space.HF.SPACE", True),
        ("https://space.Hf.Space", True),
        ("https://My-Space.hf.space", True),
        # .hf.space spoofing attempts and invalid space names are rejected.
        ("https://evil.hf.space.com", False),
        ("https://malicious.hf.space.evil.com", False),
        ("https://hf.space.malicious.com", False),
        ("https://notreally.hf.space.attacker.net", False),
        ("https://hf.space", False),
        ("https://.hf.space", False),
        ("https://..hf.space", False),
        ("https://-.hf.space", False),
        ("https:// .hf.space", False),
        ("https://sub.space.hf.space", False),
        ("https://api.space.hf.space", False),
        ("https://hf.space.really", False),
        # Path, query, and fragment injection cannot bypass host validation.
        ("https://evil.com/space.hf.space", False),
        ("https://attacker.net?redirect=space.hf.space", False),
        ("https://malicious.com#space.hf.space", False),
    ],
)
def test_is_huggingface_url(url: str, expected: bool) -> None:
    assert is_huggingface_url(url) is expected


def test_is_hf_space_url_distinguishes_hub_domain() -> None:
    assert is_hf_space_url("https://space.hf.space/api") is True
    assert is_hf_space_url("https://huggingface.co/mcp?mix=jobs") is False


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [("test_token_123", "test_token_123"), (None, None), ("", None)],
    ids=["present", "absent", "empty-string"],
)
def test_get_hf_token_from_env(set_hf_token, env_value: str | None, expected: str | None) -> None:
    set_hf_token(env_value)

    assert get_hf_token_from_env(hub_token_provider=_no_hub_token) == expected


@pytest.mark.parametrize(
    ("url", "existing", "expected"),
    [
        pytest.param(
            "https://hf.co/models", None, {"Authorization": f"Bearer {TOKEN}"}, id="hf-co"
        ),
        pytest.param(
            "https://huggingface.co/models",
            None,
            {"Authorization": f"Bearer {TOKEN}"},
            id="huggingface-co",
        ),
        pytest.param(
            "https://myspace.hf.space/api",
            None,
            {"X-HF-Authorization": f"Bearer {TOKEN}"},
            id="hf-space-uses-x-hf-authorization-only",
        ),
        pytest.param(
            "https://hf.co/models",
            BASE_HEADERS,
            {**BASE_HEADERS, "Authorization": f"Bearer {TOKEN}"},
            id="hf-co-preserves-existing-headers",
        ),
        pytest.param(
            "https://myspace.hf.space/api",
            BASE_HEADERS,
            {**BASE_HEADERS, "X-HF-Authorization": f"Bearer {TOKEN}"},
            id="hf-space-preserves-existing-headers",
        ),
        pytest.param(
            "https://hf.co/models",
            {"Authorization": "Bearer existing_token"},
            {"Authorization": "Bearer existing_token"},
            id="hf-co-keeps-existing-authorization",
        ),
        pytest.param(
            "https://hf.co/models",
            {"authorization": "Bearer existing_token"},
            {"authorization": "Bearer existing_token"},
            id="lowercase-authorization-prevents-ambient-auth",
        ),
        pytest.param(
            "https://hf.co/models",
            {"Authorization": "Bearer user_provided_token", "Content-Type": "application/json"},
            {"Authorization": "Bearer user_provided_token", "Content-Type": "application/json"},
            id="existing-authorization-never-modified",
        ),
        pytest.param(
            "https://myspace.hf.space/api",
            {"X-HF-Authorization": "Bearer existing_token"},
            {"X-HF-Authorization": "Bearer existing_token"},
            id="hf-space-keeps-existing-x-hf-authorization",
        ),
        pytest.param(
            "https://example.com/api",
            {"Content-Type": "application/json"},
            {"Content-Type": "application/json"},
            id="non-hf-url-returns-original",
        ),
        pytest.param("https://github.com/user/repo", None, None, id="github-gets-no-token"),
    ],
)
def test_add_hf_auth_header_with_token(
    set_hf_token,
    url: str,
    existing: dict[str, str] | None,
    expected: dict[str, str] | None,
) -> None:
    set_hf_token(TOKEN)

    assert add_hf_auth_header(url, None if existing is None else dict(existing)) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://space-name.hf.space",
        "https://my-awesome-space.hf.space/api",
        "http://test123.hf.space:8080/path",
        "https://evalstate-parler-tts-expresso.hf.space/v1/generate",
    ],
)
def test_add_hf_auth_header_uses_x_hf_authorization_for_valid_spaces(
    set_hf_token, url: str
) -> None:
    set_hf_token(TOKEN)

    assert add_hf_auth_header(url, None) == {"X-HF-Authorization": f"Bearer {TOKEN}"}


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.com/hf.co/fake",
        "https://hf.co.evil.com/fake",
        "https://api.hf.co/models",
        "https://subdomain.huggingface.co/models",
        "https://localhost:8080/test",
        "http://127.0.0.1:3000/api",
        "https://openai.com/api",
        "https://evil.hf.space.com",
        "https://malicious.hf.space.evil.com",
        "https://hf.space.malicious.com",
        "https://sub.space.hf.space",
        "https://hf.space",
        "https://.hf.space",
    ],
)
def test_add_hf_auth_header_never_leaks_token_to_non_hf_hosts(set_hf_token, url: str) -> None:
    set_hf_token("secret_token")

    result = add_hf_auth_header(url, None)

    assert not result or "secret_token" not in str(result.values())


@pytest.mark.parametrize(
    ("url", "hub_token_provider"),
    [
        pytest.param("https://example.com/api", None, id="no-auth-needed"),
        pytest.param("https://hf.co/models", _no_hub_token, id="no-token-available"),
    ],
)
def test_add_hf_auth_header_returns_none_without_headers(
    set_hf_token, url: str, hub_token_provider
) -> None:
    set_hf_token(None)

    assert add_hf_auth_header(url, None, hub_token_provider) is None


def test_explicit_bearer_auth_uses_authorization_for_hf_space() -> None:
    result = add_explicit_bearer_auth_header("https://demo.hf.space/a2a/jsonrpc", None, "abc")
    assert result == {"Authorization": "Bearer abc"}


@pytest.mark.parametrize(
    ("policy", "url", "header"),
    [
        (HF_CLI_AMBIENT_AUTH_POLICY, "https://demo.hf.space/api", "X-HF-Authorization"),
        (HF_EXPLICIT_BEARER_AUTH_POLICY, "https://demo.hf.space/a2a/jsonrpc", "Authorization"),
        (HF_CLI_AMBIENT_AUTH_POLICY, "https://huggingface.co/mcp?mix=jobs", "Authorization"),
    ],
)
def test_policies_make_hf_space_header_choice_explicit(policy, url: str, header: str) -> None:
    assert policy.header_for_url(url) == header

"""Provider name normalization shared by MCP serve and provider credential lookup."""

from fast_agent.utils.text import strip_casefold


def normalize_serve_oauth_provider(provider: str | None) -> str | None:
    if provider is None:
        return None
    normalized = strip_casefold(provider)
    if normalized in {"hf", "huggingface"}:
        return "huggingface"
    return normalized or None

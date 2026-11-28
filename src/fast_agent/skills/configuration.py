"""Settings-aware skills configuration helpers."""

from __future__ import annotations

from fast_agent.config import Settings, get_settings
from fast_agent.marketplace import registry_urls as marketplace_registry_urls
from fast_agent.marketplace.registry_urls import format_marketplace_display_url
from fast_agent.skills.models import DEFAULT_MARKETPLACE_URL, DEFAULT_SKILL_REGISTRIES


def get_marketplace_url(settings: Settings | None = None) -> str:
    skills_settings = (settings or get_settings()).skills
    return marketplace_registry_urls.resolve_active_registry_url(
        skills_settings.marketplace_url,
        skills_settings.marketplace_urls,
        default_url=DEFAULT_MARKETPLACE_URL,
    )


def resolve_skill_registries(settings: Settings | None = None) -> list[str]:
    skills_settings = (settings or get_settings()).skills
    return marketplace_registry_urls.resolve_registry_urls(
        skills_settings.marketplace_urls,
        default_urls=DEFAULT_SKILL_REGISTRIES,
        active_url=skills_settings.marketplace_url,
    )


__all__ = [
    "format_marketplace_display_url",
    "get_marketplace_url",
    "resolve_skill_registries",
]

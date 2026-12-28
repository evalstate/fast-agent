"""Read-only catalogue for completing fully qualified model mentions."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode

from fast_agent.core.exceptions import ModelConfigError, ProviderKeyError
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.copilot.oauth import get_copilot_token_status
from fast_agent.llm.provider.google.vertex_config import google_vertex_legacy_enabled
from fast_agent.llm.provider.openai.xai_oauth import XAI_OAUTH_ONLY_MODELS
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import format_reasoning_setting
from fast_agent.ui.model_picker_common import (
    REFER_TO_DOCS_PROVIDERS,
    build_snapshot,
    has_explicit_provider_prefix,
    oauth_credential_summary,
)
from fast_agent.ui.model_picker_state import provider_display_name

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fast_agent.config import Settings
    from fast_agent.llm.model_factory import ParsedModelSpec
    from fast_agent.ui.model_picker_common import ProviderOption


@dataclass(frozen=True, slots=True)
class ModelMention:
    spec: str
    provider: str
    model: str
    access: str
    recent: bool
    metered: bool
    _aliases: tuple[str, ...] = field(default=(), repr=False, compare=False)


_EXCLUDED_PROVIDERS = frozenset(
    {
        *REFER_TO_DOCS_PROVIDERS,
        Provider.FAST_AGENT,
        Provider.GENERIC,
        Provider.OPENRESPONSES,
        Provider.ANTHROPIC_VERTEX,
        Provider.GOOGLE_VERTEX,
    }
)
_DEFAULT_ENDPOINTS = {
    Provider.ANTHROPIC: "https://api.anthropic.com",
    Provider.CODEX_RESPONSES: "https://chatgpt.com/backend-api/codex",
    Provider.COPILOT: "https://api.githubcopilot.com",
    Provider.GROQ: "https://api.groq.com/openai/v1",
    Provider.HUGGINGFACE: "https://router.huggingface.co/v1",
    Provider.META_AI: "https://api.meta.ai/v1",
    Provider.OPENAI: "https://api.openai.com/v1",
    Provider.RESPONSES: "https://api.openai.com/v1",
    Provider.XAI: "https://api.x.ai/v1",
}
_ENDPOINT_ENV_VARS = {
    Provider.ANTHROPIC: "ANTHROPIC_BASE_URL",
    Provider.GOOGLE: "GOOGLE_GEMINI_BASE_URL",
    Provider.META_AI: "META_AI_BASE_URL",
    Provider.OPENAI: "OPENAI_BASE_URL",
    Provider.RESPONSES: "OPENAI_BASE_URL",
    Provider.XAI: "XAI_BASE_URL",
}
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*(?::[A-Za-z0-9._-]+)?")
_WORD = re.compile(r"[^\W_]+")


def _standard_endpoint(settings: Settings, provider: Provider) -> bool:
    section = getattr(settings, provider.config_name, None)
    if provider is Provider.RESPONSES and section is None:
        section = settings.openai
    endpoint = getattr(section, "base_url", None)
    env_var = _ENDPOINT_ENV_VARS.get(provider)
    default = _DEFAULT_ENDPOINTS.get(provider)
    return all(
        not url or url.strip().rstrip("/") == default
        for url in (endpoint, os.getenv(env_var) if env_var else None)
    )


def _oauth_ready(provider: Provider) -> bool:
    try:
        return oauth_credential_summary(provider).active
    except (OSError, ValueError, ProviderKeyError):
        return False


def _copilot_access() -> str | None:
    try:
        status = get_copilot_token_status()
    except (OSError, ValueError, ProviderKeyError):
        return None
    if status.get("present") and not status.get("expired"):
        return "Token" if status.get("source") == "environment" else "OAuth"
    return None


def _provider_access(option: ProviderOption) -> tuple[str, bool] | None:
    provider, label = option.provider, option.credential_label
    if provider is Provider.COPILOT:
        credential = _copilot_access()
        return (f"Plan · {credential}", False) if credential else None
    if provider is Provider.CODEX_RESPONSES:
        # The Codex gateway uses the plan even when the token is provided explicitly.
        if option.active and label in {"api key", "env"}:
            return "Plan · Token", False
        return ("Plan · OAuth", False) if _oauth_ready(provider) else None
    if not option.active or label not in {"api key", "env", "hf login"}:
        return None
    if provider is Provider.HUGGINGFACE:
        return ("$ Metered · HF login" if label == "hf login" else "$ Metered · HF token", True)
    if provider is Provider.META_AI:
        return "API key", False  # The catalogue has no billing information for this route.
    return "$ Metered · API key", True


def _parse_route(raw: str) -> ParsedModelSpec | None:
    try:
        parsed = ModelFactory.parse_model_spec(raw, presets=ModelFactory.MODEL_PRESETS)
    except ModelConfigError:
        return None
    if not _MODEL_ID.fullmatch(parsed.model_name) or parsed.query_overrides.profile is not None:
        return None
    return parsed


def _qualified_spec(parsed: ParsedModelSpec) -> str | None:
    """Keep model query overrides, including defaults provided by a built-in alias."""
    source, _, explicit = parsed.raw_input.partition("?")
    preset_base = source.rsplit(":", 1)[0]
    _, _, defaults = ModelFactory.MODEL_PRESETS.get(preset_base, "").partition("?")
    explicit_pairs = parse_qsl(explicit, keep_blank_values=True)
    explicit_keys = {key for key, _ in explicit_pairs}
    pairs = [
        (key, value)
        for key, value in parse_qsl(defaults, keep_blank_values=True)
        if key not in explicit_keys
    ] + explicit_pairs
    base = f"{parsed.provider.config_name}.{parsed.model_name}"
    if not pairs:
        return base

    # Validate each value before reproducing it: the parser can ignore an
    # earlier invalid value if the same setting is supplied a second time.
    if explicit_pairs and any(
        _parse_route(f"{base}?{urlencode([pair])}") is None for pair in explicit_pairs
    ):
        return None
    spec = f"{base}?{urlencode(pairs)}"
    canonical = _parse_route(spec)
    if canonical is None or canonical.query_overrides != parsed.query_overrides:
        return None
    return spec


def _model_label(parsed: ParsedModelSpec, label: str, spec: str) -> str:
    pieces = [label]
    if parsed.reasoning_effort is not None:
        pieces.append(format_reasoning_setting(parsed.reasoning_effort).removeprefix("effort="))
    query = spec.partition("?")[2]
    pieces.extend(
        f"{key}={value}" for key, value in parse_qsl(query) if key not in {"reasoning", "instant"}
    )
    return " · ".join(pieces)


def load_model_mentions(
    settings: Settings, recent_models: Sequence[str] = ()
) -> tuple[ModelMention, ...]:
    """Build a completion snapshot from local credential state, without refreshing it.

    Openers can load this off the UI thread (local keyrings can block); filtering
    on each keystroke should call only :func:`search_model_mentions`.
    """
    snapshot = build_snapshot(
        config_payload=settings.model_dump(), defer_oauth=True, defer_adc=True
    )
    options = {
        option.provider: option
        for option in snapshot.providers
        if option.provider is not None and option.provider not in _EXCLUDED_PROVIDERS
    }
    if google_vertex_legacy_enabled(snapshot.config_payload) or os.getenv(
        "GOOGLE_GENAI_USE_VERTEXAI", ""
    ).casefold() in {
        "true",
        "1",
    }:
        # Checking ADC readiness can hit the metadata service, and an API key
        # configured alongside Vertex is not the credential used on that route.
        options.pop(Provider.GOOGLE, None)

    endpoint_options = {
        provider: option
        for provider, option in options.items()
        if _standard_endpoint(settings, provider)
    }
    access_by_provider = {
        provider: _provider_access(option) for provider, option in endpoint_options.items()
    }
    xai_oauth = Provider.XAI in endpoint_options and _oauth_ready(Provider.XAI)

    # Overlays can change the endpoint or model binding without changing the
    # visible model ID. Don't expand or suggest one through a mention.
    overlays = {
        entry.alias.casefold()
        for option in snapshot.providers
        if option.overlay_group
        for entry in option.curated_entries
    }
    aliases: dict[tuple[Provider, str], set[str]] = defaultdict(set)
    providers_by_model: dict[str, set[Provider]] = defaultdict(set)
    entries = []
    for option in options.values():
        for entry in option.curated_entries:
            parsed = _parse_route(entry.model)
            if parsed is not None and parsed.provider == option.provider:
                identity = (parsed.provider, parsed.model_name)
                aliases[identity].add(entry.alias)
                providers_by_model[parsed.model_name.casefold()].add(parsed.provider)
                entries.append((parsed, entry))

    for alias in ModelFactory.MODEL_PRESETS:
        if (parsed := _parse_route(alias)) is not None and parsed.provider in options:
            aliases[(parsed.provider, parsed.model_name)].add(alias)
            providers_by_model[parsed.model_name.casefold()].add(parsed.provider)

    def mention(parsed: ParsedModelSpec, label: str | None = None) -> ModelMention | None:
        provider, name = parsed.provider, parsed.model_name
        access = access_by_provider.get(provider)
        if provider is Provider.XAI and (name in XAI_OAUTH_ONLY_MODELS or access is None):
            access = ("Plan · OAuth", False) if xai_oauth else None
        if access is None:
            return None
        spec = _qualified_spec(parsed)
        if spec is None or spec.partition("?")[0].casefold() in overlays:
            return None
        billing, metered = access
        return ModelMention(
            spec=spec,
            provider="Codex"
            if provider is Provider.CODEX_RESPONSES
            else provider_display_name(options[provider]),
            model=_model_label(parsed, label or name, spec),
            access=billing,
            recent=False,
            metered=metered,
            _aliases=tuple(sorted(aliases.get((provider, name), ()))),
        )

    current: dict[str, ModelMention] = {}
    for parsed, entry in entries:
        if entry.current and (row := mention(parsed, entry.display_label)) is not None:
            current.setdefault(row.spec, row)
    recent: dict[str, ModelMention] = {}
    for raw in recent_models:
        raw = raw.strip()
        source = raw.partition("?")[0].rsplit(":", 1)[0]
        if not raw or source.casefold() in overlays or (parsed := _parse_route(raw)) is None:
            continue
        provider, name = parsed.provider, parsed.model_name
        if not has_explicit_provider_prefix(source):
            # A bare model label can occur on both a plan and a metered route.
            # Only an explicit route or a distinctive alias disambiguates it.
            if source not in ModelFactory.MODEL_PRESETS or (
                source.casefold() == name.casefold()
                and len(providers_by_model[name.casefold()]) > 1
            ):
                continue
        if (provider, name) not in aliases:
            params = ModelDatabase.MODELS.get(name)
            if params is None or params.default_provider != provider:
                continue
        if (row := mention(parsed)) is not None:
            recent.setdefault(row.spec, replace(current.pop(row.spec, row), recent=True))
    return (*recent.values(), *current.values())


def _search_rank(fields: tuple[str, ...], query: str, terms: list[str]) -> int | None:
    if query in fields:
        return 0
    if any(value.startswith(query) for value in fields):
        return 1
    if any(query in value for value in fields):
        return 2
    if terms and all(any(term in value for value in fields) for term in terms):
        return 3
    return None


def _is_subsequence(needle: str, value: str) -> bool:
    characters = iter(value)
    return all(char in characters for char in needle)


def _tie_break(mention: ModelMention) -> tuple[bool, bool]:
    # Keep the actual most-recently-used order. Prefer plans for other equal matches.
    return not mention.recent, not mention.recent and mention.metered


def search_model_mentions(mentions: Sequence[ModelMention], query: str) -> list[ModelMention]:
    """Rank model, provider and alias matches, favoring recent then non-metered ties."""
    needle = query.strip().casefold()
    if not needle:
        return sorted(mentions, key=_tie_break)
    terms = _WORD.findall(needle)
    fields_by_mention = [
        (
            mention,
            tuple(
                value.casefold()
                for value in (mention.model, mention.provider, mention.spec, *mention._aliases)
            ),
        )
        for mention in mentions
    ]
    ranked = [
        (rank, mention)
        for mention, fields in fields_by_mention
        if (rank := _search_rank(fields, needle, terms)) is not None
    ]
    if ranked:
        return [row for _, row in sorted(ranked, key=lambda item: (item[0], *_tie_break(item[1])))]
    # Only use ordered-character abbreviations when there are no stronger
    # matches, so a common alias doesn't also surface unrelated models.
    if len(needle) >= 3 and needle.isalnum():
        return sorted(
            (
                row
                for row, fields in fields_by_mention
                if any(_is_subsequence(needle, value) for value in fields)
            ),
            key=_tie_break,
        )
    return []

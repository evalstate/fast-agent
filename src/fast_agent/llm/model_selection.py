"""Model selection helpers for current, listed, and fast model recommendations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

from fast_agent.llm.model_aliases import ANTHROPIC_VERTEX_MODEL_IDS, BUILTIN_MODEL_ALIASES
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_overlays import (
    ModelOverlayRegistry,
    load_model_overlay_registry,
)
from fast_agent.llm.provider.copilot.models import COPILOT_PICKER_MODELS
from fast_agent.llm.provider.google.vertex_config import google_vertex_legacy_enabled
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_model_catalog import ProviderModelCatalogRegistry
from fast_agent.llm.provider_types import Provider
from fast_agent.utils.collections import unique_preserve_order
from fast_agent.utils.huggingface_hub import get_huggingface_hub_token, get_huggingface_profile

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class CatalogModelEntry:
    """An explicit model catalog entry for a provider preset token."""

    alias: str
    model: str
    current: bool = True
    fast: bool = False
    local: bool = False
    display_label: str | None = None
    description: str | None = None


def _builtin_entry(
    alias: str,
    *,
    current: bool = True,
    fast: bool = False,
    display_label: str | None = None,
    description: str | None = None,
) -> CatalogModelEntry:
    """Create picker metadata for a canonical built-in alias."""
    return CatalogModelEntry(
        alias=alias,
        model=BUILTIN_MODEL_ALIASES[alias],
        current=current,
        fast=fast,
        display_label=display_label,
        description=description,
    )


def _google_vertex_entry(
    alias: str,
    label: str,
    *,
    fast: bool = False,
) -> CatalogModelEntry:
    return _builtin_entry(
        f"{Provider.GOOGLE_VERTEX.config_name}.{alias}",
        display_label=f"{label} · Vertex",
        description=(
            "Requires verified enterprise access on Google Cloud."
            if alias in {"neon", "helium"}
            else None
        ),
        fast=fast,
    )


class ModelSelectionCatalog:
    """Catalog of current/listed and fast model preset tokens."""

    CATALOG_ENTRIES_BY_PROVIDER: ClassVar[dict[Provider, tuple[CatalogModelEntry, ...]]] = {
        Provider.RESPONSES: (
            _builtin_entry(
                "gpt-6.3-astra",
                description="Optional Persistent beta: 24h deadline, metered OpenAI API usage.",
            ),
            _builtin_entry("gpt-6.2-sol"),
            _builtin_entry("gpt-6.2-astra", current=False),
            _builtin_entry("gpt-6-astra", current=False),
            _builtin_entry("gpt-6.1-sol", current=False),
            _builtin_entry("gpt-6.1-terra", fast=True),
            _builtin_entry("gpt-6-sol", current=False),
            _builtin_entry("gpt-6-luna", fast=True),
            _builtin_entry("gpt-5.6-sol"),
            _builtin_entry("gpt-5.6-terra", fast=True),
            _builtin_entry("gpt-5.6-luna", fast=True),
            _builtin_entry("chat-latest"),
            _builtin_entry("gpt-5.5", current=False),
            _builtin_entry("gpt-5.4", current=False),
            _builtin_entry("gpt-5.4-mini", fast=True),
            _builtin_entry("gpt-5.4-nano", fast=True),
            _builtin_entry("gpt-5.3-codex", current=False),
            _builtin_entry("gpt-5.2", current=False),
        ),
        Provider.OPENAI: (
            CatalogModelEntry(
                alias="openai.gpt-6.3-astra",
                model="openai.gpt-6.3-astra",
                display_label="GPT-6.3-Astra",
            ),
            _builtin_entry("gpt-4.1"),
            _builtin_entry("gpt-4o"),
            _builtin_entry("gpt-4.1-mini", fast=True),
            _builtin_entry("gpt-4.1-nano", current=False, fast=True),
        ),
        Provider.ANTHROPIC: (
            _builtin_entry("fable"),
            _builtin_entry("opus"),
            _builtin_entry("sonnet"),
            _builtin_entry("haiku", fast=True),
            _builtin_entry("opus48"),
            _builtin_entry("opus46"),
            _builtin_entry("haiku45", fast=True),
        ),
        Provider.ANTHROPIC_VERTEX: (
            _builtin_entry("anthropic-vertex.sonnet", display_label="Claude Sonnet 5.6 · Vertex"),
            _builtin_entry("anthropic-vertex.opus", display_label="Claude Opus 5.6 · Vertex"),
            _builtin_entry(
                "anthropic-vertex.haiku",
                display_label="Claude Haiku 5.5 · Vertex",
                fast=True,
            ),
            _builtin_entry("anthropic-vertex.fable", display_label="Claude Fable 5.2 · Vertex"),
        ),
        Provider.GOOGLE: (
            CatalogModelEntry(
                alias="carbon",
                display_label="Gemini 4 Carbon",
                model="google.gemini-4-carbon",
                description="Most capable Gemini 4 reasoning for demanding coding and science.",
            ),
            CatalogModelEntry(
                alias="neon",
                display_label="Gemini 4 Neon",
                model="google.gemini-4-neon",
                description="Frontier intelligence with fast end-to-end coding and agentic work.",
            ),
            CatalogModelEntry(
                alias="helium",
                display_label="Gemini Helium",
                model="google.gemini-helium",
                fast=True,
                description="Fast model for everyday coding and parallel agents.",
            ),
            CatalogModelEntry(
                alias="argon",
                display_label="Gemini 4 Argon",
                model="google.gemini-4-argon",
                description="Efficient frontier reasoning for complex coding and agents.",
            ),
            CatalogModelEntry(
                alias="gemini38flash",
                display_label="Gemini 3.8 Flash",
                model="google.gemini-3.8-flash",
                fast=True,
                description=(
                    "GA coding and agent model. Through Dec 31, 2026, Standard is "
                    "$0.75/M input and $3.75/M output; Flex is $0.375/M input and "
                    "$1.875/M output."
                ),
            ),
            CatalogModelEntry(
                alias="gemini35flash",
                display_label="Gemini 3.5 Flash",
                model="google.gemini-3.5-flash",
                fast=True,
            ),
            CatalogModelEntry(
                alias="gemini3.1",
                display_label="Gemini 3.1 Pro",
                model="google.gemini-3.1-pro-preview",
            ),
            CatalogModelEntry(
                alias="gemini3.1flashlite",
                display_label="Gemini 3.1 Flash Lite",
                model="google.gemini-3.1-flash-lite-preview",
                current=False,
                fast=True,
            ),
            CatalogModelEntry(
                alias="gemini3flash",
                display_label="Gemini 3 Flash",
                model="google.gemini-3-flash-preview",
            ),
        ),
        Provider.GOOGLE_VERTEX: (
            _google_vertex_entry("neon", "Gemini 4 Neon"),
            _google_vertex_entry("hydrogen", "Gemini 4 Hydrogen", fast=True),
            _google_vertex_entry("carbon", "Gemini 4 Carbon"),
            _google_vertex_entry("helium", "Gemini Helium", fast=True),
            _google_vertex_entry("argon", "Gemini 4 Argon"),
            _google_vertex_entry("gemini38flash", "Gemini 3.8 Flash", fast=True),
            _google_vertex_entry("gemini35flash", "Gemini 3.5 Flash", fast=True),
            _google_vertex_entry("gemini3.1", "Gemini 3.1 Pro"),
            _google_vertex_entry("gemini3.1flashlite", "Gemini 3.1 Flash Lite", fast=True),
            _google_vertex_entry("gemini3flash", "Gemini 3 Flash"),
        ),
        Provider.COPILOT: tuple(
            CatalogModelEntry(
                alias=spec.model_id,
                model=f"copilot.{spec.model_id}",
                current=spec.model_id not in {"gemini-4-argon", "grok-4.6"},
            )
            for spec in COPILOT_PICKER_MODELS
        ),
        Provider.XAI: (
            _builtin_entry("Grok 4.7"),
            _builtin_entry("Grok 4.7 (X Search)"),
            _builtin_entry("Grok 4.7 Fast (OAuth)"),
            _builtin_entry("Grok 4.7 Fast (X Search, OAuth)"),
            _builtin_entry("Grok 4.6"),
            _builtin_entry("Grok 4.6 (X Search)"),
            _builtin_entry("Grok 4.5"),
            _builtin_entry("Grok 4.5 (X Search)"),
            _builtin_entry("Grok 4.3"),
        ),
        Provider.META_AI: (
            _builtin_entry("Muse Spark 1.3"),
            _builtin_entry("Muse Spark 1.3 (Contributor)", current=False),
            _builtin_entry("Muse Spark 1.1"),
        ),
        Provider.DEEPSEEK: (
            _builtin_entry(
                "DeepSeek V4.1 Flash",
                display_label="DeepSeek V4.1 Flash",
                fast=True,
            ),
            _builtin_entry(
                "DeepSeek V4 Pro",
                display_label="DeepSeek V4 Pro",
            ),
        ),
        Provider.ZAI: (
            _builtin_entry("zaiglm53", display_label="GLM 5.3"),
            _builtin_entry("zaiglm53flash", display_label="GLM 5.3 Flash", fast=True),
            _builtin_entry("zaiglm52", display_label="GLM 5.2"),
        ),
        Provider.MOONSHOT: (
            _builtin_entry("kimik31", display_label="Kimi K3.1 Pro"),
            _builtin_entry("kimik3", display_label="Kimi K3", current=False),
        ),
        Provider.OPENROUTER: (),
        Provider.ALIYUN: (
            _builtin_entry("qwen3.8-flash", display_label="Qwen 3.8 Flash", fast=True),
            _builtin_entry("qwen-turbo", current=False, fast=True),
            _builtin_entry("qwen3-max", current=False),
        ),
        Provider.HUGGINGFACE: (
            _builtin_entry(
                "deepseek-hf",
                display_label="DeepSeek V4.1 Flash (fireworks-ai)",
                description="1214 checkpoint",
            ),
            _builtin_entry(
                "deepseek-hf-coreweave",
                display_label="DeepSeek V4.1 Flash (coreweave)",
                description="1214 checkpoint",
            ),
            _builtin_entry(
                "GLM 5.4 (primeintellect)",
                display_label="GLM 5.4 (primeintellect)",
            ),
            _builtin_entry(
                "GLM 5.4 (modal)",
                display_label="GLM 5.4 (modal)",
            ),
            _builtin_entry(
                "ergo",
                display_label="Amazon Ergo (amazon-bedrock)",
                description="text-only HF route",
            ),
            _builtin_entry(
                "hy4",
                display_label="Hy4 (deepinfra)",
            ),
            _builtin_entry(
                "hy4.1-flash",
                display_label="Hy4.1 Flash (deepinfra)",
                fast=True,
            ),
            _builtin_entry(
                "beam",
                display_label="Beam 1.0 (reflection)",
                description="text-only HF route via OpenRouter",
            ),
            _builtin_entry(
                "glimmer",
                display_label="Muse Glimmer 30B (deepinfra)",
            ),
            _builtin_entry(
                "inkling",
                display_label="Inkling 2 Small (deepinfra)",
            ),
            _builtin_entry(
                "Kimi K3.1 Pro (fireworks-ai)",
                display_label="Kimi K3.1 Pro (fireworks-ai)",
                description="image-only HF route",
            ),
            _builtin_entry(
                "Kimi K3 (fireworks-ai)",
                display_label="Kimi K3 (fireworks-ai)",
                description="image-only HF route",
                current=False,
            ),
            _builtin_entry(
                "GLM 5.3 (deepinfra)",
                display_label="GLM 5.3 (deepinfra)",
            ),
            _builtin_entry(
                "GLM 5.3 Flash (deepinfra)",
                display_label="GLM 5.3 Flash (deepinfra)",
                fast=True,
            ),
            _builtin_entry(
                "kimi26",
                display_label="Kimi 2.6",
                description="thinking mode",
            ),
            _builtin_entry(
                "kimi26instant",
                display_label="Kimi 2.6 (instant)",
                description="instant mode",
                fast=True,
            ),
            _builtin_entry(
                "qwen38",
                display_label="Qwen 3.8 2.4T-A95B (fireworks-ai)",
            ),
            _builtin_entry(
                "qwen38-27b",
                display_label="Qwen 3.8 27B (deepinfra)",
                fast=True,
            ),
            _builtin_entry(
                "qwen35",
                display_label="Qwen 3.5-397B-A17B",
            ),
            _builtin_entry(
                "qwen35instruct",
                display_label="Qwen 3.5-397B-A17B (instruct)",
            ),
            _builtin_entry(
                "qwen36",
                display_label="Qwen 3.6 35B-A3B",
            ),
            _builtin_entry(
                "qwen36instruct",
                display_label="Qwen 3.6 35B-A3B (instruct)",
            ),
            # _builtin_entry("kimi25", display_label="Kimi 2.5", fast=True, current=False),
            # _builtin_entry("kimi25instant", display_label="Kimi 2.5 (instant)", fast=True, current=False),
            # _builtin_entry("glm5", current=False),
            _builtin_entry("gpt-oss", fast=True),
            _builtin_entry("gpt-oss-20b"),
            #            CatalogModelEntry(alias="deepseek31", model="hf.deepseek-ai/DeepSeek-V3.1"),
        ),
        Provider.CODEX_RESPONSES: (
            _builtin_entry("astra", display_label="GPT-6.3-Astra"),
            _builtin_entry(
                "persistent",
                display_label="GPT-6.3-Astra (Persistent)",
                description="Rolling 24-hour budget for sustained work. Can use more tokens.",
            ),
            _builtin_entry("sol", display_label="GPT-6.2-Sol"),
            _builtin_entry("astra62", display_label="GPT-6.2-Astra", current=False),
            _builtin_entry("astra6", display_label="GPT-6-Astra", current=False),
            _builtin_entry("sol61", display_label="GPT-6.1-Sol", current=False),
            _builtin_entry("terra", display_label="GPT-6.1-Terra", fast=True),
            _builtin_entry("sol6", display_label="GPT-6-Sol", current=False),
            _builtin_entry("luna", display_label="GPT-6-Luna", fast=True),
            _builtin_entry("sol56", current=False),
            _builtin_entry("terra56", current=False),
            _builtin_entry("luna56", current=False),
            _builtin_entry("codexplan"),
            _builtin_entry("codexplan55", current=False),
            _builtin_entry("codexplan54", current=False),
            _builtin_entry("codexplan53", current=False),
            _builtin_entry("codexspark", current=False, fast=True),
            CatalogModelEntry(
                alias="gpt-5.4-mini",
                model="codexresponses.gpt-5.4-mini?reasoning=medium",
                fast=True,
                current=False,
            ),
        ),
        Provider.GROQ: (
            _builtin_entry("groq-gpt-oss", display_label="GPT-OSS 120B", fast=True),
            _builtin_entry("qwen3.6-27b", fast=True),
            _builtin_entry("qwen3-32b", current=False, fast=True),
        ),
        Provider.FAST_AGENT: (
            _builtin_entry("passthrough"),
            _builtin_entry("playback"),
        ),
    }

    @staticmethod
    def _resolve_overlay_registry(
        overlay_registry: ModelOverlayRegistry | None = None,
        *,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> ModelOverlayRegistry:
        if overlay_registry is not None:
            return overlay_registry
        return load_model_overlay_registry(start_path=start_path, home=home)

    @classmethod
    def _entries_by_provider(
        cls,
        overlay_registry: ModelOverlayRegistry | None = None,
        *,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> dict[Provider, tuple[CatalogModelEntry, ...]]:
        provider_map = {
            provider: list(entries) for provider, entries in cls.CATALOG_ENTRIES_BY_PROVIDER.items()
        }
        overlay_registry = cls._resolve_overlay_registry(
            overlay_registry,
            start_path=start_path,
            home=home,
        )
        overlay_entries_by_provider: dict[Provider, list[CatalogModelEntry]] = {}
        overlay_aliases_by_provider: dict[Provider, set[str]] = {}

        for overlay in overlay_registry.overlays:
            overlay_aliases_by_provider.setdefault(overlay.provider, set()).add(overlay.name)
            overlay_entries_by_provider.setdefault(overlay.provider, []).append(
                CatalogModelEntry(
                    alias=overlay.name,
                    model=overlay.compiled_model_spec,
                    current=overlay.current,
                    fast=overlay.fast,
                    local=True,
                    display_label=overlay.display_label,
                    description=overlay.description,
                )
            )

        merged: dict[Provider, tuple[CatalogModelEntry, ...]] = {}
        ordered_providers = list(provider_map.keys())
        ordered_providers.extend(
            provider for provider in overlay_entries_by_provider if provider not in provider_map
        )

        for provider in ordered_providers:
            overlay_entries = overlay_entries_by_provider.get(provider, [])
            overlay_aliases = overlay_aliases_by_provider.get(provider, set())
            static_entries = [
                entry
                for entry in provider_map.get(provider, [])
                if entry.alias not in overlay_aliases
            ]
            merged[provider] = (*overlay_entries, *static_entries)
        return merged

    @classmethod
    def list_entries(
        cls,
        provider: Provider | None = None,
        *,
        current: bool | None = None,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[CatalogModelEntry]:
        """Return catalog entries, optionally filtered by provider and current flag."""
        provider_map = cls._entries_by_provider(
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )
        if provider is not None:
            entries = list(provider_map.get(provider, ()))
            if current is None:
                return entries
            return [entry for entry in entries if entry.current is current]

        entries: list[CatalogModelEntry] = []
        for provider_entries in provider_map.values():
            entries.extend(provider_entries)
        if current is None:
            return entries
        return [entry for entry in entries if entry.current is current]

    @classmethod
    def list_current_entries(
        cls,
        provider: Provider | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[CatalogModelEntry]:
        """Return current entries for one provider, or all providers."""
        return cls.list_entries(
            provider=provider,
            current=True,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )

    @classmethod
    def list_non_current_entries(
        cls,
        provider: Provider | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[CatalogModelEntry]:
        """Return listed but non-current entries for one provider, or all providers."""
        return cls.list_entries(
            provider=provider,
            current=False,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )

    @classmethod
    def list_current_models(
        cls,
        provider: Provider | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[str]:
        """Return current models for one provider, or all providers."""
        entries = cls.list_current_entries(
            provider,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )
        return unique_preserve_order(entry.model for entry in entries)

    @classmethod
    def list_current_aliases(
        cls,
        provider: Provider | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[str]:
        """Return current aliases for one provider, or all providers."""
        entries = cls.list_current_entries(
            provider,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )
        return unique_preserve_order(entry.alias for entry in entries)

    @classmethod
    def list_non_current_aliases(
        cls,
        provider: Provider | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[str]:
        """Return listed aliases that are intentionally not current."""
        entries = cls.list_non_current_entries(
            provider,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )
        return unique_preserve_order(entry.alias for entry in entries)

    @classmethod
    def list_fast_models(
        cls,
        provider: Provider | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[str]:
        """Return explicit fast models from current catalog entries."""
        entries = cls.list_current_entries(
            provider,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )
        return unique_preserve_order(entry.model for entry in entries if entry.fast)

    @classmethod
    def list_all_models(
        cls,
        provider: Provider | None = None,
        config: Any | None = None,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[str]:
        """Return all known models, optionally constrained to one provider."""
        config_payload = cls._as_mapping(config)
        if provider is None:
            return ModelDatabase.list_models()

        static_models = cls._list_static_models_for_provider(
            provider,
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        )
        discovered = ProviderModelCatalogRegistry.discover(provider, config_payload)
        if not discovered.all_models:
            return static_models

        return unique_preserve_order([*static_models, *discovered.all_models])

    @classmethod
    def is_fast_model(cls, model: str) -> bool:
        """Return True when the provided model spec belongs to the fast catalog."""
        return ModelDatabase.is_fast_model(model)

    @classmethod
    def configured_providers(
        cls,
        config: Any | None = None,
        *,
        defer_adc: bool = False,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[Provider]:
        """Detect providers with configured credentials via config and environment."""
        config_payload = cls._as_mapping(config)

        providers: list[Provider] = []
        for provider in cls._entries_by_provider(
            overlay_registry=overlay_registry,
            start_path=start_path,
            home=home,
        ):
            provider_name = provider.config_name

            if provider in {Provider.ANTHROPIC_VERTEX, Provider.GOOGLE_VERTEX}:
                if defer_adc:
                    continue
                if provider is Provider.ANTHROPIC_VERTEX:
                    from fast_agent.llm.provider.anthropic.vertex_config import (
                        anthropic_vertex_ready,
                    )

                    ready, _ = anthropic_vertex_ready(config_payload)
                else:
                    from fast_agent.llm.provider.google.vertex_config import google_vertex_ready

                    ready, _ = google_vertex_ready(config_payload)
                if ready:
                    providers.append(provider)
                continue

            # Legacy google.* routing can run without an API key.
            if provider == Provider.GOOGLE and google_vertex_legacy_enabled(config_payload):
                providers.append(provider)
                continue

            config_key = ProviderKeyManager.get_config_file_key(provider_name, config_payload)
            env_key = ProviderKeyManager.get_env_var(provider_name)
            if config_key or env_key:
                providers.append(provider)
                continue

            # A named profile is an explicit selection. An incidental cached
            # Hub login still shouldn't make HF a default recommendation.
            if provider is Provider.HUGGINGFACE and get_huggingface_profile():
                if get_huggingface_hub_token():
                    providers.append(provider)
                continue

            # Keep OAuth fallback narrow: generic/ollama isn't a configured key.
            if provider in {Provider.CODEX_RESPONSES, Provider.XAI}:
                if ProviderKeyManager._provider_specific_fallback_key(provider_name):
                    providers.append(provider)

        return providers

    @staticmethod
    def _as_mapping(config: Any | None) -> dict[str, Any]:
        if config is None:
            return {}
        if isinstance(config, BaseModel):
            dumped = config.model_dump()
            if isinstance(dumped, dict):
                return dumped
            return {}
        if isinstance(config, dict):
            return config
        return {}

    @staticmethod
    def _list_static_models_for_provider(
        provider: Provider,
        *,
        overlay_registry: ModelOverlayRegistry | None = None,
        start_path: Path | None = None,
        home: str | Path | None = None,
    ) -> list[str]:
        overlay_models = [
            overlay.compiled_model_spec
            for overlay in ModelSelectionCatalog._resolve_overlay_registry(
                overlay_registry,
                start_path=start_path,
                home=home,
            ).entries_for_provider(provider)
        ]
        static_models = ModelSelectionCatalog.static_model_ids(provider)
        if provider in {Provider.ANTHROPIC_VERTEX, Provider.GOOGLE_VERTEX}:
            static_models = [f"{provider.config_name}.{model}" for model in static_models]
        return unique_preserve_order([*overlay_models, *static_models])

    @staticmethod
    def static_model_ids(provider: Provider) -> list[str]:
        """Unqualified IDs for the CLI and picker, without overlays or discovery."""
        if provider is Provider.ANTHROPIC_VERTEX:
            # Direct API snapshots aren't Google publisher IDs.
            return list(ANTHROPIC_VERTEX_MODEL_IDS.values())
        base_provider = Provider.GOOGLE if provider is Provider.GOOGLE_VERTEX else provider
        return [
            model
            for model in ModelDatabase.list_models()
            if ModelDatabase.get_default_provider(model) == base_provider
        ]

"""Toolkit-neutral state controller for the interactive model picker.

This module intentionally has zero Textual, prompt_toolkit, or ``ui.live`` imports so
both the live bottom-sheet picker and the classic TUI picker can share one state model.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode

from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.model_overlays import is_ephemeral_model_overlay
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.model_picker_common import (
    GENERIC_CUSTOM_MODEL_SENTINEL,
    LLAMACPP_IMPORT_SENTINEL,
    LLAMACPP_PROVIDER_KEY,
    REFER_TO_DOCS_PROVIDERS,
    ModelAvailability,
    ModelCapabilities,
    ModelOption,
    ModelPickerSnapshot,
    ModelSource,
    ProviderActivation,
    ProviderCredentialSummary,
    ProviderOption,
    build_snapshot,
    find_provider,
    has_explicit_provider_prefix,
    infer_initial_picker_provider,
    model_capabilities,
    model_identity,
    model_options_for_option,
    model_options_for_provider,
    provider_activation_action,
    snapshot_with_saved_model,
)
from fast_agent.utils.text import strip_to_none

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime
    from pathlib import Path

    from fast_agent.llm.model_overlays import LoadedModelOverlay
    from fast_agent.llm.resolved_model import ResolvedModelSpec

RECENT_TAB_KEY = "recent"
READY_TAB_KEY = "ready"
NOT_READY_TAB_KEY = "not-ready"
_STATUS_TAB_KEYS = (READY_TAB_KEY, NOT_READY_TAB_KEY)
OVERLAYS_TAB_KEY = "overlays"

# A route includes its provider/profile or overlay alias, but not last-used tuning.
type _PickerRoute = tuple[str, str, str | None]
LOCAL_TAB_KEY = "local"

LOCAL_PROVIDER_KEYS: frozenset[str] = frozenset(
    {
        LLAMACPP_PROVIDER_KEY,
        Provider.GENERIC.config_name,
    }
)

PROVIDER_DISPLAY_NAME_OVERRIDES: dict[str, str] = {
    "responses": "OpenAI",
    "openai": "OpenAI (Legacy)",
    "codexresponses": "Codex (Plan)",
    "generic": "Generic (ollama)",
    "fast-agent": "fast-agent",
    LLAMACPP_PROVIDER_KEY: "llama.cpp",
}

AVAILABILITY_GLYPHS: dict[ModelAvailability, str] = {
    "active": "●",
    "attention": "○",
    "inactive": "✗",
}


@dataclass(frozen=True, slots=True)
class StartupSession:
    """An exact resume target, separate from a new session's model choice."""

    session_id: str
    title: str
    last_activity: datetime
    model_spec: str | None


@dataclass(frozen=True, slots=True)
class ModelPickerResult:
    """Outcome produced when a user confirms a row in the model picker."""

    provider: str
    provider_available: bool
    selected_model: str | None
    resolved_model: str | None
    source: ModelSource
    refer_to_docs: bool
    activation_action: ProviderActivation | None = None


@dataclass(frozen=True, slots=True)
class ProviderAvailability:
    """Human-readable availability state for a provider option."""

    label: str
    style: ModelAvailability
    available: bool


@dataclass(frozen=True, slots=True)
class LocalLlamaCppModel:
    """Lightweight description of a discovered local llama.cpp model."""

    model_id: str
    spec: str
    status: str | None = None
    runtime_context_window: int | None = None
    training_context_window: int | None = None
    server_url: str | None = None
    router_mode: bool = False
    configured_context_window: int | None = None

    @property
    def effective_context_window(self) -> int | None:
        return (
            self.runtime_context_window
            or self.configured_context_window
            or self.training_context_window
        )


@dataclass(frozen=True, slots=True)
class ModelPickerTab:
    """One selectable tab in the model picker tab strip."""

    key: str
    label: str
    availability: ModelAvailability
    glyph: str
    provider_option: ProviderOption | None = None
    synthetic: bool = False


@dataclass(frozen=True, slots=True)
class ModelPickerRow:
    """One selectable model row inside the picker list."""

    option: ModelOption
    provider_key: str
    provider_label: str
    provider_available: bool
    availability: ModelAvailability
    glyph: str
    description: str = ""
    is_overlay: bool = False
    is_current: bool = False
    is_default: bool = False
    is_recent: bool = False
    refer_to_docs: bool = False
    credential_label: str | None = None
    disabled_reason: str | None = None
    llamacpp_model: LocalLlamaCppModel | None = None
    credential_pending: bool = False
    recent_spec: str | None = None
    inherited_provider: Provider | None = None
    entered_spec: str | None = None

    @property
    def temporary(self) -> bool:
        return self.is_overlay and is_ephemeral_model_overlay(self.option.preset_token or "")

    @property
    def selection_key(self) -> tuple[str, str | None, str | None]:
        return self.option.spec, self.option.preset_token, self.entered_spec

    @property
    def selected_value(self) -> str:
        if self.entered_spec:
            return self.entered_spec
        if self.recent_spec is not None:
            return self.recent_spec
        if self.is_overlay and self.option.preset_token is not None:
            return self.option.preset_token
        return self.option.spec


@dataclass(frozen=True, slots=True)
class CustomSpecValidation:
    """Validation result for a user-typed custom model specification."""

    spec: str
    valid: bool
    provider_label: str | None = None
    error: str | None = None
    suggested_provider: str | None = None
    resolved: ResolvedModelSpec | None = None


def availability_glyph(availability: ModelAvailability) -> str:
    """Return the ANSI-16 status glyph for ``availability``."""
    return AVAILABILITY_GLYPHS[availability]


def provider_display_name(option: ProviderOption) -> str:
    """Return the human-readable display name for ``option``."""
    if option.display_name is not None:
        return option.display_name
    key = option.option_key
    if key in PROVIDER_DISPLAY_NAME_OVERRIDES:
        return PROVIDER_DISPLAY_NAME_OVERRIDES[key]
    if option.provider is not None:
        return option.provider.display_name
    return key


def is_generic_custom_model(
    provider: ProviderOption | str,
    selected_model: ModelOption | str,
) -> bool:
    """Return True when the selection is the generic custom-model sentinel."""
    provider_key = provider.option_key if isinstance(provider, ProviderOption) else provider
    spec = selected_model.spec if isinstance(selected_model, ModelOption) else selected_model
    return provider_key == Provider.GENERIC.config_name and spec == GENERIC_CUSTOM_MODEL_SENTINEL


def is_llamacpp_import_model(
    provider: ProviderOption | str,
    selected_model: ModelOption | str,
) -> bool:
    """Return True when the selection is the llama.cpp discovery/import sentinel."""
    provider_key = provider.option_key if isinstance(provider, ProviderOption) else provider
    spec = selected_model.spec if isinstance(selected_model, ModelOption) else selected_model
    return provider_key == LLAMACPP_PROVIDER_KEY and spec == LLAMACPP_IMPORT_SENTINEL


def provider_availability(
    snapshot: ModelPickerSnapshot,
    option: ProviderOption,
) -> ProviderAvailability:
    """Compute availability label and style for ``option``."""
    if option.overlay_group:
        if option.curated_entries:
            return ProviderAvailability(label="overlays", style="active", available=True)
        return ProviderAvailability(label="no overlays", style="inactive", available=False)

    if option.option_key == LLAMACPP_PROVIDER_KEY:
        return ProviderAvailability(label="discover", style="attention", available=True)

    if option.provider is not None:
        activation = provider_activation_action(snapshot, option.provider)
        if activation is not None:
            return ProviderAvailability(
                label="sign in on select",
                style="attention",
                available=False,
            )

    if option.active:
        label = option.credential_label or "ready"
        return ProviderAvailability(label=label, style="active", available=True)

    return ProviderAvailability(
        label=option.disabled_reason or "not configured",
        style="inactive",
        available=False,
    )


def format_context_window(tokens: int | None) -> str:
    """Format a token count compactly (e.g. ``200k``, ``1M``)."""
    if tokens is None or tokens <= 0:
        return ""
    if tokens >= 1_000_000 and tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 1_000:
        return f"{tokens // 1_000}k"
    return str(tokens)


def format_reasoning_gauge(values: Sequence[str], default_value: str) -> str:
    """Render a compact diamond gauge for reasoning levels (e.g. ``◆◆◆◇``)."""
    if not values:
        return ""
    total = min(len(values), 5)
    norm_default = default_value.strip().casefold()
    filled = 1
    for idx, val in enumerate(values[:total]):
        if val.strip().casefold() == norm_default:
            filled = idx + 1
            break
    return ("◆" * filled) + ("◇" * (total - filled))


def validate_custom_model_spec(raw_spec: str) -> CustomSpecValidation:
    """Validate a custom model specification via ``ModelFactory.resolve_model_spec``."""
    spec = raw_spec.strip()
    if not spec:
        return CustomSpecValidation(spec="", valid=False, error="empty model spec")

    from fast_agent.llm.model_factory import ModelFactory

    try:
        resolved = ModelFactory.resolve_model_spec(spec)
        return CustomSpecValidation(
            spec=spec,
            valid=True,
            provider_label=resolved.provider.config_name,
            resolved=resolved,
        )
    except Exception as exc:
        err = str(exc).strip() or "invalid model spec"
        suggested: str | None = None
        prefix = spec.split(".", 1)[0].split("/", 1)[0].strip().casefold()
        if prefix:
            known = [p.config_name for p in Provider]
            matches = difflib.get_close_matches(prefix, known, n=1, cutoff=0.6)
            if matches and matches[0] != prefix:
                suggested = matches[0]
        return CustomSpecValidation(
            spec=spec,
            valid=False,
            error=err,
            suggested_provider=suggested,
        )


def _normalize_terms(text: str) -> list[str]:
    cleaned = (
        text.casefold().replace("_", " ").replace("-", " ").replace("/", " ").replace(".", " ")
    )
    return [tok for tok in cleaned.split() if tok]


def _build_row_haystack(row: ModelPickerRow) -> tuple[str, tuple[str, ...]]:
    fields = (
        row.option.label.casefold(),
        row.option.spec.casefold(),
        (row.option.preset_token or "").casefold(),
        (row.recent_spec or "").casefold(),
        row.provider_key.casefold(),
        row.provider_label.casefold(),
        row.description.casefold(),
    )
    joined = " ".join(f for f in fields if f)
    words = tuple(_normalize_terms(joined))
    return joined, words


def _haystack_matches(
    haystack: tuple[str, tuple[str, ...]],
    needle: str,
    terms: tuple[str, ...],
) -> bool:
    joined, words = haystack
    if needle in joined:
        return True
    if not terms:
        return True
    for term in terms:
        if term in joined:
            continue
        if not any(w.startswith(term) or term in w for w in words):
            return False
    return True


def _row_matches_query(row: ModelPickerRow, query: str) -> bool:
    needle = query.strip().casefold()
    if not needle:
        return True
    terms = tuple(t for t in needle.split() if t)
    return _haystack_matches(_build_row_haystack(row), needle, terms)


def _plan_first(row: ModelPickerRow) -> bool:
    return row.provider_key != Provider.CODEX_RESPONSES.config_name


def _row_availability(
    option: ModelOption,
    *,
    provider_avail: ProviderAvailability,
) -> ModelAvailability:
    if option.activation_action is not None:
        return "attention"
    return provider_avail.style


class ModelPickerController:
    """Toolkit-neutral state machine for interactive model selection.

    Manages provider tabs (plus optional ``recent``, ``overlays``, and ``local`` tabs),
    ``curated`` vs ``all`` catalog toggling, multi-term filtering with automatic
    cross-provider widening, cursor navigation, capability caching, and non-blocking
    Copilot auth status updates.
    """

    def __init__(
        self,
        snapshot: ModelPickerSnapshot,
        *,
        config_path: Path | None = None,
        start_path: Path | None = None,
        initial_provider: str | None = None,
        initial_model_spec: str | None = None,
        default_model: str | None = None,
        recent_models: Sequence[str] = (),
        source: ModelSource = "curated",
        unified: bool = False,
    ) -> None:
        if not snapshot.providers:
            raise ValueError("No providers found in model catalog.")

        self.snapshot = snapshot
        self._unified = unified
        self._overlay_names = (
            {
                entry.alias
                for option in snapshot.providers
                if option.overlay_group
                for entry in option.curated_entries
            }
            if unified
            else set()
        )
        self._direct_specs: dict[str, tuple[_PickerRoute, str] | None] = {}
        self._config_path = config_path
        self._start_path = start_path
        self._source: ModelSource = source
        self._query: str = ""
        self._filter_before_exact: str | None = None
        self.query_error = ""
        self.provider_suggestion: str | None = None
        self._widened_all_providers: bool = False
        self._initial_model_spec = strip_to_none(initial_model_spec)
        self._default_model = strip_to_none(default_model)
        if unified and initial_provider and self._initial_model_spec:
            # A chat may expose just its wire ID. Resolving that ID as a preset
            # can silently select a different (potentially metered) provider.
            current = self._initial_model_spec
            base = current.partition("?")[0]
            if (
                initial_provider in {p.config_name for p in Provider}
                and base not in self._overlay_names
                and not has_explicit_provider_prefix(base)
            ):
                parsed = self._unified_spec(current)
                if parsed is None or parsed[0][0] != initial_provider:
                    self._initial_model_spec = f"{initial_provider}.{current}"
                    if self._default_model == current:
                        self._default_model = self._initial_model_spec
        self._identity_cache: dict[str, tuple[Provider, str] | None] = {}
        self._initial_model_identity: tuple[Provider, str] | None = (
            self._get_model_identity(self._initial_model_spec)
            if self._initial_model_spec is not None and not unified
            else None
        )
        self._default_model_identity: tuple[Provider, str] | None = (
            self._get_model_identity(self._default_model)
            if self._default_model is not None and not unified
            else None
        )
        self._recent_models: tuple[str, ...] = tuple(
            dict.fromkeys(s for raw in recent_models if (s := strip_to_none(raw)) is not None)
        )
        self._llamacpp_models: tuple[LocalLlamaCppModel, ...] = ()
        self._capabilities_cache: dict[str, ModelCapabilities | None] = {}
        # Activation actions change as credential probes complete. They aren't
        # part of a model's identity or its last-used query options.
        self._selection_specs: dict[tuple[str, str | None, str | None], str] = {}

        # Precomputed row, haystack, and filtered-view caches for O(1) frame().
        self._tab_rows_cache: dict[tuple[str, ModelSource], tuple[ModelPickerRow, ...]] = {}
        self._all_rows_cache: dict[ModelSource, tuple[ModelPickerRow, ...]] = {}
        self._status_rows_cache: dict[
            ModelSource, tuple[tuple[ModelPickerRow, ...], tuple[ModelPickerRow, ...]]
        ] = {}
        self._row_haystacks: dict[int, tuple[str, tuple[str, ...]]] = {}
        self._visible_cache_key: tuple[str, ModelSource, str] | None = None
        self._visible_cache_rows: tuple[ModelPickerRow, ...] = ()
        self._visible_cache_widened: bool = False

        self._tabs: tuple[ModelPickerTab, ...] = ()
        self._active_tab_index: int = 0
        self._cursor: int = 0
        self._pinned_model: tuple[str, str] | None = None

        if unified:
            self._rebuild_tabs()
            self._select_unified_initial_model(initial_provider)
        else:
            self._rebuild_tabs(
                preferred_tab_key=self._resolve_initial_tab_key(
                    initial_provider=initial_provider,
                    initial_model_spec=self._initial_model_spec,
                )
            )
            self._select_initial_model_cursor()

    @classmethod
    def from_config(
        cls,
        *,
        config_path: str | Path | None = None,
        config_payload: dict[str, Any] | None = None,
        start_path: Path | None = None,
        initial_provider: str | None = None,
        initial_model_spec: str | None = None,
        default_model: str | None = None,
        recent_models: Sequence[str] = (),
        copilot_authenticated: bool = False,
        defer_oauth: bool = False,
        source: ModelSource = "curated",
        unified: bool = False,
    ) -> ModelPickerController:
        """Build a snapshot from config and return an initialized controller."""
        from pathlib import Path as _Path

        resolved_path = _Path(config_path) if isinstance(config_path, str) else config_path
        snapshot = build_snapshot(
            resolved_path,
            config_payload=config_payload,
            start_path=start_path,
            copilot_authenticated=copilot_authenticated,
            defer_oauth=defer_oauth,
        )
        return cls(
            snapshot,
            config_path=resolved_path,
            start_path=start_path,
            initial_provider=initial_provider,
            initial_model_spec=initial_model_spec,
            default_model=default_model,
            recent_models=recent_models,
            source=source,
            unified=unified,
        )

    @property
    def config_path(self) -> Path | None:
        return self._config_path

    @property
    def start_path(self) -> Path | None:
        return self._start_path

    @property
    def unified(self) -> bool:
        return self._unified

    @property
    def source(self) -> ModelSource:
        return self._source

    @property
    def query(self) -> str:
        return self._query

    @property
    def widened_all_providers(self) -> bool:
        return self._widened_all_providers

    @property
    def tabs(self) -> tuple[ModelPickerTab, ...]:
        return self._tabs

    @property
    def active_tab_index(self) -> int:
        return self._active_tab_index

    @property
    def active_tab(self) -> ModelPickerTab:
        return self._tabs[self._active_tab_index]

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def current_model_spec(self) -> str | None:
        return self._initial_model_spec

    @property
    def default_model_spec(self) -> str | None:
        return self._default_model

    @property
    def llamacpp_models(self) -> tuple[LocalLlamaCppModel, ...]:
        return self._llamacpp_models

    def toggle_catalog_source(self) -> ModelSource:
        """Toggle between ``curated`` and ``all`` catalog modes."""
        selected = self.selected_row()
        selected_spec = selected.option.spec if selected is not None else None
        self._source = "all" if self._source == "curated" else "curated"
        self._reconcile_cursor(preferred_spec=selected_spec)
        return self._source

    def set_catalog_source(self, source: ModelSource) -> None:
        if source == self._source:
            return
        selected = self.selected_row()
        selected_spec = selected.option.spec if selected is not None else None
        self._source = source
        self._reconcile_cursor(preferred_spec=selected_spec)

    @property
    def exact_entry(self) -> bool:
        return self._filter_before_exact is not None

    def toggle_exact_entry(self) -> None:
        """Ctrl+G previews a CLI model string without changing the previous filter."""
        query = self._filter_before_exact
        self._filter_before_exact = self._query if query is None else None
        self._invalidate_visible_cache()
        self._cursor = 0
        self.set_query(self._query if query is None else query)

    def set_query(self, query: str) -> None:
        if self.unified and query != self._query:
            self._cursor = 0
        self._query = query
        self._reconcile_cursor()

    def append_query(self, text: str) -> None:
        if text:
            self.set_query(self._query + text)

    def backspace_query(self) -> bool:
        if not self._query:
            return False
        self.set_query(self._query[:-1])
        return True

    def delete_query_word(self) -> bool:
        if not self._query:
            return False
        trimmed = self._query.rstrip()
        idx = len(trimmed)
        while idx > 0 and not trimmed[idx - 1].isspace():
            idx -= 1
        self.set_query(trimmed[:idx])
        return True

    def clear_query(self) -> bool:
        if not self._query:
            return False
        self.set_query("")
        return True

    def next_tab(self) -> ModelPickerTab:
        if len(self._tabs) > 1:
            self._active_tab_index = (self._active_tab_index + 1) % len(self._tabs)
        self._reconcile_cursor()
        return self.active_tab

    def prev_tab(self) -> ModelPickerTab:
        if len(self._tabs) > 1:
            self._active_tab_index = (self._active_tab_index - 1) % len(self._tabs)
        self._reconcile_cursor()
        return self.active_tab

    def select_tab(self, tab_or_index: int | str) -> bool:
        if isinstance(tab_or_index, int):
            if 0 <= tab_or_index < len(self._tabs):
                self._active_tab_index = tab_or_index
                self._reconcile_cursor()
                return True
            return False

        target = tab_or_index.strip().casefold()
        for idx, tab in enumerate(self._tabs):
            if tab.key.casefold() == target:
                self._active_tab_index = idx
                self._reconcile_cursor()
                return True
        if target in LOCAL_PROVIDER_KEYS or (self.unified and target == LOCAL_TAB_KEY):
            return self.select_tab(OVERLAYS_TAB_KEY if self.unified else LOCAL_TAB_KEY)
        return False

    def move_cursor(self, delta: int) -> int:
        rows = self.visible_rows()
        if not rows:
            self._cursor = 0
            return 0
        self._cursor = max(0, min(self._cursor + delta, len(rows) - 1))
        return self._cursor

    def set_cursor(self, index: int) -> int:
        rows = self.visible_rows()
        if not rows:
            self._cursor = 0
            return 0
        self._cursor = max(0, min(index, len(rows) - 1))
        return self._cursor

    def page_up(self, step: int = 8) -> int:
        return self.move_cursor(-max(1, step))

    def page_down(self, step: int = 8) -> int:
        return self.move_cursor(max(1, step))

    def home(self) -> int:
        return self.set_cursor(0)

    def end(self) -> int:
        rows = self.visible_rows()
        return self.set_cursor(max(0, len(rows) - 1))

    def _invalidate_visible_cache(self) -> None:
        self._visible_cache_key = None

    def _invalidate_row_caches(self) -> None:
        self._tab_rows_cache.clear()
        self._all_rows_cache.clear()
        self._status_rows_cache.clear()
        self._row_haystacks.clear()
        self._visible_cache_key = None

    def show_saved_model(self, overlay: LoadedModelOverlay, spec: str) -> None:
        """Focus the just-created copy, retaining options not stored in its manifest."""
        self.snapshot = snapshot_with_saved_model(self.snapshot, overlay)
        self._overlay_names.add(overlay.name)
        self._invalidate_row_caches()
        self._filter_before_exact = None
        self.select_tab(OVERLAYS_TAB_KEY)
        self.clear_query()
        for index, row in enumerate(self.visible_rows()):
            if row.option.preset_token == overlay.name:
                self.set_selection_spec(row, spec)
                self.set_cursor(index)
                break

    def set_llamacpp_models(self, models: Sequence[LocalLlamaCppModel]) -> None:
        """Attach discovered local llama.cpp models to the ``local`` tab."""
        selected = self.selected_row() if self.unified else None
        self._llamacpp_models = tuple(models)
        self._invalidate_row_caches()
        if self.unified:
            self._restore_unified_selection(selected)
        else:
            self._reconcile_cursor()

    def apply_copilot_status(
        self,
        authenticated: bool,
        *,
        credential_label: str | None = None,
    ) -> bool:
        """Apply an asynchronous Copilot credential probe result without blocking.

        Returns True if the snapshot state changed.
        """
        updated_providers: list[ProviderOption] = []
        changed = False
        for option in self.snapshot.providers:
            if option.provider == Provider.COPILOT:
                new_label = (
                    (credential_label or option.credential_label or "OAuth")
                    if authenticated
                    else None
                )
                if option.active != authenticated or option.credential_label != new_label:
                    option = replace(
                        option,
                        active=authenticated,
                        credential_label=new_label,
                    )
                    changed = True
            updated_providers.append(option)

        if not changed:
            return False

        self._update_providers(updated_providers)
        return True

    def apply_oauth_status(self, provider: Provider, summary: ProviderCredentialSummary) -> None:
        updated = [
            replace(
                option,
                active=option.active or summary.active,
                credential_label=option.credential_label or summary.label,
                oauth_pending=False,
                oauth_ready=summary.active,
            )
            if option.provider == provider
            else option
            for option in self.snapshot.providers
        ]
        self._update_providers(updated)

    def _update_providers(self, updated_providers: list[ProviderOption]) -> None:
        # Keep overlays first, active providers before inactive, fast-agent last.
        overlay_groups = [o for o in updated_providers if o.overlay_group]
        provider_rows = [o for o in updated_providers if not o.overlay_group]
        provider_rows.sort(key=lambda o: (o.provider == Provider.FAST_AGENT, not o.active))

        current_tab_key = self.active_tab.key
        selected = self.selected_row()
        selected_spec = selected.option.spec if selected is not None else None

        self.snapshot = replace(self.snapshot, providers=tuple([*overlay_groups, *provider_rows]))
        self._invalidate_row_caches()
        self._rebuild_tabs(preferred_tab_key=current_tab_key)
        if self.unified:
            self._restore_unified_selection(selected)
        else:
            self._reconcile_cursor(preferred_spec=selected_spec)

    def selection_spec(self, row: ModelPickerRow) -> str:
        """Keep edits separate from catalog identities, filters and cursor anchors."""
        return self._selection_specs.get(row.selection_key, row.selected_value)

    def set_selection_spec(self, row: ModelPickerRow, spec: str) -> None:
        """Store an exact, already validated spec without changing the row's identity."""
        self._selection_specs[row.selection_key] = spec

    def display_spec(self, row: ModelPickerRow) -> str:
        """Resolve saved names with their endpoint metadata in the live picker."""
        if self.unified and row.is_overlay:
            return self.selection_spec(row)
        return self._selection_specs.get(row.selection_key, row.recent_spec or row.option.spec)

    def context_options(self, row: ModelPickerRow) -> ModelCapabilities | None:
        """Return capabilities only when this selection can switch context windows."""
        if row.option.activation_action is not None or row.llamacpp_model is not None:
            return None
        caps = self.get_capabilities(self.display_spec(row))
        return caps if caps and caps.supports_long_context else None

    def toggle_long_context(self) -> None:
        row = self.selected_row()
        if row is None or (caps := self.context_options(row)) is None:
            return
        base, _, query = self.selection_spec(row).partition("?")
        pairs = parse_qsl(query, keep_blank_values=True)
        params = [(k, v) for k, v in pairs if k not in {"long_context", "context"}]
        if not caps.long_context_enabled:
            params.append(("long_context", "true"))
        elif len(params) == len(pairs):
            # The preset itself opts in; removing the query would just re-enable it.
            params.append(("long_context", "false"))
        self.set_selection_spec(row, f"{base}?{urlencode(params)}" if params else base)

    def get_capabilities(self, model_spec: str) -> ModelCapabilities | None:
        """Lazily resolve and cache ``ModelCapabilities`` for ``model_spec``."""
        if model_spec in self._capabilities_cache:
            return self._capabilities_cache[model_spec]
        if model_spec in (GENERIC_CUSTOM_MODEL_SENTINEL, LLAMACPP_IMPORT_SENTINEL):
            self._capabilities_cache[model_spec] = None
            return None
        if model_spec.endswith(".refer-to-docs"):
            self._capabilities_cache[model_spec] = None
            return None
        try:
            caps = model_capabilities(model_spec)
        except Exception:
            caps = None
        self._capabilities_cache[model_spec] = caps
        return caps

    def _row_haystack(self, row: ModelPickerRow) -> tuple[str, tuple[str, ...]]:
        row_id = id(row)
        cached = self._row_haystacks.get(row_id)
        if cached is not None:
            return cached
        built = _build_row_haystack(row)
        self._row_haystacks[row_id] = built
        return built

    def _input_row(self, spec: str) -> ModelPickerRow | None:
        """Preview the exact CLI input, keeping the catalog's access and activation checks."""
        base = spec.partition("?")[0]
        if not base or any(c.isspace() for c in base) or "://" in base:
            self.query_error = "Enter a model name or provider.model. Paste a URL to connect."
            return None
        validation = validate_custom_model_spec(spec)
        resolved = validation.resolved
        if resolved is None:
            self.query_error = (validation.error or "Invalid model").splitlines()[0]
            if self.query_error.startswith("Unknown model or provider"):
                self.query_error = (
                    "Unknown model or provider. Check the name or use provider.model."
                )
                if ("." in base or "/" in base) and validation.suggested_provider:
                    self.provider_suggestion = validation.suggested_provider
                    self.query_error = f"Unknown provider. Did you mean {self.provider_suggestion}?"
            return None

        if resolved.overlay_name:
            # The alias (not its expanded model ID) carries endpoint and auth.
            tab = next(tab for tab in self.tabs if tab.key == OVERLAYS_TAB_KEY)
            for row in self._rows_for_tab(tab):
                if row.option.preset_token == resolved.overlay_name:
                    return replace(row, entered_spec=spec)
            self.query_error = "Saved model unavailable. Reopen the picker to refresh."
            return None

        name = resolved.wire_model_name
        if not name:
            self.query_error = "Add a model name after the provider."
            return None
        provider = resolved.provider
        route = (provider.config_name, name, resolved.profile_name)
        row = self._recorded_provider_row(route, spec)
        if row is None:
            if name in {"__custom__", "refer-to-docs"}:
                self.query_error = "Enter a model name after the provider."
                return None
            # Some CLI providers (including OpenResponses) have no curated
            # catalog. An explicit name still works; don't imply an auth check.
            row = ModelPickerRow(
                option=ModelOption(spec=spec, label=name),
                provider_key=provider.config_name,
                provider_label=provider.display_name,
                provider_available=False,
                availability="attention",
                glyph=availability_glyph("attention"),
                disabled_reason="Access not checked",
            )
        option = replace(row.option, label=name)
        if resolved.source == "preset" and (expanded := self._unified_spec(spec)):
            option = replace(option, spec=expanded[1])
        return replace(row, option=option, entered_spec=spec)

    def visible_rows(self) -> tuple[ModelPickerRow, ...]:
        """Return the filtered rows for the active tab, auto-widening when empty."""
        active_tab = self.active_tab
        cache_key = (active_tab.key, self._source, self._query)
        if self._visible_cache_key == cache_key:
            self._widened_all_providers = self._visible_cache_widened
            return self._visible_cache_rows

        self.query_error = ""
        self.provider_suggestion = None
        tab_rows = () if self.exact_entry else self._rows_for_tab(active_tab)
        spec = self._query.strip()
        needle = spec.casefold()
        if not needle:
            self._visible_cache_key = cache_key
            self._visible_cache_rows = tab_rows
            self._visible_cache_widened = False
            self._widened_all_providers = False
            return tab_rows

        terms = tuple(t for t in needle.split() if t)
        matched = tuple(
            row for row in tab_rows if _haystack_matches(self._row_haystack(row), needle, terms)
        )
        if self.unified:
            if active_tab.key == READY_TAB_KEY:
                matched = tuple(sorted(matched, key=_plan_first))
            # A partial name (e.g. "sol") stays a filter across plan and API
            # routes. An explicit query must never fall back to an untuned row.
            explicit = self.exact_entry or "?" in spec
            qualified = has_explicit_provider_prefix(spec)
            full_id = qualified and any(
                row.option.spec.partition("?")[0] == spec for row in matched
            )
            if (
                explicit
                or full_id
                or (not matched and qualified)
                or (
                    not matched
                    and active_tab.key == READY_TAB_KEY
                    and ("." in spec or "/" in spec or self._unified_spec(spec) is not None)
                )
            ):
                candidate = self._input_row(spec)
                matched = (candidate,) if candidate else ()
            elif spec in self._overlay_names:
                matched = tuple(sorted(matched, key=lambda row: row.option.preset_token != spec))
        if matched or self.unified:
            self._visible_cache_key = cache_key
            self._visible_cache_rows = matched
            self._visible_cache_widened = False
            self._widened_all_providers = False
            return matched

        # Smart auto-widen: search across all providers when active tab has 0 matches.
        all_rows = self._all_provider_rows()
        widened = tuple(
            row for row in all_rows if _haystack_matches(self._row_haystack(row), needle, terms)
        )
        is_widened = bool(widened)
        self._visible_cache_key = cache_key
        self._visible_cache_rows = widened
        self._visible_cache_widened = is_widened
        self._widened_all_providers = is_widened
        return widened

    def tab_total_count(self, tab: ModelPickerTab | None = None) -> int:
        """Return the unfiltered row count for ``tab`` (defaults to active tab)."""
        target = tab or self.active_tab
        return len(self._rows_for_tab(target))

    def selected_row(self) -> ModelPickerRow | None:
        rows = self.visible_rows()
        if not rows or self._cursor < 0:
            return None
        idx = max(0, min(self._cursor, len(rows) - 1))
        return rows[idx]

    def selected_result(self) -> ModelPickerResult | None:
        """Build a ``ModelPickerResult`` for the currently highlighted row."""
        row = self.selected_row()
        if row is None:
            return None

        selected_value = self.selection_spec(row)
        if row.option.activation_action is not None:
            return ModelPickerResult(
                provider=row.option.activation_action.provider.config_name
                if self.unified
                else row.provider_key,
                provider_available=row.provider_available,
                selected_model=selected_value,
                resolved_model=None,
                source=self._source,
                refer_to_docs=False,
                activation_action=row.option.activation_action,
            )

        if is_generic_custom_model(row.provider_key, row.option):
            return ModelPickerResult(
                provider=row.provider_key,
                provider_available=row.provider_available,
                selected_model=selected_value,
                resolved_model=None,
                source=self._source,
                refer_to_docs=False,
            )

        if is_llamacpp_import_model(row.provider_key, row.option):
            return ModelPickerResult(
                provider=row.provider_key,
                provider_available=row.provider_available,
                selected_model=row.option.spec,
                resolved_model=None,
                source=self._source,
                refer_to_docs=False,
            )

        if row.refer_to_docs:
            return ModelPickerResult(
                provider=row.provider_key,
                provider_available=row.provider_available,
                selected_model=None,
                resolved_model=None,
                source=self._source,
                refer_to_docs=True,
            )

        return ModelPickerResult(
            provider=row.provider_key,
            provider_available=row.provider_available,
            selected_model=selected_value,
            resolved_model=selected_value,
            source=self._source,
            refer_to_docs=False,
        )

    def _unified_spec(self, spec: str) -> tuple[_PickerRoute, str] | None:
        """Qualify direct routes while retaining the exact tuning on recorded specs."""
        base, _, query = spec.partition("?")
        if base in self._overlay_names:
            return (OVERLAYS_TAB_KEY, base, None), spec
        if base.rsplit(":", 1)[0] in self._overlay_names:
            return None
        if spec not in self._direct_specs:
            from fast_agent.llm.model_factory import ModelFactory

            result = None
            try:
                parsed = ModelFactory.parse_model_spec(spec, presets=ModelFactory.MODEL_PRESETS)
            except ModelConfigError:
                pass
            else:
                provider = parsed.provider.config_name
                qualified_base = f"{provider}.{parsed.model_name}"
                if has_explicit_provider_prefix(base):
                    qualified = spec
                else:
                    # An unqualified alias can carry tuning defaults as well.
                    alias, _, _ = base.partition(":")
                    defaults = ModelFactory.MODEL_PRESETS.get(alias, "").partition("?")[2]
                    if defaults:
                        explicit_keys = {key for key, _ in parse_qsl(query, keep_blank_values=True)}
                        remaining = [
                            pair
                            for pair in parse_qsl(defaults, keep_blank_values=True)
                            if pair[0] not in explicit_keys
                        ]
                        query = "&".join(part for part in (urlencode(remaining), query) if part)
                    qualified = f"{qualified_base}?{query}" if query else qualified_base
                # The factory expands presets before resolving provider prefixes.
                candidate = qualified.partition("?")[0]
                candidate_preset = candidate.rsplit(":", 1)[0]
                if (
                    candidate not in self._overlay_names
                    and candidate_preset not in self._overlay_names
                    and (qualified == spec or candidate_preset not in ModelFactory.MODEL_PRESETS)
                ):
                    route = (provider, parsed.model_name, parsed.query_overrides.profile)
                    result = (route, qualified)
            self._direct_specs[spec] = result
        return self._direct_specs[spec]

    def _unified_row_route(self, row: ModelPickerRow) -> _PickerRoute:
        if row.is_overlay:
            return OVERLAYS_TAB_KEY, row.selected_value.partition("?")[0], None
        if model := row.llamacpp_model:
            return LLAMACPP_PROVIDER_KEY, model.spec, model.server_url
        parsed = self._unified_spec(row.option.spec)
        return parsed[0] if parsed else (row.provider_key, row.option.spec, None)

    def _rows_for_unified_status(
        self,
    ) -> tuple[tuple[ModelPickerRow, ...], tuple[ModelPickerRow, ...]]:
        cached = self._status_rows_cache.get(self._source)
        if cached is not None:
            return cached

        routes: dict[_PickerRoute, ModelPickerRow] = {}
        for tab in self._tabs:
            if tab.key in _STATUS_TAB_KEYS:
                continue
            for row in self._rows_for_tab(tab):
                if (
                    row.llamacpp_model is not None
                    and row.availability != "active"
                    or is_llamacpp_import_model(row.provider_key, row.option)
                    or is_generic_custom_model(row.provider_key, row.option)
                ):
                    # Discovery and custom input are actions, not model routes.
                    continue
                routes.setdefault(self._unified_row_route(row), row)

        recent: dict[_PickerRoute, ModelPickerRow] = {}
        initial = self._initial_model_spec or self._default_model
        specs = (*self._recent_models, initial) if initial else self._recent_models
        for idx, spec in enumerate(specs):
            if (parsed := self._unified_spec(spec)) is None:
                continue
            route, qualified = parsed
            row = routes.get(route)
            if row is None and (row := self._recorded_provider_row(route, qualified)) is not None:
                routes[route] = row
            if row is not None and idx < len(self._recent_models):
                recent.setdefault(
                    route,
                    replace(row, is_recent=row.availability == "active", recent_spec=qualified),
                )

        ready = [row for row in recent.values() if row.is_recent]
        available = []
        not_ready = []
        for route, row in routes.items():
            if row.availability == "active":
                if route not in recent and not row.refer_to_docs:
                    available.append(row)
            else:
                not_ready.append(recent.get(route, row))
        available.sort(key=_plan_first)
        result = (tuple([*ready, *available]), tuple(not_ready))
        self._status_rows_cache[self._source] = result
        return result

    def _recorded_provider_row(self, route: _PickerRoute, spec: str) -> ModelPickerRow | None:
        provider, name, _ = route
        option = next(
            (
                option
                for option in self.snapshot.providers
                if option.provider is not None and option.option_key == provider
            ),
            None,
        )
        if option is None or option.provider is None or name in {"__custom__", "refer-to-docs"}:
            return None
        activation = provider_activation_action(self.snapshot, option.provider)
        if option.provider == Provider.XAI:
            from fast_agent.llm.provider.openai.xai_oauth import XAI_OAUTH_ONLY_MODELS

            # An API key cannot make an OAuth-only route ready. Prefer the
            # curated row's per-model status if possible, otherwise fail closed.
            if name in XAI_OAUTH_ONLY_MODELS and not option.oauth_ready:
                activation = ProviderActivation(option.provider)
        avail = provider_availability(self.snapshot, option)
        model_opt = ModelOption(spec=spec, label=spec, activation_action=activation)
        row_avail = _row_availability(model_opt, provider_avail=avail)
        return ModelPickerRow(
            option=model_opt,
            provider_key=provider,
            provider_label=provider_display_name(option),
            provider_available=avail.available,
            availability=row_avail,
            glyph=availability_glyph(row_avail),
            is_current=self._matches_unified_spec(route, self._initial_model_spec),
            is_default=self._matches_unified_spec(route, self._default_model),
            credential_label=option.credential_label,
            disabled_reason=option.disabled_reason,
            credential_pending=option.oauth_pending and activation is not None,
        )

    def _matches_unified_spec(self, route: _PickerRoute, spec: str | None) -> bool:
        parsed = self._unified_spec(spec) if spec is not None else None
        return parsed is not None and parsed[0] == route

    def _select_unified_initial_model(self, initial_provider: str | None) -> None:
        target = self._initial_model_spec or self._default_model
        parsed = self._unified_spec(target) if target else None
        if parsed is not None:
            route, exact = parsed
            for idx, tab in enumerate(self._tabs):
                if tab.key not in _STATUS_TAB_KEYS:
                    continue
                for cursor, row in enumerate(self._rows_for_tab(tab)):
                    if self._unified_row_route(row) == route:
                        self._active_tab_index = idx
                        self._cursor = cursor
                        if "?" in exact:
                            self.set_selection_spec(row, exact)
                        return
        elif target is None and initial_provider:
            self.select_tab(initial_provider)

    def _restore_unified_selection(self, selected: ModelPickerRow | None) -> None:
        """Follow the same route when a credential check changes its section."""
        if selected is None:
            return
        route = self._unified_row_route(selected)
        origin = self._active_tab_index
        candidates = [origin]
        if self.active_tab.key in _STATUS_TAB_KEYS:
            candidates.extend(
                i for i, tab in enumerate(self._tabs) if i != origin and tab.key in _STATUS_TAB_KEYS
            )
        for idx in candidates:
            self._active_tab_index = idx
            for cursor, row in enumerate(self.visible_rows()):
                if self._unified_row_route(row) == route:
                    # Keep the option the user saw, even if the other section
                    # didn't have (or didn't yet show) its tuned recent spec.
                    previous = self.selection_spec(selected)
                    if self.selection_spec(row) != previous:
                        self.set_selection_spec(row, previous)
                    self._cursor = cursor
                    return
        self._active_tab_index = origin
        self._invalidate_visible_cache()
        # An async update must never arm a different row for confirmation.
        self._cursor = -1

    def _resolve_initial_tab_key(
        self,
        *,
        initial_provider: str | None,
        initial_model_spec: str | None,
    ) -> str | None:
        provider_key = strip_to_none(initial_provider)
        if provider_key is None and initial_model_spec is not None:
            provider_key = infer_initial_picker_provider(initial_model_spec)
        if provider_key is None:
            return None
        if provider_key in LOCAL_PROVIDER_KEYS:
            return LOCAL_TAB_KEY
        return provider_key

    def _rebuild_tabs(self, *, preferred_tab_key: str | None = None) -> None:
        tabs: list[ModelPickerTab] = []

        if self.unified:
            tabs.extend(
                (
                    ModelPickerTab(READY_TAB_KEY, "Ready", "active", "●", synthetic=True),
                    ModelPickerTab(OVERLAYS_TAB_KEY, "My Models", "active", "", synthetic=True),
                    ModelPickerTab(
                        NOT_READY_TAB_KEY, "Not ready", "attention", "○", synthetic=True
                    ),
                )
            )
        elif self._recent_models:
            tabs.append(
                ModelPickerTab(
                    key=RECENT_TAB_KEY,
                    label="recent",
                    availability="active",
                    glyph="",
                    synthetic=True,
                )
            )

        local_options: list[ProviderOption] = []
        for option in self.snapshot.providers:
            if option.overlay_group:
                if not self.unified and option.curated_entries:
                    tabs.append(
                        ModelPickerTab(
                            key=OVERLAYS_TAB_KEY,
                            label="overlays",
                            availability="active",
                            glyph="",
                            provider_option=option,
                            synthetic=False,
                        )
                    )
                continue

            if option.option_key in LOCAL_PROVIDER_KEYS:
                local_options.append(option)
                continue

            avail = provider_availability(self.snapshot, option)
            tabs.append(
                ModelPickerTab(
                    key=option.option_key,
                    label=provider_display_name(option),
                    availability=avail.style,
                    glyph=availability_glyph(avail.style),
                    provider_option=option,
                    synthetic=False,
                )
            )

        # The unified picker connects endpoints in My Models and accepts
        # generic model strings directly. Keep Local for the classic flow only.
        if local_options and not self.unified:
            local_active = any(opt.active for opt in local_options)
            local_avail: ModelAvailability = "active" if local_active else "attention"
            tabs.append(
                ModelPickerTab(
                    key=LOCAL_TAB_KEY,
                    label="local",
                    availability=local_avail,
                    glyph="",
                    synthetic=True,
                )
            )

        if not tabs:
            # Fallback: include every provider option directly so tabs is never empty.
            for option in self.snapshot.providers:
                avail = provider_availability(self.snapshot, option)
                tabs.append(
                    ModelPickerTab(
                        key=option.option_key,
                        label=provider_display_name(option),
                        availability=avail.style,
                        glyph=availability_glyph(avail.style),
                        provider_option=option,
                    )
                )

        self._tabs = tuple(tabs)

        if preferred_tab_key is not None:
            norm = preferred_tab_key.strip().casefold()
            for idx, tab in enumerate(self._tabs):
                if tab.key.casefold() == norm:
                    self._active_tab_index = idx
                    return

        if self.unified:
            ready, _ = self._rows_for_unified_status()
            initial_key = READY_TAB_KEY if ready else NOT_READY_TAB_KEY
            self._active_tab_index = next(
                i for i, tab in enumerate(self._tabs) if tab.key == initial_key
            )
            return

        # Prefer the recent tab when recent models exist and no explicit provider/current match overrides it.
        if self._recent_models and self._initial_model_spec is None:
            for idx, tab in enumerate(self._tabs):
                if tab.key == RECENT_TAB_KEY:
                    self._active_tab_index = idx
                    return

        # Default to the first active provider tab (skipping empty/synthetic if possible).
        for idx, tab in enumerate(self._tabs):
            if not tab.synthetic and tab.availability == "active":
                self._active_tab_index = idx
                return
        self._active_tab_index = 0

    def pin_initial_model(self) -> None:
        """Keep the last-used row directly below the startup resume action."""
        if self.unified:
            # Ready already has an explicit Recent group; keep its order.
            return
        row = self.selected_row()
        if row is not None and row.is_current:
            self._pinned_model = (self.active_tab.key, row.option.spec)
            self._invalidate_row_caches()
            self._cursor = 0

    def _select_initial_model_cursor(self) -> None:
        target = self._initial_model_spec or self._default_model
        if not target:
            self._cursor = 0
            return
        idx = self._find_model_index(self.visible_rows(), target)
        if idx is None and self._source == "curated":
            # A last-used model may have moved out of the curated catalog.
            self._source = "all"
            idx = self._find_model_index(self.visible_rows(), target)
            if idx is None:
                self._source = "curated"
        if idx is not None:
            self._cursor = idx
            row = self.visible_rows()[idx]
            # Identity matching ignores query options. Keep the current window and
            # other explicit settings when reopening a catalog row.
            if row.is_current and "?" in target:
                self._selection_specs[row.selection_key] = target

    def _reconcile_cursor(self, *, preferred_spec: str | None = None) -> None:
        rows = self.visible_rows()
        if not rows:
            self._cursor = 0
            return
        if preferred_spec is not None:
            for idx, row in enumerate(rows):
                if row.option.spec == preferred_spec:
                    self._cursor = idx
                    return
        self._cursor = max(0, min(self._cursor, len(rows) - 1))

    def _get_model_identity(self, spec: str) -> tuple[Provider, str] | None:
        if spec in self._identity_cache:
            return self._identity_cache[spec]
        if spec in (GENERIC_CUSTOM_MODEL_SENTINEL, LLAMACPP_IMPORT_SENTINEL) or spec.endswith(
            ".refer-to-docs"
        ):
            self._identity_cache[spec] = None
            return None
        parsed = model_identity(spec)
        self._identity_cache[spec] = parsed
        return parsed

    def _is_same_model(
        self,
        spec: str,
        target: str | None,
        preset_token: str | None = None,
        *,
        target_identity: tuple[Provider, str] | None = None,
        option_provider: Provider | None = None,
    ) -> bool:
        if not target:
            return False
        if target in (spec, preset_token):
            return True
        resolved_target_id = (
            target_identity if target_identity is not None else self._get_model_identity(target)
        )
        if resolved_target_id is None:
            return False
        if option_provider is not None and option_provider != resolved_target_id[0]:
            return False
        if (
            option_provider is not None
            and "." in spec
            and resolved_target_id[1].casefold() not in spec.casefold()
        ):
            return False
        spec_id = self._get_model_identity(spec)
        return spec_id is not None and spec_id == resolved_target_id

    def _find_model_index(
        self,
        rows: Sequence[ModelPickerRow],
        target_spec: str,
    ) -> int | None:
        normalized = target_spec.strip()
        if not normalized:
            return None
        for idx, row in enumerate(rows):
            if normalized in (row.option.spec, row.option.preset_token):
                return idx
        target_id = self._get_model_identity(normalized)
        if target_id is None:
            return None
        for idx, row in enumerate(rows):
            if self._get_model_identity(row.option.spec) == target_id:
                return idx
        if target_id[0] == Provider.GENERIC:
            for idx, row in enumerate(rows):
                if row.option.spec == GENERIC_CUSTOM_MODEL_SENTINEL:
                    return idx
        return None

    def _rows_for_provider_option(self, option: ProviderOption) -> list[ModelPickerRow]:
        avail = provider_availability(self.snapshot, option)
        if option.provider is not None:
            model_options = model_options_for_provider(
                self.snapshot,
                option.provider,
                source=self._source,
            )
        else:
            model_options = model_options_for_option(option, source=self._source)

        descriptions_by_spec: dict[str, str] = {
            entry.model: entry.description or ""
            for entry in option.curated_entries
            if entry.description
        }
        refer_to_docs = option.provider in REFER_TO_DOCS_PROVIDERS
        prov_label = provider_display_name(option)

        rows: list[ModelPickerRow] = []
        seen_routes: set[_PickerRoute] = set()
        for model_opt in model_options:
            description = descriptions_by_spec.get(model_opt.spec, "")
            oauth_pending = option.oauth_pending
            row_provider_avail = avail
            credential_label = option.credential_label
            disabled_reason = option.disabled_reason
            route = None
            inherited_provider = None
            if self.unified:
                if option.overlay_group:
                    assert model_opt.preset_token is not None
                    route = (OVERLAYS_TAB_KEY, model_opt.preset_token, None)
                    access = self.snapshot.overlay_access.get(model_opt.preset_token)
                    if access is not None:
                        credential_label = access.credential_label
                        disabled_reason = access.disabled_reason
                        if disabled_reason is not None:
                            row_provider_avail = ProviderAvailability(
                                disabled_reason, "inactive", False
                            )
                        if access.inherited_provider is not None:
                            inherited_provider = access.inherited_provider
                            inherited = self._recorded_provider_row(
                                (
                                    access.inherited_provider.config_name,
                                    model_opt.spec.partition("?")[0].partition(".")[2],
                                    None,
                                ),
                                model_opt.spec,
                            )
                            if inherited is None:
                                disabled_reason = "not configured"
                                row_provider_avail = ProviderAvailability(
                                    disabled_reason, "inactive", False
                                )
                            else:
                                credential_label = inherited.credential_label
                                disabled_reason = inherited.disabled_reason
                                row_provider_avail = ProviderAvailability(
                                    "", inherited.availability, inherited.provider_available
                                )
                                oauth_pending = inherited.credential_pending
                                model_opt = replace(
                                    model_opt, activation_action=inherited.option.activation_action
                                )
                elif (
                    option.provider is not None
                    and not refer_to_docs
                    and not is_generic_custom_model(option, model_opt)
                ):
                    parsed = self._unified_spec(model_opt.spec)
                    if parsed is None or parsed[0][0] != option.option_key:
                        # A catalog label must not select a shadowing overlay or
                        # a different provider than the one displayed.
                        continue
                    route, qualified = parsed
                    model_opt = replace(model_opt, spec=qualified)
                if route is not None:
                    if route in seen_routes:
                        continue
                    seen_routes.add(route)
            row_avail = _row_availability(model_opt, provider_avail=row_provider_avail)
            rows.append(
                ModelPickerRow(
                    option=model_opt,
                    provider_key=option.option_key,
                    provider_label=prov_label,
                    provider_available=row_provider_avail.available,
                    availability=row_avail,
                    glyph=availability_glyph(row_avail),
                    description=description,
                    is_overlay=option.overlay_group,
                    inherited_provider=inherited_provider,
                    is_current=self._matches_unified_spec(route, self._initial_model_spec)
                    if route is not None
                    else self._is_same_model(
                        model_opt.spec,
                        self._initial_model_spec,
                        model_opt.preset_token,
                        target_identity=self._initial_model_identity,
                        option_provider=option.provider,
                    ),
                    is_default=self._matches_unified_spec(route, self._default_model)
                    if route is not None
                    else self._is_same_model(
                        model_opt.spec,
                        self._default_model,
                        model_opt.preset_token,
                        target_identity=self._default_model_identity,
                        option_provider=option.provider,
                    ),
                    refer_to_docs=refer_to_docs,
                    credential_label=credential_label,
                    disabled_reason=disabled_reason,
                    credential_pending=oauth_pending and model_opt.activation_action is not None,
                )
            )
        return rows

    def _rows_for_recent_tab(self) -> tuple[ModelPickerRow, ...]:
        rows: list[ModelPickerRow] = []
        for spec in self._recent_models:
            prov_key = infer_initial_picker_provider(spec) or "custom"
            prov_option: ProviderOption | None = None
            try:
                prov_option = find_provider(self.snapshot, prov_key)
            except ValueError:
                prov_option = None

            if prov_option is not None:
                avail = provider_availability(self.snapshot, prov_option)
                prov_label = provider_display_name(prov_option)
                cred_label = prov_option.credential_label
                disabled_reason = prov_option.disabled_reason
                activation = (
                    provider_activation_action(self.snapshot, prov_option.provider)
                    if prov_option.provider is not None
                    else None
                )
            else:
                avail = ProviderAvailability(label="recent", style="active", available=True)
                prov_label = prov_key
                cred_label = None
                disabled_reason = None
                activation = None

            model_opt = ModelOption(
                spec=spec,
                label=spec,
                activation_action=activation,
            )
            row_avail = _row_availability(model_opt, provider_avail=avail)
            rows.append(
                ModelPickerRow(
                    option=model_opt,
                    provider_key=prov_key,
                    provider_label=prov_label,
                    provider_available=avail.available,
                    availability=row_avail,
                    glyph=availability_glyph(row_avail),
                    is_current=self._is_same_model(
                        spec,
                        self._initial_model_spec,
                        target_identity=self._initial_model_identity,
                    ),
                    is_default=self._is_same_model(
                        spec,
                        self._default_model,
                        target_identity=self._default_model_identity,
                    ),
                    is_recent=True,
                    credential_label=cred_label,
                    disabled_reason=disabled_reason,
                )
            )
        return tuple(rows)

    def _rows_for_local_tab(self) -> tuple[ModelPickerRow, ...]:
        rows: list[ModelPickerRow] = []
        # Discovered llama.cpp models first if available.
        for discovered in self._llamacpp_models:
            is_loaded = (discovered.status or "").casefold() == "loaded"
            row_avail: ModelAvailability = "active" if is_loaded else "attention"
            rows.append(
                ModelPickerRow(
                    option=ModelOption(
                        spec=discovered.spec,
                        label=discovered.model_id,
                    ),
                    provider_key=LLAMACPP_PROVIDER_KEY,
                    provider_label="llama.cpp",
                    provider_available=True,
                    availability=row_avail,
                    glyph=availability_glyph(row_avail),
                    description=discovered.server_url or "",
                    is_current=self._is_same_model(
                        discovered.spec,
                        self._initial_model_spec,
                        target_identity=self._initial_model_identity,
                    ),
                    is_default=self._is_same_model(
                        discovered.spec,
                        self._default_model,
                        target_identity=self._default_model_identity,
                    ),
                    credential_label="local",
                    llamacpp_model=discovered,
                )
            )

        for option in self.snapshot.providers:
            if option.option_key in LOCAL_PROVIDER_KEYS:
                rows.extend(self._rows_for_provider_option(option))
        return tuple(rows)

    def _rows_for_tab(self, tab: ModelPickerTab) -> tuple[ModelPickerRow, ...]:
        cache_key = (tab.key, self._source)
        cached = self._tab_rows_cache.get(cache_key)
        if cached is not None:
            return cached

        if tab.key in _STATUS_TAB_KEYS:
            ready, not_ready = self._rows_for_unified_status()
            rows = ready if tab.key == READY_TAB_KEY else not_ready
        elif tab.key == OVERLAYS_TAB_KEY and self.unified:
            entries = (
                row
                for option in self.snapshot.providers
                if option.overlay_group
                for row in self._rows_for_provider_option(option)
            )
            rows = tuple(sorted(entries, key=lambda row: row.temporary))
        elif tab.key == RECENT_TAB_KEY:
            rows = self._rows_for_recent_tab()
        elif tab.key == LOCAL_TAB_KEY:
            rows = self._rows_for_local_tab()
        elif tab.provider_option is not None:
            rows = tuple(self._rows_for_provider_option(tab.provider_option))
        else:
            rows = ()

        if self._pinned_model and self._pinned_model[0] == tab.key:
            _, spec = self._pinned_model
            rows = tuple(sorted(rows, key=lambda row: row.option.spec != spec))
        self._tab_rows_cache[cache_key] = rows
        return rows

    def _all_provider_rows(self) -> tuple[ModelPickerRow, ...]:
        cached = self._all_rows_cache.get(self._source)
        if cached is not None:
            return cached

        seen: set[tuple[str, str]] = set()
        out: list[ModelPickerRow] = []
        for tab in self._tabs:
            for row in self._rows_for_tab(tab):
                dedup_key = (row.provider_key, row.option.spec)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                out.append(row)
        result = tuple(out)
        self._all_rows_cache[self._source] = result
        return result


__all__ = [
    "AVAILABILITY_GLYPHS",
    "CustomSpecValidation",
    "LOCAL_PROVIDER_KEYS",
    "LOCAL_TAB_KEY",
    "LocalLlamaCppModel",
    "ModelPickerController",
    "ModelPickerResult",
    "ModelPickerRow",
    "ModelPickerTab",
    "NOT_READY_TAB_KEY",
    "OVERLAYS_TAB_KEY",
    "PROVIDER_DISPLAY_NAME_OVERRIDES",
    "ProviderAvailability",
    "READY_TAB_KEY",
    "RECENT_TAB_KEY",
    "StartupSession",
    "availability_glyph",
    "format_context_window",
    "format_reasoning_gauge",
    "is_generic_custom_model",
    "is_llamacpp_import_model",
    "provider_availability",
    "provider_display_name",
    "validate_custom_model_spec",
]

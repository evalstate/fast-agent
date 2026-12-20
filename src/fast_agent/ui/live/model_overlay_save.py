"""Confirmation sheet for saving the currently selected model route as an overlay."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode, urlsplit

from rich.text import Text

from fast_agent import config
from fast_agent.config import load_yaml_mapping
from fast_agent.constants import DEFAULT_HOME_DIR, FAST_AGENT_RUNTIME_HOME
from fast_agent.core.exceptions import ConfigFileError, ModelConfigError
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayDefaults,
    ModelOverlayManifest,
    load_model_overlay_registry,
    resolve_model_overlay_paths,
    serialize_model_overlay_manifest,
)
from fast_agent.session.atomic_io import atomic_stage_bytes
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetStep,
    TextEvent,
    apply_single_line_edit_key,
)
from fast_agent.ui.sheet_primitives import SheetDetail, SheetFrame, SheetHint

if TYPE_CHECKING:
    from collections.abc import Callable

_ALIAS = re.compile(r"[a-z][a-z0-9-]{0,39}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUERY_ALIASES = {
    "context": "long_context",
    "maxTokens": "max_tokens",
    "structuredToolPolicy": "structured_tools",
    "structured_tool_policy": "structured_tools",
    "taskBudget": "task_budget",
    "temp": "temperature",
    "topP": "top_p",
    "topK": "top_k",
    "minP": "min_p",
    "presencePenalty": "presence_penalty",
    "repetitionPenalty": "repetition_penalty",
}


class _SaveError(ValueError):
    """A safe message to display in the sheet, without echoing unvalidated input."""


@dataclass(frozen=True, slots=True)
class _SavePlan:
    manifest: ModelOverlayManifest
    suggestion: str
    remaining_query: str
    preview: tuple[Text, ...]


def _active_home(start_path: Path | None, config_path: Path | None) -> Path:
    if getattr(config._settings, "_fast_agent_no_home", False):
        raise _SaveError("Saving models is disabled when running without a home.")
    home = os.getenv(FAST_AGENT_RUNTIME_HOME) or os.getenv("FAST_AGENT_HOME")
    if config_path is not None:
        config_path = config_path.expanduser().resolve()
        configured = load_yaml_mapping(config_path).get("home")
        home = configured if isinstance(configured, str) and configured.strip() else home
        if start_path is None:
            start_path = config_path.parent
        # An explicit --config-path can itself live in the active home.
        relative_home = Path(home or DEFAULT_HOME_DIR).expanduser()
        if not relative_home.is_absolute() and relative_home.parts:
            count = len(relative_home.parts)
            if (
                start_path.resolve() == config_path.parent
                and start_path.parts[-count:] == relative_home.parts
            ):
                return config_path.parent
    return resolve_model_overlay_paths(start_path=start_path, home=home).home_root


def _auth_label(overlay: LoadedModelOverlay) -> str:
    connection = overlay.manifest.connection
    mode = connection.auth_mode()
    env = connection.api_key_env
    if (
        overlay.override_api_key is not None
        or overlay.secret_entry is not None
        or connection.secret_ref is not None
        or connection.default_headers
    ):
        raise _SaveError(
            "Cannot save this authentication. Reconnect with an environment variable or no auth."
        )
    if mode == "env" and env and _ENV_NAME.fullmatch(env):
        label = f"Environment · {env}"
    elif mode == "none" and env is None:
        label = "None"
    elif mode is None and connection.base_url is None:
        label = "Provider settings"
    else:
        raise _SaveError(
            "Authentication is ambiguous. Reconnect with an environment variable or no auth."
        )

    if (url := connection.base_url) is not None:
        parts = urlsplit(url)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or any(c in url for c in "?#\\")
            or any(c.isspace() or not c.isprintable() for c in url)
            or "%" in parts.netloc
        ):
            raise _SaveError("Cannot save an ambiguous endpoint or one with embedded credentials.")
        if mode == "env" and parts.scheme != "https":
            raise _SaveError("Use HTTPS to save an authenticated endpoint.")
        _ = parts.port  # Validate the authority before showing or saving it.
    return label


def _safe_model_id(model: str) -> bool:
    return (
        bool(model)
        and "://" not in model
        and not any(c in "?#\\$" or c.isspace() or not c.isprintable() for c in model)
    )


def _save_plan(spec: str, home: Path, source: LoadedModelOverlay | None) -> _SavePlan:
    base, _, query = spec.strip().partition("?")
    if not _safe_model_id(base):
        raise _SaveError("Choose an unambiguous model route before saving.")
    explicit_pairs = parse_qsl(query, keep_blank_values=True)
    explicit_keys = {_QUERY_ALIASES.get(key, key) for key, _ in explicit_pairs}
    if len(explicit_pairs) != len(explicit_keys):
        raise _SaveError("Model tuning is ambiguous. Remove repeated query settings before saving.")
    if source is None:
        source = load_model_overlay_registry(home=home).resolve_model_string(base)
    if source is not None:
        if source.name != base or not _safe_model_id(source.model_name):
            raise _SaveError("The model name is ambiguous. Select a specific model first.")
        auth = _auth_label(source)
        manifest = source.manifest.model_copy(deep=True)
        if source.isolate_origin_headers:
            manifest.connection.isolate_origin_headers = True
        presets = {base: source.compiled_model_spec}
        inherited_query = ""  # Already in the source manifest.
    else:
        auth = "Provider settings"
        presets = ModelFactory.MODEL_PRESETS
        preset = presets.get(base, presets.get(base.rpartition(":")[0], ""))
        inherited_query = preset.partition("?")[2]

    parsed = ModelFactory.parse_model_spec(
        spec.strip(), presets=presets, default_profile=source.manifest.profile if source else None
    )
    if not _safe_model_id(parsed.model_name):
        raise _SaveError("Choose an unambiguous model route before saving.")
    if source is not None and (
        parsed.provider != source.provider or parsed.model_name != source.model_name
    ):
        raise _SaveError("This discovered model ID cannot be represented by a saved model.")
    if source is None:
        manifest = ModelOverlayManifest(
            name=base, provider=parsed.provider, model=parsed.model_name
        )

    tuning = parsed.query_overrides
    # Typed parsing establishes precedence and validates values. Consume only fields
    # that round-trip through the manifest, leaving harness overrides on the alias.
    defaults = manifest.defaults.model_dump(exclude_unset=True)
    for name in ModelOverlayDefaults.model_fields:
        if (
            name not in {"reasoning", "max_tokens", "compact_at"}
            and (value := getattr(tuning, name)) is not None
        ):
            defaults[name] = value
    if point := tuning.compact_at:
        defaults["compact_at"] = point.tokens if point.tokens is not None else point.fraction
    if tuning.reasoning_effort is not None:
        defaults["reasoning"] = tuning.reasoning_effort.value
    if tuning.streaming_timeout_configured and tuning.streaming_timeout is None:
        # YAML serialization omits None, so keep the explicit reset in the query.
        defaults.pop("streaming_timeout", None)
    manifest.defaults = ModelOverlayDefaults.model_validate(defaults)
    saved_keys = {key for key, _ in manifest.defaults.to_query_pairs()}

    wire_model = ModelDatabase.resolve_wire_model_name(
        provider=parsed.provider, model_name=parsed.model_name
    )
    if tuning.profile is not None and wire_model == parsed.model_name:
        manifest.profile = tuning.profile
        saved_keys.add("profile")
    elif source is not None and source.preserve_wire_model_name and tuning.profile is None:
        if wire_model != source.model_name:
            raise _SaveError("Saving would change this discovered model's wire ID.")

    runtime_params = source.override_model_parameters if source else None
    if runtime_params is not None and manifest.metadata.max_output_tokens is None:
        manifest.metadata.max_output_tokens = runtime_params.max_output_tokens
    # Tuning selects an active window, not a new server capacity. Keep the
    # endpoint metadata intact so a later copy can use a larger window.
    inherited_pairs = [
        (key, value)
        for key, value in parse_qsl(inherited_query, keep_blank_values=True)
        if _QUERY_ALIASES.get(key, key) not in explicit_keys
    ]
    remaining = urlencode(
        [
            (key, value)
            for key, value in [*inherited_pairs, *explicit_pairs]
            if _QUERY_ALIASES.get(key, key) not in saved_keys
        ]
    )
    # The published overlay uses ordinary alias expansion, even if discovery used
    # an opaque in-memory wire ID. Validate the actual result before offering Save.
    candidate = LoadedModelOverlay(manifest, Path("<saving>"))
    result = f"{base}?{remaining}" if remaining else base
    persisted = ModelFactory.parse_model_spec(
        result, presets={base: candidate.compiled_model_spec}, default_profile=manifest.profile
    )
    if (persisted.provider, persisted.model_name) != (parsed.provider, parsed.model_name):
        raise _SaveError("This model route cannot be represented by a saved model.")

    stem = re.sub(r"[^a-z0-9]+", "-", manifest.model.rsplit("/", 1)[-1].lower()).strip("-")
    if not stem or not stem[0].isalpha():
        stem = f"model-{stem}".rstrip("-")
    suffix = "-lab" if manifest.connection.base_url else "-custom"
    suggestion = stem[: 40 - len(suffix)].rstrip("-") + suffix
    params = candidate.build_model_parameters(profile_override=persisted.query_overrides.profile)
    context = (
        manifest.defaults.context_window
        or manifest.metadata.context_window
        or (params.context_window if params else None)
    )
    saved_defaults = ", ".join(
        f"{key}={value}" for key, value in manifest.defaults.to_query_pairs()
    )
    fields = [("Route", f"{manifest.provider.value} · {manifest.model}")]
    if manifest.connection.base_url:
        fields.append(("Endpoint", manifest.connection.base_url))
    fields.append(("Auth", auth))
    if context is not None:
        fields.append(("Context", f"{context:,} tokens"))
    if manifest.profile:
        fields.append(("Profile", manifest.profile))
    if saved_defaults:
        fields.append(("Defaults", saved_defaults))
    lines = [Text(f"{label + ':':<11}{value}") for label, value in fields]
    if remaining:
        lines.append(Text(f"Kept on model string: ?{remaining}"))
    return _SavePlan(manifest, suggestion, remaining, tuple(lines))


def _write_new_overlay(plan: _SavePlan, alias: str, home: Path) -> LoadedModelOverlay:
    paths = resolve_model_overlay_paths(home=home)
    registry = load_model_overlay_registry(home=home)
    taken = {
        *ModelFactory.MODEL_PRESETS,
        *ModelFactory.MODEL_SPECIFIC_NAMES,
        *ModelDatabase.list_models(),
        *(item.name for item in registry.overlays),
        *(item.model_name for item in registry.overlays),
        *(item.display_label for item in registry.overlays),
        plan.manifest.model,
    }
    if paths.overlays_dir.is_dir():
        taken.update(
            entry.stem
            for entry in paths.overlays_dir.iterdir()
            if entry.suffix.casefold() in {".yaml", ".yml"}
        )
    if alias in {name.casefold() for name in taken} or ModelDatabase.get_model_params(alias):
        raise FileExistsError(alias)

    manifest = plan.manifest.model_copy(deep=True)
    manifest.name = alias
    manifest.picker.label = alias
    manifest.picker.featured = False
    manifest.picker.current = True
    staged = atomic_stage_bytes(
        paths.overlays_dir, alias, serialize_model_overlay_manifest(manifest).encode("utf-8")
    )
    assert staged is not None  # This write has no cancellation token.
    try:
        # link publishes a complete manifest, failing if another writer won the race.
        destination = paths.overlays_dir / f"{alias}.yaml"
        os.link(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    return LoadedModelOverlay(
        manifest,
        destination,
        isolate_origin_headers=bool(manifest.connection.isolate_origin_headers),
    )


class ModelOverlaySave:
    """Nested overlay naming/confirmation; only Enter writes, Esc leaves no file."""

    def __init__(
        self,
        spec: str,
        *,
        overlay: LoadedModelOverlay | None = None,
        on_saved: Callable[[LoadedModelOverlay, str], None] | None = None,
        start_path: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self._on_saved = on_saved
        self._plan: _SavePlan | None = None
        self._error = ""
        self._alias = ""
        self._caret = 0
        try:
            self._home = _active_home(start_path, config_path)
            self._plan = _save_plan(spec, self._home, overlay)
        except _SaveError as exc:
            self._error = str(exc)
        except (ConfigFileError, ModelConfigError, OSError, ValueError):
            self._error = "Cannot save this model route. Check its model, endpoint, and tuning."
        if self._plan is not None:
            self._alias = self._plan.suggestion
            self._caret = len(self._alias)

    def frame(self) -> SheetFrame:
        back = SheetHint("esc", "back")
        if self._plan is None:
            return SheetFrame(
                title="Save as…",
                status=self._error,
                status_kind="error",
                hints=(back,),
            )
        return SheetFrame(
            title="Save as…",
            summary="New model name",
            input_value=(self._alias, self._caret),
            input_placeholder="lowercase letters, digits or hyphens",
            detail=SheetDetail(title="Preview", lines=self._plan.preview, keep_at_narrow=True),
            echo=(
                f"{self._alias}?{self._plan.remaining_query}"
                if self._plan.remaining_query
                else self._alias
            ),
            status=self._error
            or "Creates a new entry in My Models. Workers need the same name and access.",
            status_kind="error" if self._error else "info",
            hints=(SheetHint("enter", "save"), back),
            min_rows=9,
        )

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        if isinstance(event, KeyEvent) and event.name in {"escape", "ctrl_c"}:
            return SheetStep(done=True)
        if self._plan is None:
            return None
        if isinstance(event, TextEvent | PasteEvent):
            chunk = "".join(c if c.isprintable() else " " for c in event.text)
            if chunk:
                self._alias = self._alias[: self._caret] + chunk + self._alias[self._caret :]
                self._caret += len(chunk)
                self._error = ""
            return SheetStep()
        if event.name == "enter":
            alias = self._alias.strip()
            if not _ALIAS.fullmatch(alias):
                self._error = (
                    "Use 1–40 lowercase letters, digits or hyphens, starting with a letter."
                )
                return SheetStep()
            try:
                saved = _write_new_overlay(self._plan, alias, self._home)
            except FileExistsError:
                self._error = "That name is already in use. Choose a new name."
            except (ConfigFileError, OSError):
                self._error = "Could not save the model in the active home."
            else:
                query = self._plan.remaining_query
                spec = f"{alias}?{query}" if query else alias
                if self._on_saved:
                    self._on_saved(saved, spec)
                return SheetStep(done=True, result=spec)
            return SheetStep()
        edited = apply_single_line_edit_key(self._alias, self._caret, event.name)
        if edited is None:
            return None
        self._alias, self._caret, changed = edited
        if changed:
            self._error = ""
        return SheetStep()

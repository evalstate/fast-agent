"""Plugin manifest parsing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fast_agent.command_actions.config import parse_plugin_command_action_specs
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.plugins.models import (
    PLUGIN_MANIFEST_FILENAME,
    PluginManifest,
    PluginToolCallReviewSpec,
    PluginToolSpec,
)
from fast_agent.utils.text import strip_to_none


class _PluginHooksModel(BaseModel):
    post_user_turn: str | None = None
    tool_call_review: str | None = None

    model_config = ConfigDict(extra="forbid")


class _PluginToolModel(BaseModel):
    description: str | None = None
    handler: str

    model_config = ConfigDict(extra="forbid")

    @field_validator("description")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return strip_to_none(value)

    @field_validator("handler")
    @classmethod
    def _validate_handler(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or ":" not in cleaned:
            raise ValueError("tool handler must be in 'module.py:function' format")
        return cleaned


class _PluginManifestModel(BaseModel):
    schema_version: int = 1
    name: str
    version: str | None = None
    description: str | None = None
    commands: dict[str, Any] = Field(default_factory=dict)
    hooks: _PluginHooksModel = Field(default_factory=_PluginHooksModel)
    tools: dict[str, _PluginToolModel] = Field(default_factory=dict)
    tools_enabled: bool = True

    model_config = ConfigDict(extra="ignore")

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("plugin name must not be empty")
        return cleaned

    @field_validator("version", "description")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        return strip_to_none(value)


def load_plugin_manifest(plugin_dir: Path) -> PluginManifest:
    manifest_path = plugin_dir / PLUGIN_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{PLUGIN_MANIFEST_FILENAME} not found in {plugin_dir}")

    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise AgentConfigError(f"Plugin manifest must be a mapping: {manifest_path}")

    model = _PluginManifestModel.model_validate(data)
    if model.schema_version not in (1, 2, 3):
        raise AgentConfigError(
            f"Unsupported plugin schema_version: {model.schema_version}",
            f"Manifest: {manifest_path}",
        )
    if model.schema_version == 1 and model.hooks.post_user_turn is not None:
        raise AgentConfigError(
            "Plugin hooks require schema_version: 2",
            f"Manifest: {manifest_path}",
        )
    if model.schema_version < 3 and model.hooks.tool_call_review is not None:
        raise AgentConfigError(
            "The tool_call_review hook requires schema_version: 3",
            f"Manifest: {manifest_path}",
        )
    if model.schema_version < 3 and model.tools:
        raise AgentConfigError(
            "Plugin tools require schema_version: 3",
            f"Manifest: {manifest_path}",
        )

    commands = parse_plugin_command_action_specs(model.commands, source=str(manifest_path)) or {}
    commands = {
        name: spec.__class__(
            name=spec.name,
            description=spec.description,
            handler=_resolve_handler(spec.handler, plugin_dir),
            input_hint=spec.input_hint,
            key=spec.key,
            completer=_resolve_handler(spec.completer, plugin_dir) if spec.completer else None,
        )
        for name, spec in commands.items()
    }
    post_user_turn = None
    if model.hooks.post_user_turn is not None:
        from fast_agent.plugins.models import PluginPostUserTurnSpec

        post_user_turn = PluginPostUserTurnSpec(
            plugin_name=model.name,
            handler=_resolve_handler(model.hooks.post_user_turn, plugin_dir),
        )

    tool_call_review = None
    if model.hooks.tool_call_review is not None:
        tool_call_review = PluginToolCallReviewSpec(
            plugin_name=model.name,
            handler=_resolve_handler(model.hooks.tool_call_review, plugin_dir),
        )

    tools: dict[str, PluginToolSpec] = {}
    for raw_tool_name, tool_model in model.tools.items():
        tool_name = raw_tool_name.strip()
        if not tool_name:
            raise AgentConfigError(
                "Plugin tool name must not be empty",
                f"Manifest: {manifest_path}",
            )
        tools[tool_name] = PluginToolSpec(
            plugin_name=model.name,
            name=tool_name,
            description=tool_model.description,
            handler=_resolve_handler(tool_model.handler, plugin_dir),
        )

    return PluginManifest(
        schema_version=model.schema_version,
        name=model.name,
        version=model.version,
        description=model.description,
        commands=commands,
        post_user_turn=post_user_turn,
        path=manifest_path,
        tool_call_review=tool_call_review,
        tools=tools,
        tools_enabled=model.tools_enabled,
    )


def _resolve_handler(handler: str, plugin_dir: Path) -> str:
    module, separator, func = handler.rpartition(":")
    if not separator:
        return handler
    module_path = Path(module)
    if module_path.is_absolute():
        raise AgentConfigError(f"Plugin handler must be relative to plugin root: {handler}")
    plugin_root = plugin_dir.resolve()
    resolved = (plugin_root / module_path).resolve()
    try:
        resolved.relative_to(plugin_root)
    except ValueError as exc:
        raise AgentConfigError(f"Plugin handler escapes plugin root: {handler}") from exc
    return f"{resolved.as_posix()}:{func}"

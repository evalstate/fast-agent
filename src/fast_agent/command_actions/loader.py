"""Dynamic loader for plugin command action handlers."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, cast

from fast_agent.core.exceptions import AgentConfigError
from fast_agent.tools.python_file_loader import (
    PythonCallableLoadMessages,
    load_callable_from_file_spec,
    parse_callable_file_spec,
)

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.command_actions.models import (
        PluginCommandActionFunction,
        PluginCommandCompletionFunction,
    )


def _load_async_plugin_callable(
    spec: str,
    *,
    base_path: Path | None,
    kind: str,
) -> object:
    label = f"Command {kind}"
    invalid_spec = (
        f"Invalid command {kind} handler '{{spec}}'. Expected format: 'module.py:function_name'"
    )
    func = load_callable_from_file_spec(
        spec,
        base_path=base_path,
        module_name_prefix=f"_plugin_command_{kind}",
        messages=PythonCallableLoadMessages(
            invalid_spec=invalid_spec,
            module_not_found=f"{label} module file not found for '{{spec}}'",
            module_spec_failed=f"Failed to create module spec for command {kind} '{{spec}}'",
            import_failed=f"Failed to import command {kind} module for '{{spec}}'",
            callable_not_found=f"{label} function '{{func_name}}' not found for '{{spec}}'",
            not_callable=f"{label} target '{{func_name}}' is not callable for '{{spec}}'",
        ),
        register_module=True,
    )
    if not inspect.iscoroutinefunction(func):
        parsed_spec = parse_callable_file_spec(spec, invalid_message=invalid_spec)
        func_name = getattr(func, "__name__", parsed_spec.callable_name)
        raise AgentConfigError(f"{label} function '{func_name}' must be async")
    return func


def load_plugin_command_action_function(
    spec: str,
    base_path: Path | None = None,
) -> PluginCommandActionFunction:
    """Load an async command action function from ``path.py:function``."""
    return cast(
        "PluginCommandActionFunction",
        _load_async_plugin_callable(spec, base_path=base_path, kind="action"),
    )


def load_plugin_command_completion_function(
    spec: str,
    base_path: Path | None = None,
) -> PluginCommandCompletionFunction:
    """Load an async command completion function from ``path.py:function``."""
    return cast(
        "PluginCommandCompletionFunction",
        _load_async_plugin_callable(spec, base_path=base_path, kind="completion"),
    )

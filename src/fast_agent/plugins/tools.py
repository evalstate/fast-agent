"""Loading and wrapping runtime tools contributed by fast-agent plugins."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_type_hints

from fast_agent.plugins.models import PluginToolContext, PluginToolSpec
from fast_agent.tools.function_tool_loader import DefaultFunctionTool, build_default_function_tool
from fast_agent.tools.python_file_loader import (
    PythonCallableLoadMessages,
    load_callable_from_file_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable


def load_plugin_tool_callable(
    spec: PluginToolSpec,
    *,
    force_reload: bool = False,
) -> Callable[..., Any]:
    """Load a plugin tool handler callable from its resolved file spec."""
    if force_reload:
        module_path_str, sep, _ = spec.handler.rpartition(":")
        if sep and module_path_str:
            with suppress(OSError, ValueError):
                pyc_path = Path(importlib.util.cache_from_source(module_path_str))
                if pyc_path.is_file():
                    pyc_path.unlink()
        importlib.invalidate_caches()
    return load_callable_from_file_spec(
        spec.handler,
        module_name_prefix="_plugin_tool",
        messages=PythonCallableLoadMessages(
            invalid_spec="Invalid plugin tool handler '{spec}'. Expected 'module.py:function'",
            module_not_found="Plugin tool module file not found for '{spec}'",
            module_spec_failed="Failed to create module spec for plugin tool handler '{spec}'",
            import_failed="Failed to import plugin tool module for '{spec}'",
            callable_not_found="Plugin tool function '{func_name}' not found for '{spec}'",
            not_callable="Plugin tool target '{func_name}' is not callable for '{spec}'",
        ),
    )


def _accepts_plugin_tool_context(sig: inspect.Signature) -> bool:
    params = list(sig.parameters.values())
    if not params:
        return False
    first = params[0]
    if first.kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        return False
    if first.name == "ctx":
        return True
    annotation = first.annotation
    if annotation is PluginToolContext:
        return True
    if isinstance(annotation, str):
        cleaned = annotation.strip()
        return cleaned == "PluginToolContext" or cleaned.endswith(".PluginToolContext")
    return False


def _resolve_public_hints(
    fn: Callable[..., Any],
    *,
    skip_param: str,
) -> dict[str, Any]:
    """Resolve type hints for public parameters without letting a TYPE_CHECKING-only ctx break them."""
    try:
        hints = get_type_hints(fn, include_extras=True)
        hints.pop(skip_param, None)
        return hints
    except Exception:
        pass

    raw_annotations = getattr(fn, "__annotations__", None)
    if not isinstance(raw_annotations, dict):
        return {}
    globalns = getattr(fn, "__globals__", {})
    resolved: dict[str, Any] = {}
    for name, annotation in raw_annotations.items():
        if name == skip_param:
            continue
        if isinstance(annotation, str):
            try:
                resolved[name] = eval(annotation, globalns)
            except Exception:
                resolved[name] = annotation
        else:
            resolved[name] = annotation
    return resolved


def build_plugin_function_tool(
    spec: PluginToolSpec,
    *,
    context_factory: Callable[[], PluginToolContext],
    force_reload: bool = False,
) -> DefaultFunctionTool:
    """Wrap a plugin tool callable as a FastMCP FunctionTool.

    If the handler's first parameter is ``ctx`` or annotated as ``PluginToolContext``,
    the live context is injected automatically and omitted from the public tool schema
    and PTC Python stub. Sync handlers stay synchronous so callers can offload them
    off the event loop; clones never inherit parent-bound plugin closures.
    """
    handler = load_plugin_tool_callable(spec, force_reload=force_reload)
    sig = inspect.signature(handler)
    description = spec.description or inspect.getdoc(handler)
    metadata: dict[str, Any] = {
        "fast_agent": {
            "plugin": spec.plugin_name,
            "inherit_to_clone": False,
        }
    }

    if not _accepts_plugin_tool_context(sig):
        return build_default_function_tool(
            handler,
            name=spec.name,
            description=description,
            metadata=metadata,
        )

    params = list(sig.parameters.values())
    hints = _resolve_public_hints(handler, skip_param=params[0].name)
    public_params: list[inspect.Parameter] = []
    public_annotations: dict[str, Any] = {}
    for param in params[1:]:
        resolved = hints.get(param.name, param.annotation)
        if resolved is not inspect.Parameter.empty:
            public_annotations[param.name] = resolved
            param = param.replace(annotation=resolved)
        public_params.append(param)

    return_annotation = hints.get("return", sig.return_annotation)
    if return_annotation is not inspect.Signature.empty:
        public_annotations["return"] = return_annotation

    if inspect.iscoroutinefunction(handler):

        async def _wrapper(*args: Any, **kwargs: Any) -> Any:
            return await handler(context_factory(), *args, **kwargs)
    else:

        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            return handler(context_factory(), *args, **kwargs)

    _wrapper.__name__ = spec.name
    _wrapper.__qualname__ = spec.name
    _wrapper.__doc__ = description
    _wrapper.__annotations__ = public_annotations
    cast("Any", _wrapper).__signature__ = sig.replace(
        parameters=public_params,
        return_annotation=return_annotation,
    )

    return build_default_function_tool(
        _wrapper,
        name=spec.name,
        description=description,
        metadata=metadata,
    )


__all__ = [
    "PluginToolContext",
    "PluginToolSpec",
    "build_plugin_function_tool",
    "load_plugin_tool_callable",
]

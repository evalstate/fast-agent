"""Loading and wrapping runtime tools contributed by fast-agent plugins."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_type_hints

from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.exit_status import block_fast_exit
from fast_agent.plugins.models import PluginToolContext, PluginToolSpec
from fast_agent.tools.function_tool_loader import DefaultFunctionTool, build_default_function_tool
from fast_agent.tools.python_file_loader import (
    PythonCallableLoadMessages,
    parse_callable_file_spec,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from types import ModuleType

_MISSING = object()

_PLUGIN_TOOL_LOAD_MESSAGES = PythonCallableLoadMessages(
    invalid_spec="Invalid plugin tool handler '{spec}'. Expected 'module.py:function'",
    module_not_found="Plugin tool module file not found for '{spec}'",
    module_spec_failed="Failed to create module spec for plugin tool handler '{spec}'",
    import_failed="Failed to import plugin tool module for '{spec}'",
    callable_not_found="Plugin tool function '{func_name}' not found for '{spec}'",
    not_callable="Plugin tool target '{func_name}' is not callable for '{spec}'",
)

_PLUGIN_TOOL_MODULE_CACHE: dict[Path, ModuleType] = {}


def _resolve_plugin_module_path(module_path_text: str) -> Path:
    module_path = Path(module_path_text)
    if not module_path.is_absolute():
        return (Path.cwd() / module_path).resolve()
    return module_path.resolve()


def _plugin_tool_module_name(module_path: Path) -> str:
    digest = hashlib.sha256(str(module_path).encode("utf-8")).hexdigest()[:16]
    return f"_plugin_tool_{module_path.stem}_{digest}"


def _invalidate_module_path(module_path: Path) -> None:
    with suppress(OSError, ValueError):
        pyc_path = Path(importlib.util.cache_from_source(str(module_path)))
        if pyc_path.is_file():
            pyc_path.unlink()
    _PLUGIN_TOOL_MODULE_CACHE.pop(module_path, None)
    sys.modules.pop(_plugin_tool_module_name(module_path), None)


def invalidate_plugin_tool_modules(specs: Iterable[PluginToolSpec]) -> None:
    """Drop cached plugin tool modules and bytecode for the given tool specs."""
    invalidated = False
    for spec in specs:
        module_path_str, sep, _ = spec.handler.rpartition(":")
        if sep and module_path_str.strip():
            _invalidate_module_path(_resolve_plugin_module_path(module_path_str.strip()))
            invalidated = True
    if invalidated:
        importlib.invalidate_caches()


def _load_plugin_tool_module(module_path: Path, *, raw_spec: str) -> ModuleType:
    block_fast_exit("python.plugin")
    cached = _PLUGIN_TOOL_MODULE_CACHE.get(module_path)
    if cached is not None:
        return cached

    if not module_path.exists():
        raise AgentConfigError(
            _PLUGIN_TOOL_LOAD_MESSAGES.module_not_found.format(spec=raw_spec),
            f"Resolved path: {module_path}",
        )

    module_name = _plugin_tool_module_name(module_path)
    spec_obj = importlib.util.spec_from_file_location(module_name, module_path)
    if spec_obj is None or spec_obj.loader is None:
        raise AgentConfigError(
            _PLUGIN_TOOL_LOAD_MESSAGES.module_spec_failed.format(spec=raw_spec),
            f"Resolved path: {module_path}",
        )

    module = importlib.util.module_from_spec(spec_obj)
    # Decorators and postponed annotations resolve types through sys.modules.
    sys.modules[module_name] = module
    try:
        spec_obj.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise AgentConfigError(
            _PLUGIN_TOOL_LOAD_MESSAGES.import_failed.format(spec=raw_spec),
            str(exc),
        ) from exc

    _PLUGIN_TOOL_MODULE_CACHE[module_path] = module
    return module


def load_plugin_tool_callable(
    spec: PluginToolSpec,
    *,
    force_reload: bool = False,
) -> Callable[..., Any]:
    """Load a plugin tool handler callable from its resolved file spec."""
    parsed_spec = parse_callable_file_spec(
        spec.handler,
        invalid_message=_PLUGIN_TOOL_LOAD_MESSAGES.invalid_spec,
    )
    module_path = _resolve_plugin_module_path(parsed_spec.module_path_text)
    if force_reload:
        _invalidate_module_path(module_path)
        importlib.invalidate_caches()

    module = _load_plugin_tool_module(module_path, raw_spec=spec.handler)
    func = getattr(module, parsed_spec.callable_name, _MISSING)
    if func is _MISSING:
        raise AgentConfigError(
            _PLUGIN_TOOL_LOAD_MESSAGES.callable_not_found.format(
                func_name=parsed_spec.callable_name,
                spec=spec.handler,
            ),
            f"Module path: {module_path}",
        )
    if not callable(func):
        raise AgentConfigError(
            _PLUGIN_TOOL_LOAD_MESSAGES.not_callable.format(
                func_name=parsed_spec.callable_name,
                spec=spec.handler,
            ),
            f"Module path: {module_path}",
        )
    return func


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
    "invalidate_plugin_tool_modules",
    "load_plugin_tool_callable",
]

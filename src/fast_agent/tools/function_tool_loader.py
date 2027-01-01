"""
Dynamic function tool loader.

Loads Python functions from files for use as native FastMCP tools.
Supports both direct callables and string specs like "module.py:function_name".
"""

import inspect
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import partial, wraps
from pathlib import Path
from types import NoneType, UnionType
from typing import (
    Any,
    Final,
    Protocol,
    TypeAlias,
    Union,
    cast,
    get_args,
    get_origin,
    runtime_checkable,
)

from fastmcp.tools import FunctionTool, ToolResult

from fast_agent.agents.agent_types import ScopedFunctionToolConfig
from fast_agent.constants import FAST_AGENT_PTC_VALUE
from fast_agent.core.logging.logger import get_logger
from fast_agent.tools.function_tool_config import FunctionToolSpec
from fast_agent.tools.invocation_context import (
    get_local_tool_invocation_context,
    is_programmatic_tool_call,
)
from fast_agent.tools.python_file_loader import (
    PythonCallableLoadMessages,
    load_callable_from_file_spec,
)

logger = get_logger(__name__)


@runtime_checkable
class _FastToolMetadataCallable(Protocol):
    _fast_tool_name: str | None
    _fast_tool_description: str | None

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


FunctionToolConfig: TypeAlias = (
    Callable[..., Any] | str | ScopedFunctionToolConfig | FunctionToolSpec
)


def _set_signature(wrapper: Callable[..., Any], source: Callable[..., Any]) -> None:
    signature = inspect.signature(source)
    signature_wrapper = cast("Any", wrapper)
    signature_wrapper.__signature__ = signature
    if isinstance(source, partial) or not inspect.isroutine(source):
        with suppress(NameError, TypeError):
            # Resolve string annotations in the callable's own module, not this one.
            signature = inspect.signature(source, eval_str=True)
        signature = _without_bound_keywords(signature, source)
        signature_wrapper.__signature__ = signature
        _describe_callable_object(signature_wrapper, source, signature)
        return
    if getattr(source, "__annotate__", None) is None and source.__annotations__:
        wrapper.__annotations__ = dict(source.__annotations__)


def _without_bound_keywords(
    signature: inspect.Signature, source: Callable[..., Any]
) -> inspect.Signature:
    """Drop parameters a ``functools.partial`` binds by keyword. Python leaves them
    overridable with the bound value as default, which would put that value in the tool
    schema and let the model replace it."""
    bound: set[str] = set()
    target: Any = source
    while isinstance(target, partial):
        bound.update(target.keywords)
        target = target.func
    if not bound:
        return signature
    return signature.replace(
        parameters=[p for name, p in signature.parameters.items() if name not in bound]
    )


def _describe_callable_object(
    wrapper: Any, source: Callable[..., Any], signature: inspect.Signature
) -> None:
    """Name, document and annotate ``wrapper`` for a ``functools.partial`` or callable
    instance the way FastMCP does; ``functools.wraps`` finds none of this on them."""
    annotations = {
        name: parameter.annotation
        for name, parameter in signature.parameters.items()
        if parameter.annotation is not inspect.Parameter.empty
    }
    if signature.return_annotation is not inspect.Signature.empty:
        annotations["return"] = signature.return_annotation
    wrapper.__annotations__ = annotations

    target: Any = source
    while isinstance(target, partial):
        target = target.func
    if inspect.isroutine(target) or inspect.isclass(target):
        wrapper.__name__ = target.__name__
        wrapper.__doc__ = target.__doc__
    else:
        wrapper.__name__ = type(target).__name__
        wrapper.__doc__ = type(target).__doc__ or target.__call__.__doc__
    wrapper.__qualname__ = wrapper.__name__


_NOT_JSON: Final = object()


def _json_value(value: object) -> object:
    """``value`` as plain JSON data, with int/float/str subclasses such as enums reduced to
    their base type; ``_NOT_JSON`` for anything else."""
    match value:
        case None | bool():
            return value
        case int():
            return int(value)
        case float():
            return float(value)
        case str():
            return str.__str__(value)
        case list():
            items = [_json_value(item) for item in value]
            return _NOT_JSON if any(item is _NOT_JSON for item in items) else items
        case dict() if all(isinstance(key, str) for key in value):
            entries = {str.__str__(key): _json_value(item) for key, item in value.items()}
            return _NOT_JSON if any(item is _NOT_JSON for item in entries.values()) else entries
    return _NOT_JSON


def _program_value_meta(raw: Any) -> dict[str, Any] | None:
    """Give a programmatic (PTC) call the raw return, so sandbox code gets ``137``, not ``"137"``.

    A ``str`` return keeps the text path, where JSON text is parsed for sandbox code.
    """
    invocation = get_local_tool_invocation_context()
    if (
        isinstance(raw, str)
        or invocation is None
        or not is_programmatic_tool_call(invocation.tool_use_id)
    ):
        return None
    try:
        value = _json_value(raw)
    except RecursionError:  # a cyclic container; the text path reports it as before
        return None
    return None if value is _NOT_JSON else {FAST_AGENT_PTC_VALUE: value}


_SCALAR_SCHEMAS: Final = (
    (bool, "boolean"),
    (int, "integer"),
    (float, "number"),
    (NoneType, "null"),
    (None, "null"),
)


def _program_value_schema(annotation: object, *, top: bool = True) -> dict[str, Any] | None:
    """JSON schema of the value sandbox code receives for a return ``annotation``, or None
    (``Any``) unless every such value passes through ``_program_value_meta`` as itself.

    Recognised: bool, int, float, None, ``list[T]``, ``dict[str, T]`` and unions of those, with
    ``str`` allowed below the top level; a top-level ``str`` is parsed when it holds JSON.
    Anything else, including ``Annotated`` (serializers change the schema, not the value) and
    unparameterised ``List``/``Dict``, is None. The schema is built here, not taken from
    pydantic, so it describes the raw value.
    """
    for scalar, schema_type in _SCALAR_SCHEMAS:
        if annotation is scalar:
            return {"type": schema_type}
    if annotation is str:
        return None if top else {"type": "string"}
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Union or origin is UnionType:
        members = [_program_value_schema(arg, top=top) for arg in args]
        return None if None in members else {"anyOf": members}
    if origin is list and len(args) == 1:
        items = _program_value_schema(args[0], top=False)
        return None if items is None else {"type": "array", "items": items}
    if origin is dict and len(args) == 2 and args[0] is str:
        values = _program_value_schema(args[1], top=False)
        return None if values is None else {"type": "object", "additionalProperties": values}
    return None


@dataclass(slots=True)
class _ProgramValuePolicy:
    """Whether calls hand PTC code their raw return; set once the return type is classified,
    so only tools with a narrowed stub change what PTC code receives."""

    attach: bool = False


def _as_default_tool_result(raw: Any, policy: _ProgramValuePolicy) -> ToolResult:
    if isinstance(raw, ToolResult):
        return raw
    if raw is None:
        return ToolResult(content=[])
    return ToolResult(content=raw, meta=_program_value_meta(raw) if policy.attach else None)


class DefaultFunctionTool(FunctionTool):
    """A function tool with fast-agent's text-only result policy."""

    program_returns: dict[str, Any] | None = None
    """JSON schema of the value programmatic (PTC) calls receive, when the return annotation
    guarantees it (see ``_program_value_schema``); None means ``Any``."""


def _wrap_default_tool_result(
    fn: Callable[..., Any], policy: _ProgramValuePolicy
) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(fn):

        @wraps(fn)
        async def async_wrapped(*args: Any, **kwargs: Any) -> ToolResult:
            raw = await fn(*args, **kwargs)
            return _as_default_tool_result(raw, policy)

        _set_signature(async_wrapped, fn)
        return async_wrapped

    @wraps(fn)
    def sync_wrapped(*args: Any, **kwargs: Any) -> ToolResult | Any:
        raw = fn(*args, **kwargs)
        if inspect.isawaitable(raw):

            async def await_and_wrap() -> ToolResult:
                awaited = await raw
                return _as_default_tool_result(awaited, policy)

            return await_and_wrap()
        return _as_default_tool_result(raw, policy)

    _set_signature(sync_wrapped, fn)
    return sync_wrapped


def build_default_function_tool(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DefaultFunctionTool:
    """
    Build a FastMCP FunctionTool with fast-agent's text-only-by-default policy.

    Plain callable return values are wrapped as ``ToolResult(content=...)`` so FastMCP
    preserves normal content rendering while suppressing implicit structured output.
    Explicit ``ToolResult`` returns pass through unchanged.
    """
    policy = _ProgramValuePolicy()
    wrapped = _wrap_default_tool_result(fn, policy)
    tool = DefaultFunctionTool.from_function(
        wrapped,
        name=name,
        description=description,
        output_schema=None,
    )
    assert isinstance(tool, DefaultFunctionTool)  # from_function builds ``cls``
    tool.program_returns = _program_value_schema(tool.return_type)
    policy.attach = tool.program_returns is not None
    if metadata:
        current_meta = dict(tool.meta or {})
        current_meta.update(metadata)
        tool.meta = current_meta
    return tool


def load_function_from_spec(spec: str, base_path: Path | None = None) -> Callable[..., Any]:
    """
    Load a Python function from a spec string.

    Args:
        spec: A string in the format "module.py:function_name" or "path/to/module.py:function_name"
        base_path: Optional base path for resolving relative module paths.
                   If None, uses current working directory.

    Returns:
        The loaded callable function.

    Raises:
        AgentConfigError: If the spec format is invalid or the tool cannot be loaded.
    """
    return load_callable_from_file_spec(
        spec,
        base_path=base_path,
        module_name_prefix="_function_tool",
        messages=PythonCallableLoadMessages(
            invalid_spec=(
                "Invalid function tool spec '{spec}'. Expected format: 'module.py:function_name'"
            ),
            module_not_found="Function tool module file not found for '{spec}'",
            module_spec_failed="Failed to create module spec for '{spec}'",
            import_failed="Failed to import function tool module for '{spec}'",
            callable_not_found="Function '{func_name}' not found for '{spec}'",
            not_callable="Function '{func_name}' is not callable for '{spec}'",
        ),
    )


def load_function_tools(
    tools_config: list[FunctionToolConfig] | None,
    base_path: Path | None = None,
) -> list[FunctionTool]:
    """
    Load function tools from a config list.

    Args:
        tools_config: List of either:
            - Callable functions (used directly)
            - String specs like "module.py:function_name" (loaded dynamically)
        base_path: Base path for resolving relative module paths in string specs.

    Returns:
        List of native FunctionTool objects ready for use with an agent.
    """
    if not tools_config:
        return []

    result: list[FunctionTool] = []
    for tool_spec in tools_config:
        try:
            tool = _function_tool_from_config(tool_spec, base_path)
            if tool is None:
                logger.warning(f"Skipping invalid function tool config: {tool_spec}")
                continue
            result.append(tool)
        except Exception as exc:
            logger.error(f"Failed to load function tool '{tool_spec}': {exc}")
            raise

    return result


def _function_tool_from_config(
    tool_spec: FunctionToolConfig,
    base_path: Path | None,
) -> FunctionTool | None:
    if isinstance(tool_spec, ScopedFunctionToolConfig):
        return build_default_function_tool(
            tool_spec.function,
            name=tool_spec.name,
            description=tool_spec.description,
        )

    if isinstance(tool_spec, str):
        return build_default_function_tool(load_function_from_spec(tool_spec, base_path))

    if isinstance(tool_spec, FunctionToolSpec):
        return build_default_function_tool(
            load_function_from_spec(tool_spec.entrypoint, base_path),
            metadata=tool_spec.metadata(),
        )

    if isinstance(tool_spec, _FastToolMetadataCallable):
        return build_default_function_tool(
            tool_spec,
            name=tool_spec._fast_tool_name,
            description=tool_spec._fast_tool_description,
        )

    if callable(tool_spec):
        return build_default_function_tool(tool_spec)

    return None

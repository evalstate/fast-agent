"""Expose the classic toolbar without loading it for shared Live status helpers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fast_agent.ui.prompt.status_bar.renderer import (
        ShellToolbarState,
        ToolbarRenderCache,
        ToolbarRenderResult,
        active_process_count,
        render_input_toolbar,
        resolve_active_llm,
        resolve_cache_warmer,
    )

__all__ = [
    "ShellToolbarState",
    "ToolbarRenderCache",
    "ToolbarRenderResult",
    "active_process_count",
    "render_input_toolbar",
    "resolve_active_llm",
    "resolve_cache_warmer",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    from fast_agent.ui.prompt.status_bar import renderer

    return getattr(renderer, name)

"""UI utilities and primitives for interactive console features.

Design goals:
- Keep import side-effects minimal to avoid circular imports.
- Make primitives easy to access with lazy attribute loading.
"""

from typing import Any

__all__ = ["ElicitationForm", "form_dialog", "show_simple_elicitation_form"]


def __getattr__(name: str) -> Any:
    """Load forms only when requested to keep CLI imports lightweight."""
    if name in __all__:
        from fast_agent.ui import elicitation_form

        return getattr(elicitation_form, name)
    raise AttributeError(name)

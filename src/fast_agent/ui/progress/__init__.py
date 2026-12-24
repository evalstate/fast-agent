"""Keep the shared process polling helpers independent of the progress display."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fast_agent.ui.progress.display import RichProgressDisplay

__all__ = ["RichProgressDisplay"]


def __getattr__(name: str):
    if name == "RichProgressDisplay":
        from fast_agent.ui.progress.display import RichProgressDisplay

        return RichProgressDisplay
    raise AttributeError(name)

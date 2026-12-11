"""Compare transcript focus cues on sample data: uv run scripts/transcript_selection_demo.py.

Alt+T cycles treatments without moving focus. Use ↑/↓ to move, Enter to expand,
and Esc or the footer to return to the prompt. No saved session or API key needed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.binding import Binding
from textual.widgets import Static

from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from textual.app import ComposeResult
    from textual.binding import BindingType

MODES = ("current", "tint", "rail", "both")


class SelectionDemo(WorkbenchApp):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("alt+t", "cycle_treatment", priority=True, show=False),
    ]
    CSS = """
    #comparison { height: 1; color: ansi_cyan; }
    /* Reserve the rail column so stepping between cards doesn't reflow the text. */
    #transcript-scroll.rail ExpandableCard, #transcript-scroll.both ExpandableCard {
        padding-left: 1;
    }
    #transcript-scroll.rail ExpandableCard:focus, #transcript-scroll.both ExpandableCard:focus {
        padding-left: 0;
        border-left: wide ansi_cyan;
    }
    #transcript-scroll.tint ExpandableCard:focus { border-left: none; }
    #transcript-scroll.tint ExpandableCard:focus, #transcript-scroll.tint ExpandableCard:focus Static,
    #transcript-scroll.both ExpandableCard:focus, #transcript-scroll.both ExpandableCard:focus Static {
        background: #272b36;
    }
    #transcript-scroll.light.tint ExpandableCard:focus, #transcript-scroll.light.tint ExpandableCard:focus Static,
    #transcript-scroll.light.both ExpandableCard:focus, #transcript-scroll.light.both ExpandableCard:focus Static {
        background: #e1e6ee;
    }
    """
    treatment = 0

    def compose(self) -> ComposeResult:
        yield Static(id="comparison", markup=False)
        yield from super().compose()

    def on_mount(self) -> None:
        self._show_treatment()
        self.call_after_refresh(self.action_focus_expandable_edge, first=False)

    def _show_treatment(self) -> None:
        scroll = self.query_one("#transcript-scroll")
        scroll.set_class(self.theme == "ansi-light", "light")
        mode = MODES[self.treatment]
        for name in MODES:
            scroll.set_class(name == mode, name)
        self.query_one("#comparison", Static).update(
            f" Alt+T: {mode} ({self.treatment + 1}/4)  ·  ↑↓ move  ·  Enter expand  ·  Esc prompt"
        )

    def action_cycle_treatment(self) -> None:
        self.treatment = (self.treatment + 1) % len(MODES)
        self._show_treatment()


def build_demo() -> SelectionDemo:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    for request, filename, result in (
        ("Check the project configuration.", "pyproject.toml", "Found the test configuration."),
        ("Find the rendering tests.", "test_renderers.py", "Found the transcript tests."),
        ("Check the worktree.", "notes.txt", "No pending notes."),
    ):
        reducer.begin_turn(request, agent_name="demo")
        reducer.start_tool_call("read_file", {"path": filename}, tool_use_id=filename)
        reducer.finish_tool_call(filename, result_text=f"Contents of {filename}")
        reducer.finalize_prose(result, agent_name="demo")
        reducer.end_turn()
    app = SelectionDemo(store=store, reducer=reducer, default_agent="demo")
    app.disclosure = "minimal"
    return app


if __name__ == "__main__":
    build_demo().run()

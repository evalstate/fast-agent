"""Parametrized keybinding contract tests across all live TUI interactive sheets.

Covers:
1. Boundary normalization (`textual_key_to_input_event`, `is_space_event`, `detail_scroll_delta`).
2. `ctrl_c` closes every sheet immediately (including mid-filter and from every sub-mode).
3. `ctrl_d` closes every sheet when empty, and deletes right / stays open when text/filter is non-empty.
4. `McpServerSheet` detail view scrolls on BOTH `TextEvent(" ")` and `KeyEvent("space")`.
5. `shift_up`/`shift_down` (+ `alt_up`/`alt_down`, `ctrl_up`/`ctrl_down`, `shift_pageup`/`shift_pagedown`,
   `alt_pageup`/`alt_pagedown`) scroll detail in every sheet with a detail pane.
6. `ctrl_w` deletes word backward in every filterable sheet.
7. `?` toggles detail only when query is empty (appending `?` mid-filter), while `f1` always toggles detail.
8. Unknown keys return `SheetStep()` (consumed=True, not `None`) across all sheets.
9. `ToolReviewSheet` `home`/`end` navigation and note-mode `ctrl_c`/`ctrl_d` semantics.
10. Footer hint accuracy (no stale `Alt+↑↓` detail hints; `Shift+↑↓` shown with detail).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import Tool
from rich.cells import cell_len
from rich.console import Console

from fast_agent.a2a.remote_agent import A2ADiagnostics
from fast_agent.commands.handlers.a2a import A2AAgentSummary
from fast_agent.commands.tool_summaries import ToolsListing, ToolSummary
from fast_agent.human_input.tool_review_prompt import (
    ToolReviewItem,
    ToolReviewRequest,
    ToolReviewSessionRules,
)
from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.events_extension import EventDescriptor
from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest
from fast_agent.plugins.models import PluginToolCall
from fast_agent.ptc.helper_history import HelperCell, HelperHistory
from fast_agent.tools.tool_surface import SurfaceTool, ToolExposure, ToolSurface
from fast_agent.ui.live.a2a_sheet import A2AAgentSheet
from fast_agent.ui.live.composer_sheets import HistorySearchSheet, QueueSheet
from fast_agent.ui.live.find_file_sheet import FindFileSheet
from fast_agent.ui.live.helpers_sheet import HelpersSheet
from fast_agent.ui.live.image_gen_sheet import ImageGenSheet
from fast_agent.ui.live.model import (
    ElicitationFieldSpec,
    ElicitationResponsePayload,
    ElicitationSheetRequest,
    QueuedInputMessage,
)
from fast_agent.ui.live.model_picker_sheet import ModelPickerSheet
from fast_agent.ui.live.oauth_sheet import OAuthCallbackSheet
from fast_agent.ui.live.picker_sheets import (
    EventsPickerSheet,
    McpServerSheet,
    ToolCapabilitySheet,
)
from fast_agent.ui.live.review_sheet import ToolReviewSheet
from fast_agent.ui.live.sheet_host import (
    ElicitationInteractiveSheet,
    InteractiveSheet,
    KeyEvent,
    ListItem,
    ListSheet,
    SheetHost,
    SheetStep,
    TextEvent,
    TextSheet,
    apply_single_line_edit_key,
    detail_scroll_delta,
    is_space_event,
    layout_frame,
)
from fast_agent.ui.live.sheets import textual_key_to_input_event
from fast_agent.ui.live.skill_sheet import SkillCapabilitySheet
from fast_agent.ui.model_picker_common import (
    ModelPickerSnapshot,
    ProviderOption,
)
from fast_agent.ui.model_picker_state import ModelPickerController
from fast_agent.ui.prompt.path_index import PathIndex
from fast_agent.ui.skill_capabilities import (
    InstalledSkillEntry,
    InstalledSkillGroup,
    SkillCapabilityModel,
    SkillRegistryEntry,
)
from fast_agent.ui.tool_capabilities import build_tool_capability_model

if TYPE_CHECKING:
    from pathlib import Path

# ---------------------------------------------------------------------------
# Minimal, fast sheet factories (all 12 sheets)
# ---------------------------------------------------------------------------


def _make_list_sheet() -> ListSheet[str]:
    return ListSheet(
        "Pick item",
        [
            ListItem(key="alpha", label="alpha", value="alpha"),
            ListItem(key="beta", label="beta", value="beta"),
            ListItem(key="gamma", label="gamma", value="gamma"),
        ],
        allow_cancel=True,
    )


def _make_text_sheet() -> TextSheet:
    return TextSheet("Enter value", default="", allow_empty=True)


def _make_elicitation_sheet() -> ElicitationInteractiveSheet:
    req = ElicitationSheetRequest(
        request_id="req-1",
        server_name="github",
        agent_name="dev",
        message="Provide details",
        mode="form",
        fields=[
            ElicitationFieldSpec(name="title", title="Title", kind="string", required=True),
            ElicitationFieldSpec(name="flag", title="Flag", kind="boolean", default=False),
        ],
    )
    return ElicitationInteractiveSheet(req)


def _make_oauth_sheet() -> OAuthCallbackSheet:
    req = OAuthCallbackPromptRequest(
        server_name="github",
        authorization_url="https://example.com/oauth/authorize",
        redirect_uri="http://127.0.0.1:8765/callback",
        abort_event=None,
        reason="paste callback",
    )
    return OAuthCallbackSheet(req)


def _make_find_file_sheet(tmp_path: Path) -> FindFileSheet:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    f1 = src / "alpha.py"
    f1.write_text("\n".join(f"line_{i} = {i}" for i in range(1, 35)) + "\n")
    f2 = src / "beta.py"
    f2.write_text("\n".join(f"beta_{i} = {i}" for i in range(1, 35)) + "\n")
    idx = PathIndex(tmp_path)
    idx.refresh_sync()
    return FindFileSheet(idx)


def _make_history_sheet() -> HistorySearchSheet:
    long_prompt = "\n".join(f"prompt line {i}" for i in range(1, 30))
    return HistorySearchSheet(["hello world", "second prompt", long_prompt])


def _make_queue_sheet() -> QueueSheet:
    long_msg = "\n".join(f"queued line {i}" for i in range(1, 30))
    items = [
        QueuedInputMessage(queue_id="q1", text=long_msg, source="user", sender=None),
        QueuedInputMessage(queue_id="q2", text="follow up", source="user", sender=None),
    ]
    return QueueSheet(items)


def _make_review_sheet(tmp_path: Path) -> ToolReviewSheet:
    long_cmd = " && ".join(f"echo step_{i}" for i in range(1, 40))
    items = (
        ToolReviewItem(
            call=PluginToolCall(
                id="c1",
                name="execute",
                arguments={"command": long_cmd},
                server_name=None,
            )
        ),
        ToolReviewItem(
            call=PluginToolCall(
                id="c2",
                name="read_file",
                arguments={"path": "README.md"},
                server_name=None,
            )
        ),
        ToolReviewItem(
            call=PluginToolCall(
                id="c3",
                name="write_file",
                arguments={"path": "out.txt"},
                server_name=None,
            )
        ),
    )
    req = ToolReviewRequest(plugin_name="guard", agent_name="dev", items=items)
    return ToolReviewSheet(req, rules=ToolReviewSessionRules(), cwd=tmp_path, no_color=True)


def _make_model_picker_sheet() -> ModelPickerSheet:
    provider = ProviderOption(
        provider=Provider.ANTHROPIC,
        active=True,
        credential_label="env",
        curated_entries=(
            CatalogModelEntry(
                alias="sonnet",
                model="anthropic.claude-sonnet-4-5",
                current=True,
                description="Balanced model\n" + "\n".join(f"detail {i}" for i in range(20)),
            ),
            CatalogModelEntry(
                alias="opus",
                model="anthropic.claude-opus-4-6",
                current=True,
                description="High-capability model",
            ),
        ),
    )
    snapshot = ModelPickerSnapshot(providers=(provider,), config_payload={})
    ctrl = ModelPickerController(snapshot, initial_provider="anthropic")
    return ModelPickerSheet(ctrl, agent_name="dev")


def _make_skill_sheet(tmp_path: Path) -> SkillCapabilitySheet:
    skill_dir = tmp_path / "pdf-reader"
    skill_dir.mkdir(exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    body = "\n".join(f"Skill line {i}" for i in range(1, 40))
    skill_file.write_text(f"---\nname: pdf-reader\ndescription: Read PDFs\n---\n{body}\n")
    entry = InstalledSkillEntry(
        name="pdf-reader",
        description="Read PDF files",
        body_preview=body,
        manifest_path=skill_file,
        skill_dir=skill_dir,
        group_key=".fast-agent/skills",
        is_managed_dir=True,
        active_for_agent=True,
        provenance_status="managed",
        source_origin="local",
        resource_dirs=(),
    )
    group = InstalledSkillGroup(
        key=".fast-agent/skills",
        kind="managed",
        directory=tmp_path,
        entries=(entry,),
    )
    reg = SkillRegistryEntry(
        key="default",
        display_name="Default",
        kind="marketplace",
        active=True,
    )
    model = SkillCapabilityModel(
        installed_groups=(group,),
        managed_directory=tmp_path,
        managed_directory_display=".fast-agent/skills",
        managed_source="default",
        has_agent_override=False,
        remote_env_warning=None,
        active_registry_url="https://example.com/skills",
        active_registry_display="example.com/skills",
        registries=(reg,),
        catalog_groups=(),
        catalog_loaded=True,
    )
    return SkillCapabilitySheet(model)


def _make_tool_capability_sheet() -> ToolCapabilitySheet:
    long_desc = "Execute code\n" + "\n".join(f"param detail line {i}" for i in range(1, 25))
    surface = ToolSurface(
        tools=(
            SurfaceTool(
                tool=Tool(name="exec_sandbox", description=long_desc, input_schema={}),
                exposure=ToolExposure.MODEL,
                context_tokens=500,
                direct_reason="code",
            ),
            SurfaceTool(
                tool=Tool(name="search_tools", description="Search tools", input_schema={}),
                exposure=ToolExposure.MODEL,
                context_tokens=200,
                direct_reason="search",
            ),
        )
    )
    listing = ToolsListing(
        model=[
            ToolSummary(
                name="exec_sandbox",
                title=None,
                description=long_desc,
                args=None,
                suffix="",
                template=None,
            ),
            ToolSummary(
                name="search_tools",
                title=None,
                description="Search tools",
                args=None,
                suffix="",
                template=None,
            ),
        ],
        programmatic=[],
        provider=[],
    )
    model = build_tool_capability_model(listing, surface=surface)
    return ToolCapabilitySheet(model)


class _DummyEventsManager:
    def subscriptions(self) -> list[Any]:
        return []

    def can_push(self, server_name: str) -> bool:
        del server_name
        return True

    async def subscribe(
        self,
        server_name: str,
        name: str,
        arguments: dict[str, object] | None = None,
        *,
        wake: bool = False,
        once: bool = False,
        min_poll_ms: int | None = None,
        origin: Any = "user",
    ) -> Any:
        del server_name, name, arguments, wake, once, min_poll_ms, origin
        return None

    async def unsubscribe(self, key: str) -> bool:
        del key
        return True

    async def set_wake(self, key: str, wake: bool) -> bool:
        del key, wake
        return True

    def poll_now(self, key: str) -> bool:
        del key
        return True


def _make_events_sheet() -> EventsPickerSheet:
    desc = EventDescriptor(
        name="issue.created",
        description="Fired when a GitHub issue is created",
        delivery=("push",),
    )
    return EventsPickerSheet(
        manager=_DummyEventsManager(),
        descriptors_by_server={"github": [desc]},
    )


def _make_mcp_sheet() -> McpServerSheet:
    status = ServerStatus(
        server_name="github",
        implementation_name="github-mcp",
        implementation_version="1.0.0",
        transport="http",
        is_connected=True,
        call_counts={"tools/call": 5, "tools/list": 1},
        ping_ok_count=1,
        ping_fail_count=0,
        last_call_at=datetime.now(timezone.utc),
    )
    return McpServerSheet({"github": status})


def _make_a2a_sheet() -> A2AAgentSheet:
    summary = A2AAgentSummary(
        name="researcher",
        card_resolved=True,
        ready=True,
        remote_title="Researcher",
        version="1.0",
        description="Research assistant",
        active_transport="JSONRPC",
        requested_transport="JSONRPC",
        selected_transport_class="JsonRpcTransport",
        url="https://agents.example.com/research",
        context_id=None,
        last_task_id=None,
        last_task_state=None,
        last_event_kind=None,
        done_count=0,
        pending_count=0,
        pending_task_ids=(),
        interfaces=(),
        skills_summary=("search",),
        raw_diagnostics=A2ADiagnostics(
            url="https://agents.example.com/research",
            transport="JSONRPC",
            remote_name="Researcher",
            context_id=None,
            current_task_id=None,
            last_task_state=None,
            last_event_kind=None,
            selected_transport_class="JsonRpcTransport",
        ),
    )
    return A2AAgentSheet([summary])


def _make_image_gen_sheet() -> ImageGenSheet:
    from fast_agent.tools.image_gen import ImageGenModelOption, ResolvedImageGenModel

    codex_res = ResolvedImageGenModel(backend="codexresponses", model="gpt-image-2.6-flare")
    openai_res = ResolvedImageGenModel(backend="openai", model="gpt-image-2.6-flare")
    opts = [
        ImageGenModelOption("auto", codex_res, "Codex OAuth", None, None),
        ImageGenModelOption(codex_res.spec, codex_res, "Codex OAuth", None, None),
        ImageGenModelOption(
            openai_res.spec,
            openai_res,
            None,
            "OPENAI_API_KEY is required for openai.* image generation.",
            "Set OPENAI_API_KEY.",
        ),
    ]
    return ImageGenSheet(
        options=opts,
        current_model=codex_res.spec,
        set_image_gen_fn=lambda _spec: codex_res,
    )


def _make_helpers_sheet() -> HelpersSheet:
    history = HelperHistory()
    history.native_saved(
        HelperCell(1, "test-model"),
        name="run",
        source="async def run(x: int) -> int:\n    return x * 2",
        signature="async run(x: int)",
        revision="a" * 64,
    )
    return HelpersSheet(lambda: history, session_helpers=True)


def _all_sheets(tmp_path: Path) -> list[tuple[str, InteractiveSheet[Any]]]:
    return [
        ("ListSheet", _make_list_sheet()),
        ("TextSheet", _make_text_sheet()),
        ("ElicitationInteractiveSheet", _make_elicitation_sheet()),
        ("OAuthCallbackSheet", _make_oauth_sheet()),
        ("FindFileSheet", _make_find_file_sheet(tmp_path)),
        ("HistorySearchSheet", _make_history_sheet()),
        ("QueueSheet", _make_queue_sheet()),
        ("ToolReviewSheet", _make_review_sheet(tmp_path)),
        ("ModelPickerSheet", _make_model_picker_sheet()),
        ("SkillCapabilitySheet", _make_skill_sheet(tmp_path)),
        ("ToolCapabilitySheet", _make_tool_capability_sheet()),
        ("HelpersSheet", _make_helpers_sheet()),
        ("EventsPickerSheet", _make_events_sheet()),
        ("McpServerSheet", _make_mcp_sheet()),
        ("A2AAgentSheet", _make_a2a_sheet()),
        ("ImageGenSheet", _make_image_gen_sheet()),
    ]


# ---------------------------------------------------------------------------
# 1. Boundary normalization tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("textual_key", "expected_name"),
    [
        ("shift+up", "shift_up"),
        ("shift+down", "shift_down"),
        ("shift+pageup", "shift_pageup"),
        ("shift+pagedown", "shift_pagedown"),
        ("ctrl+up", "ctrl_up"),
        ("ctrl+down", "ctrl_down"),
        ("alt+pageup", "alt_pageup"),
        ("alt+pagedown", "alt_pagedown"),
        ("f1", "f1"),
    ],
)
def test_textual_key_to_input_event_maps_detail_scroll_and_f1(
    textual_key: str,
    expected_name: str,
) -> None:
    from textual.events import Key

    fake_ev = Key(textual_key, None)
    result = textual_key_to_input_event(fake_ev)
    assert result == KeyEvent(expected_name)


def test_is_space_event_handles_both_key_and_text_events() -> None:
    assert is_space_event(KeyEvent("space")) is True
    assert is_space_event(TextEvent(" ")) is True
    assert is_space_event(TextEvent("  ")) is False
    assert is_space_event(KeyEvent("enter")) is False
    assert is_space_event(TextEvent("a")) is False


def test_detail_scroll_delta_primary_and_aliases() -> None:
    assert detail_scroll_delta(KeyEvent("shift_up")) == -3
    assert detail_scroll_delta(KeyEvent("alt_up")) == -3
    assert detail_scroll_delta(KeyEvent("ctrl_up")) == -3
    assert detail_scroll_delta(KeyEvent("shift_down")) == 3
    assert detail_scroll_delta(KeyEvent("alt_down")) == 3
    assert detail_scroll_delta(KeyEvent("ctrl_down")) == 3
    assert detail_scroll_delta(KeyEvent("shift_pageup")) == -10
    assert detail_scroll_delta(KeyEvent("alt_pageup")) == -10
    assert detail_scroll_delta(KeyEvent("shift_pagedown")) == 10
    assert detail_scroll_delta(KeyEvent("alt_pagedown")) == 10
    assert detail_scroll_delta(KeyEvent("up")) is None
    assert detail_scroll_delta(TextEvent("j")) is None


def test_apply_single_line_edit_key_ctrl_d_semantics() -> None:
    # Empty text -> None (caller closes/declines)
    assert apply_single_line_edit_key("", 0, "ctrl_d") is None
    # Mid-text -> deletes character under caret
    assert apply_single_line_edit_key("abcd", 1, "ctrl_d") == ("acd", 1, True)
    # End of non-empty text -> no-op (consumed, does not close)
    assert apply_single_line_edit_key("abcd", 4, "ctrl_d") == ("abcd", 4, False)


# ---------------------------------------------------------------------------
# 2. Ctrl+C closes every sheet immediately (including mid-filter & sub-modes)
# ---------------------------------------------------------------------------


def test_ctrl_c_closes_every_sheet_immediately(tmp_path: Path) -> None:
    for name, sheet in _all_sheets(tmp_path):
        step = sheet.handle(KeyEvent("ctrl_c"))
        assert step is not None and step.done is True, f"{name} did not close on ctrl_c"


def test_ctrl_c_closes_filter_sheets_even_with_non_empty_query(tmp_path: Path) -> None:
    filter_sheets: list[tuple[str, InteractiveSheet[Any]]] = [
        ("ListSheet", _make_list_sheet()),
        ("FindFileSheet", _make_find_file_sheet(tmp_path)),
        ("HistorySearchSheet", _make_history_sheet()),
        ("ModelPickerSheet", _make_model_picker_sheet()),
        ("SkillCapabilitySheet", _make_skill_sheet(tmp_path)),
        ("ToolCapabilitySheet", _make_tool_capability_sheet()),
        ("HelpersSheet", _make_helpers_sheet()),
        ("EventsPickerSheet", _make_events_sheet()),
        ("ImageGenSheet", _make_image_gen_sheet()),
    ]
    for name, sheet in filter_sheets:
        # Type non-empty filter text
        sheet.handle(TextEvent("z"))
        step = sheet.handle(KeyEvent("ctrl_c"))
        assert step is not None and step.done is True, (
            f"{name} did not close on ctrl_c with non-empty query"
        )


def test_ctrl_c_closes_from_every_sub_mode(tmp_path: Path) -> None:
    # ModelPickerSheet: exact entry
    mp_custom = _make_model_picker_sheet()
    mp_custom.handle(KeyEvent("ctrl_g"))
    mp_custom.handle(TextEvent("openai.gpt"))
    step = mp_custom.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True

    # Ctrl+C cancels the entire picker even when a nested endpoint form is open.
    connect = _make_model_picker_sheet()
    connect.handle(TextEvent("+"))
    assert connect.mode == "connect"
    step = connect.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done and step.result is None

    # A2AAgentSheet: connect form & detail sub-modes
    a2a = _make_a2a_sheet()
    a2a.handle(TextEvent("n"))
    a2a.handle(TextEvent("https://example.com"))
    step = a2a.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True

    a2a_det = _make_a2a_sheet()
    a2a_det.handle(KeyEvent("space"))
    step = a2a_det.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True

    # McpServerSheet: connection detail sub-mode
    mcp = _make_mcp_sheet()
    mcp.handle(TextEvent("i"))
    step = mcp.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True

    # SkillCapabilitySheet: reader sub-mode
    sk_reader = _make_skill_sheet(tmp_path)
    sk_reader.handle(TextEvent("v"))
    step = sk_reader.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True

    # SkillCapabilitySheet: custom registry input sub-mode
    sk_reg = _make_skill_sheet(tmp_path)
    sk_reg.handle(KeyEvent("tab"))
    sk_reg.handle(KeyEvent("tab"))
    sk_reg.handle(TextEvent("n"))
    sk_reg.handle(TextEvent("https://example.com"))
    step = sk_reg.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True

    # ToolReviewSheet: note sub-mode (exits note mode and finishes with deny)
    rev = _make_review_sheet(tmp_path)
    rev.handle(TextEvent("r"))
    rev.handle(TextEvent("draft note"))
    step = rev.handle(KeyEvent("ctrl_c"))
    assert step is not None and step.done is True
    assert step.result is not None
    assert step.result.decisions["c1"].verdict == "deny"


# ---------------------------------------------------------------------------
# 3. Ctrl+D closes when empty; deletes right / stays open when non-empty
# ---------------------------------------------------------------------------


def test_ctrl_d_closes_every_sheet_when_empty(tmp_path: Path) -> None:
    for name, sheet in _all_sheets(tmp_path):
        step = sheet.handle(KeyEvent("ctrl_d"))
        assert step is not None and step.done is True, f"{name} did not close on empty ctrl_d"
        if name == "ElicitationInteractiveSheet":
            assert step.result == ElicitationResponsePayload(action="decline", data=None)


@pytest.mark.parametrize("cols", [32, 40, 120])
def test_url_prompt_keys_do_not_open_links_and_accept_is_explicit(cols: int) -> None:
    oauth = _make_oauth_sheet()
    request = ElicitationSheetRequest("url", "mcp", "", "", mode="url", url="https://example.com")
    unavailable = ElicitationInteractiveSheet(request)
    unavailable.set_viewport(cols, 18)
    frame = unavailable.frame()
    assert all(h.key != "ctrl+y" for h in (*frame.hints, *frame.compact_actions))
    copied: list[str] = []
    elicitation = ElicitationInteractiveSheet(request, copy_fn=copied.append)
    for sheet in (oauth, elicitation):
        sheet.set_viewport(cols, 18)
        before = sheet.frame()
        hints = (*before.hints, *before.compact_actions)
        assert any(hint.key == "ctrl+y" for hint in hints)
        assert all(hint.key != "ctrl+o" for hint in hints)
        step = sheet.handle(KeyEvent("ctrl_o"))
        assert step is not None and not step.done
        after = sheet.frame()
        assert (after.status, after.hints) == (before.status, before.hints)

    controls = "\n".join(
        line.plain for line, _ in layout_frame(elicitation.frame(), cols, 12, keyboard_only=True)
    ).replace("^", "ctrl+")
    assert "ctrl+d decline" in controls
    assert "enter review" in controls and "esc cancel" in controls
    assert not copied
    elicitation.handle(KeyEvent("ctrl_y"))
    assert copied == ["https://example.com"]

    # Ctrl+S, like Enter, is a submit shortcut but it must not skip the review.
    review = elicitation.handle(KeyEvent("ctrl_s"))
    assert review is not None and not review.done
    accept = elicitation.handle(KeyEvent("enter"))
    assert accept is not None and accept.done
    assert accept.result == ElicitationResponsePayload(action="accept", data={})


def test_ctrl_d_deletes_right_when_non_empty_in_text_sheets(tmp_path: Path) -> None:
    # TextSheet
    ts = _make_text_sheet()
    ts.handle(TextEvent("abc"))
    ts.handle(KeyEvent("home"))
    step = ts.handle(KeyEvent("ctrl_d"))
    assert step is not None and step.done is False
    assert ts.frame().input_value == ("bc", 0)

    # OAuthCallbackSheet
    oa = _make_oauth_sheet()
    oa.handle(TextEvent("http"))
    oa.handle(KeyEvent("home"))
    step = oa.handle(KeyEvent("ctrl_d"))
    assert step is not None and step.done is False
    assert oa.frame().input_value == ("ttp", 0)

    # ToolReviewSheet note mode
    rev = _make_review_sheet(tmp_path)
    rev.handle(TextEvent("r"))
    rev.handle(TextEvent("xyz"))
    rev.handle(KeyEvent("home"))
    step = rev.handle(KeyEvent("ctrl_d"))
    assert step is not None and step.done is False
    assert rev.frame().input_value == ("yz", 0)

    # ElicitationInteractiveSheet text field
    el = _make_elicitation_sheet()
    el.handle(TextEvent("hello"))
    el.handle(KeyEvent("home"))
    step = el.handle(KeyEvent("ctrl_d"))
    assert step is not None and step.done is False
    assert el._values["title"] == "ello"

    # ModelPickerSheet exact entry
    mp = _make_model_picker_sheet()
    mp.handle(KeyEvent("ctrl_g"))
    mp.handle(TextEvent("abc"))
    mp.handle(KeyEvent("home"))
    step = mp.handle(KeyEvent("ctrl_d"))
    assert step is not None and step.done is False
    assert mp.frame().query == "bc" and mp.frame().query_caret == 0

    # A2AAgentSheet connect form
    a2a = _make_a2a_sheet()
    a2a.handle(TextEvent("n"))
    a2a.handle(TextEvent("abc"))
    a2a.handle(KeyEvent("home"))
    step = a2a.handle(KeyEvent("ctrl_d"))
    assert step is not None and step.done is False
    assert a2a._form_values["url"] == "bc"


def test_ctrl_d_does_not_close_filter_sheets_when_query_non_empty(tmp_path: Path) -> None:
    filter_sheets: list[tuple[str, InteractiveSheet[Any]]] = [
        ("ListSheet", _make_list_sheet()),
        ("FindFileSheet", _make_find_file_sheet(tmp_path)),
        ("HistorySearchSheet", _make_history_sheet()),
        ("ModelPickerSheet", _make_model_picker_sheet()),
        ("SkillCapabilitySheet", _make_skill_sheet(tmp_path)),
        ("ToolCapabilitySheet", _make_tool_capability_sheet()),
        ("HelpersSheet", _make_helpers_sheet()),
        ("EventsPickerSheet", _make_events_sheet()),
        ("ImageGenSheet", _make_image_gen_sheet()),
    ]
    for name, sheet in filter_sheets:
        sheet.handle(TextEvent("z"))
        step = sheet.handle(KeyEvent("ctrl_d"))
        assert step is not None and step.done is False, (
            f"{name} closed on ctrl_d despite non-empty filter query"
        )


# ---------------------------------------------------------------------------
# 4. McpServerSheet detail view scrolls on BOTH TextEvent(" ") and KeyEvent("space")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("space_ev", [TextEvent(" "), KeyEvent("space")])
def test_mcp_server_sheet_detail_scrolls_on_both_space_events(space_ev: Any) -> None:
    sheet = _make_mcp_sheet()
    sheet.handle(TextEvent("i"))
    assert sheet._view == "connection"
    before = sheet._detail_scroll
    step = sheet.handle(space_ev)
    assert step is not None and step.done is False
    assert sheet._detail_scroll > before


# ---------------------------------------------------------------------------
# 5. Shift+Up/Down (+ Alt/Ctrl aliases & Page variants) scroll detail everywhere
# ---------------------------------------------------------------------------


def _detail_scroll_sheets(tmp_path: Path) -> list[tuple[str, InteractiveSheet[Any]]]:
    ff = _make_find_file_sheet(tmp_path)
    hs = _make_history_sheet()
    if hs.frame().detail is None:
        hs.handle(TextEvent("?"))
    qs = _make_queue_sheet()
    if qs.frame().detail is None:
        qs.handle(TextEvent("?"))
    rev = _make_review_sheet(tmp_path)
    mp = _make_model_picker_sheet()
    mp.set_viewport(40, 16)
    mp.handle(KeyEvent("f2"))  # Compact detail takes over the list.
    sk = _make_skill_sheet(tmp_path)
    if sk.frame().detail is None:
        sk.handle(TextEvent("?"))
    tc = _make_tool_capability_sheet()
    if tc.frame().detail is None:
        tc.handle(TextEvent("?"))
    mcp = _make_mcp_sheet()
    mcp.handle(TextEvent("i"))  # open connection detail view
    return [
        ("FindFileSheet", ff),
        ("HistorySearchSheet", hs),
        ("QueueSheet", qs),
        ("ToolReviewSheet", rev),
        ("ModelPickerSheet", mp),
        ("SkillCapabilitySheet", sk),
        ("ToolCapabilitySheet", tc),
        ("HelpersSheet", _make_helpers_sheet()),
        ("McpServerSheet", mcp),
        ("ImageGenSheet", _make_image_gen_sheet()),
    ]


@pytest.mark.parametrize(
    ("down_key", "up_key"),
    [
        ("shift_down", "shift_up"),
        ("alt_down", "alt_up"),
        ("ctrl_down", "ctrl_up"),
        ("shift_pagedown", "shift_pageup"),
        ("alt_pagedown", "alt_pageup"),
    ],
)
def test_detail_scroll_works_across_all_detail_sheets(
    tmp_path: Path,
    down_key: str,
    up_key: str,
) -> None:
    for name, sheet in _detail_scroll_sheets(tmp_path):
        before = sheet.frame().detail
        assert before is not None, f"{name} expected open detail pane"
        start_scroll = before.scroll

        step_down = sheet.handle(KeyEvent(down_key))
        assert step_down is not None and step_down.done is False
        after_down = sheet.frame().detail
        assert after_down is not None and after_down.scroll > start_scroll, (
            f"{name} did not scroll down on {down_key}"
        )

        step_up = sheet.handle(KeyEvent(up_key))
        assert step_up is not None and step_up.done is False
        after_up = sheet.frame().detail
        assert after_up is not None and after_up.scroll < after_down.scroll, (
            f"{name} did not scroll up on {up_key}"
        )


# ---------------------------------------------------------------------------
# 6. Ctrl+W deletes word backward in every filterable sheet
# ---------------------------------------------------------------------------


def test_ctrl_w_deletes_word_backward_in_every_filterable_sheet(tmp_path: Path) -> None:
    filter_sheets: list[tuple[str, InteractiveSheet[Any], str, str]] = [
        ("ListSheet", _make_list_sheet(), "foo bar", "foo "),
        ("FindFileSheet", _make_find_file_sheet(tmp_path), "src/alpha", "src/"),
        ("HistorySearchSheet", _make_history_sheet(), "foo bar", "foo "),
        ("ModelPickerSheet", _make_model_picker_sheet(), "foo bar", "foo "),
        ("SkillCapabilitySheet", _make_skill_sheet(tmp_path), "pdf bar", "pdf "),
        ("ToolCapabilitySheet", _make_tool_capability_sheet(), "foo bar", "foo "),
        ("HelpersSheet", _make_helpers_sheet(), "foo bar", "foo "),
        ("EventsPickerSheet", _make_events_sheet(), "github", ""),
        ("ImageGenSheet", _make_image_gen_sheet(), "foo bar", "foo "),
    ]
    for name, sheet, typed, expected in filter_sheets:
        for ch in typed:
            sheet.handle(TextEvent(ch))
        step = sheet.handle(KeyEvent("ctrl_w"))
        assert step is not None and step.done is False
        assert sheet.frame().query == expected, (
            f"{name}: expected query {expected!r} after ctrl_w, got {sheet.frame().query!r}"
        )


# ---------------------------------------------------------------------------
# 7. `?` toggles detail only when query is empty; `f1` always toggles detail
# ---------------------------------------------------------------------------


def test_question_mark_and_f1_detail_toggle_consistency(tmp_path: Path) -> None:
    sheets: list[tuple[str, Any, str]] = [
        ("FindFileSheet", _make_find_file_sheet(tmp_path), "_show_detail"),
        ("HistorySearchSheet", _make_history_sheet(), "_show_detail"),
        ("ModelPickerSheet", _make_model_picker_sheet(), "_show_detail"),
        ("SkillCapabilitySheet", _make_skill_sheet(tmp_path), "_show_detail"),
        ("ToolCapabilitySheet", _make_tool_capability_sheet(), "_show_detail"),
        ("HelpersSheet", _make_helpers_sheet(), "_show_detail"),
        ("EventsPickerSheet", _make_events_sheet(), "_show_preview"),
        ("ImageGenSheet", _make_image_gen_sheet(), "_show_detail"),
    ]
    for name, sheet, attr in sheets:
        initial_open = bool(getattr(sheet, attr))
        # Empty query: `?` toggles detail
        sheet.handle(TextEvent("?"))
        assert bool(getattr(sheet, attr)) is (not initial_open), (
            f"{name}: `?` with empty query did not toggle detail"
        )
        assert sheet.frame().query == ""

        # Non-empty query: `?` appends to filter instead of toggling detail
        sheet.handle(TextEvent("z"))
        before_q = bool(getattr(sheet, attr))
        sheet.handle(TextEvent("?"))
        assert bool(getattr(sheet, attr)) is before_q, (
            f"{name}: `?` mid-filter should not toggle detail"
        )
        assert sheet.frame().query == "z?"

        # Non-empty query: `f1` ALWAYS toggles detail
        sheet.handle(KeyEvent("f1"))
        assert bool(getattr(sheet, attr)) is (not before_q), (
            f"{name}: `f1` mid-filter did not toggle detail"
        )
        assert sheet.frame().query == "z?"


def test_queue_sheet_question_mark_and_f1_both_toggle_preview() -> None:
    qs = _make_queue_sheet()
    initial_open = qs.frame().detail is not None
    qs.handle(TextEvent("?"))
    assert (qs.frame().detail is not None) is (not initial_open)
    qs.handle(KeyEvent("f1"))
    assert (qs.frame().detail is not None) is initial_open


# ---------------------------------------------------------------------------
# 8. Unknown keys return SheetStep() (not None) across all 12 sheets
# ---------------------------------------------------------------------------


def test_unknown_keys_always_return_sheet_step_not_none(tmp_path: Path) -> None:
    for name, sheet in _all_sheets(tmp_path):
        step = sheet.handle(KeyEvent("f9"))
        assert isinstance(step, SheetStep) and step.done is False, (
            f"{name} returned {step!r} for unknown key f9 (expected SheetStep())"
        )


# ---------------------------------------------------------------------------
# 9. ToolReviewSheet home/end navigation & footer hint audit
# ---------------------------------------------------------------------------


def test_tool_review_sheet_home_end_navigation(tmp_path: Path) -> None:
    rev = _make_review_sheet(tmp_path)
    assert rev.frame().cursor == 0
    rev.handle(KeyEvent("end"))
    assert rev.frame().cursor == 2
    rev.handle(KeyEvent("home"))
    assert rev.frame().cursor == 0


def test_footer_hints_use_shift_arrows_not_alt_arrows(tmp_path: Path) -> None:
    from fast_agent.ui.sheet_hints import format_hints_plain

    for name, sheet in _detail_scroll_sheets(tmp_path):
        hints = format_hints_plain(sheet.frame().hints)
        assert "alt+↑↓" not in hints.lower(), f"{name} still advertises Alt+↑↓ in hints: {hints!r}"
        if name in {"McpServerSheet", "ModelPickerSheet"}:
            # Full-pane detail views use ordinary arrows when the list is hidden.
            assert not sheet.frame().rows
            continue
        assert "shift+↑↓" in hints.lower(), f"{name} missing Shift+↑↓ in hints: {hints!r}"


def test_all_sheets_structured_hints_notation_and_tab_navigation_contract(tmp_path: Path) -> None:
    """Every sheet frame uses structured SheetHints with lowercase notation, no tab-switch hints on tabbed frames, and consistent tab/shift_tab/left/right wrapping."""
    import re

    from fast_agent.ui.sheet_primitives import SheetHint

    forbidden_key_rx = re.compile(
        r"(Ctrl|Alt|Shift|Esc|Enter|Tab|Space|PgUp|PgDn|Home|End|Backspace|F1[0-2]|F[1-9]|\^[A-Za-z]|⏎)"
    )

    mcp_detail = _make_mcp_sheet()
    mcp_detail.handle(TextEvent("i"))

    model_custom = _make_model_picker_sheet()
    model_custom.handle(KeyEvent("ctrl_g"))

    a2a_detail = _make_a2a_sheet()
    a2a_detail.handle(KeyEvent("space"))

    a2a_connect = _make_a2a_sheet()
    a2a_connect.handle(TextEvent("n"))

    cases: list[tuple[str, InteractiveSheet[Any]]] = [
        *_all_sheets(tmp_path),
        ("McpServerSheet[detail]", mcp_detail),
        ("ModelPickerSheet[custom]", model_custom),
        ("A2AAgentSheet[detail]", a2a_detail),
        ("A2AAgentSheet[connect]", a2a_connect),
    ]

    tabbed_checked = 0
    for name, sheet in cases:
        frame = sheet.frame()
        assert not isinstance(frame.hints, str), f"{name}: legacy str hints still used"
        for h in frame.hints:
            assert isinstance(h, SheetHint), f"{name}: non-SheetHint entry {h!r}"
            assert not forbidden_key_rx.search(h.key), f"{name}: forbidden key notation in {h!r}"
            assert "ctrl+c" not in h.key.lower(), (
                f"{name}: ctrl+c must never appear in hints: {h!r}"
            )

        if frame.tabs:
            for h in frame.hints:
                assert h.key.lower() not in ("tab", "shift+tab", "←→"), (
                    f"{name}: tabbed frame must not advertise {h!r} in hints"
                )
            n = len(frame.tabs)
            if n >= 2:
                tabbed_checked += 1
                start = frame.active_tab
                sheet.handle(KeyEvent("tab"))
                assert sheet.frame().active_tab == (start + 1) % n, f"{name}: tab failed"
                sheet.handle(KeyEvent("shift_tab"))
                assert sheet.frame().active_tab == start, f"{name}: shift_tab failed"
                sheet.handle(KeyEvent("left"))
                assert sheet.frame().active_tab == (start - 1) % n, f"{name}: left wrap failed"
                sheet.handle(KeyEvent("right"))
                assert sheet.frame().active_tab == start, f"{name}: right wrap failed"

    assert tabbed_checked >= 4, f"expected >=4 tabbed sheets checked, got {tabbed_checked}"


@pytest.mark.asyncio
@pytest.mark.parametrize(("cols", "height"), [(40, 16), (45, 18), (48, 18)])
async def test_compact_sheets_fit_and_expose_touch_targets(
    tmp_path: Path, cols: int, height: int
) -> None:
    console = Console(width=cols)
    for name, sheet in _all_sheets(tmp_path):
        host = SheetHost(sheet)
        host.set_viewport(cols, height)
        frame = host.frame()
        lines = layout_frame(frame, cols, height - 6)
        assert len(lines) <= height - 6, name
        assert all(cell_len(text.plain) <= cols for text, _ in lines), name
        targets = [
            segment.style.meta
            for text, _ in lines
            for segment in text.render(console)
            if segment.style and segment.style.meta
        ]
        assert any(target.get("sheet_key") == "esc" for target in targets), name
        if frame.rows and frame.cursor >= 0:
            assert any(target.get("sheet_row") == frame.cursor for target in targets), name
        host.finish(None)


@pytest.mark.asyncio
async def test_compact_tool_inspection_enter_does_not_stage_or_hide_detail() -> None:
    host = SheetHost(_make_tool_capability_sheet())
    host.set_viewport(45, 18)
    frame = host.frame()
    assert frame.rows and frame.detail is None
    host.handle_event(KeyEvent("enter"))
    assert host.frame().detail is not None and not host.closed
    host.handle_event(KeyEvent("escape"))
    assert host.frame().cursor == frame.cursor and not host.closed
    host.finish(None)


@pytest.mark.asyncio
async def test_compact_event_inspection_can_read_past_inline_preview() -> None:
    event = EventDescriptor(
        name="review", description="\n".join(f"note {i}" for i in range(24)), delivery=("push",)
    )
    sheet = EventsPickerSheet(
        manager=_DummyEventsManager(), descriptors_by_server={"demo": [event]}
    )
    host = SheetHost(sheet)
    host.set_viewport(45, 18)
    assert host.frame().detail is None
    host.handle_event(KeyEvent("f1"))
    rows = layout_frame(host.frame(), 45, 12)
    host.note_rendered_rows(len(rows), cols=45, max_rows=12)
    host.handle_event(KeyEvent("end"))
    assert any("note 23" in text.plain for text, _ in layout_frame(host.frame(), 45, 12))
    host.handle_event(KeyEvent("escape"))
    assert host.frame().rows and not host.closed
    host.finish(None)


@pytest.mark.asyncio
async def test_file_and_image_model_taps_focus_without_committing(tmp_path: Path) -> None:
    for sheet in (_make_find_file_sheet(tmp_path), _make_image_gen_sheet()):
        host = SheetHost(sheet)
        host.set_viewport(45, 18)
        frame = host.frame()
        target = (frame.cursor + 1) % len(frame.rows)
        host.handle_event(KeyEvent("focus_row", row_index=target))
        assert host.frame().cursor == target and not host.closed
        host.handle_event(KeyEvent("f1"))
        assert host.frame().detail is not None
        host.handle_event(KeyEvent("escape"))
        assert host.frame().cursor == target and not host.closed
        host.finish(None)

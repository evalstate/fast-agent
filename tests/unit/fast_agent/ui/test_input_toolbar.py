import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from prompt_toolkit.formatted_text import HTML, fragment_list_to_text, to_formatted_text

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.agents.workflow.parallel_agent import ParallelAgent
from fast_agent.core.agent_capabilities import (
    AgentCapabilityMode,
    cycle_agent_capability_mode,
)
from fast_agent.integrations.hc_children import HcAttachments, HcChild
from fast_agent.llm.provider_types import Provider
from fast_agent.ui import notification_tracker
from fast_agent.ui.prompt.attachment_tokens import build_local_attachment_token
from fast_agent.ui.prompt.status_bar import renderer
from fast_agent.ui.prompt.status_bar.agent_capabilities import (
    render_agent_capability_indicator,
)
from fast_agent.ui.prompt.status_bar.attachment import DraftAttachmentSummary
from fast_agent.ui.prompt.status_bar.renderer import (
    AttachmentResourceSnapshot,
    ShellToolbarState,
    ToolbarAgentState,
    ToolbarRenderCache,
    _build_copy_notice_segment,
    _build_middle_segment,
    _build_notification_segment,
    _format_toolbar_prefix,
    _resolve_attachment_summary,
    _resolve_toolbar_agent_state_cached,
    _should_resolve_attachment_summary,
    _snapshot_local_attachment_path,
    render_input_toolbar,
)

if TYPE_CHECKING:
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.interfaces import AgentProtocol


@dataclass
class _StubMessage:
    role: str
    channels: dict = field(default_factory=dict)
    tool_results: dict | None = None


@dataclass
class _StubConfig:
    model: str | None = None
    default_request_params: object | None = None


@dataclass
class _StubAgent:
    config: _StubConfig
    message_history: list[_StubMessage]
    usage_accumulator: object | None = None
    _llm: object | None = None
    context: object | None = None
    shell_runtime: object | None = None

    @property
    def llm(self) -> object | None:
        return self._llm


@dataclass
class _StubLlm:
    model_name: str | None = None
    model_info: object | None = None
    resolved_model: object | None = None
    provider: object | None = None
    default_request_params: object | None = None
    reasoning_effort: object | None = None
    reasoning_effort_spec: object | None = None
    text_verbosity: object | None = None
    text_verbosity_spec: object | None = None
    service_tier: object | None = None
    service_tier_supported: bool = False
    available_service_tiers: tuple[str, ...] = ()
    web_search_supported: bool = False
    web_search_enabled: bool = False
    x_search_supported: bool = False
    x_search_enabled: bool = False
    web_fetch_supported: bool = False
    web_fetch_enabled: bool = False
    task_budget_supported: bool = False
    task_budget_tokens: int | None = None


class _MinimalToolbarLlm(_StubLlm):
    def __init__(self) -> None:
        super().__init__(
            model_name="unknown.custom",
            default_request_params=None,
            provider=Provider.GENERIC,
        )


class _StubAgentProvider:
    def __init__(self, agent: object) -> None:
        self._stub_agent = agent

    def _agent(self, agent_name: str | None) -> object:
        del agent_name
        return self._stub_agent


def test_build_notification_segment_pluralizes_multiple_event_types() -> None:
    notification_tracker.clear()
    notification_tracker.add_warning("one")
    notification_tracker.add_tool_update("server")

    try:
        assert _build_notification_segment() == " | ◀ 2 events (tool:1 warn:1)"
    finally:
        notification_tracker.clear()


def test_build_notification_segment_clears_mcp_events_when_consumed() -> None:
    notification_tracker.clear()
    notification_tracker.add_mcp_event("jobs")
    notification_tracker.add_mcp_event("jobs")

    try:
        assert _build_notification_segment() == " | ◀ 2 events"
        assert notification_tracker.clear_mcp_events(server_name="jobs") == 2
        assert _build_notification_segment() == ""

        notification_tracker.set_mcp_event_count(5, owner="agg-1")
        notification_tracker.set_mcp_event_count(3, owner="agg-1")
        assert notification_tracker.get_counts_by_type() == {"mcp_event": 3}
        assert notification_tracker.notifications == []
        assert notification_tracker.clear_mcp_events(owner="agg-1") == 3
        assert _build_notification_segment() == ""
    finally:
        notification_tracker.clear()


def test_build_notification_segment_escapes_active_server_name() -> None:
    notification_tracker.clear()
    notification_tracker.start_sampling("server<one&two>")

    try:
        assert _build_notification_segment() == (
            " | <style fg='ansired' bg='ansiblack'>◀ SAMPLING (server&lt;one&amp;two&gt;)</style>"
        )
    finally:
        notification_tracker.clear()


def test_build_copy_notice_segment_escapes_text_and_style() -> None:
    segment = _build_copy_notice_segment(
        "copied <draft&1>",
        copy_notice_until=float("inf"),
        mode_style="bad'color",
    )

    assert segment.html == (
        " | <style fg='bad&#x27;color' bg='ansiblack'> copied &lt;draft&amp;1&gt; </style>"
    )
    assert segment.should_clear is False


def test_format_toolbar_prefix_escapes_mode_text_and_style() -> None:
    prefix = _format_toolbar_prefix(
        agent_identity_segment=" agent",
        middle="",
        mode_style="bad'color",
        mode_text="mode<draft&1>",
    )

    assert prefix == (
        " agent Mode: <style fg='ansiblack' bg='bad&#x27;color'>mode&lt;draft&amp;1&gt;</style> | "
    )


def test_format_toolbar_prefix_inverts_multiline_mode_without_padding() -> None:
    prefix = _format_toolbar_prefix(
        agent_identity_segment=" agent",
        middle="model",
        mode_style="ansired",
        mode_text="MLT",
    )

    assert " | <style fg='ansired' bg='ansiblack'>MLT</style> | " in prefix


def test_build_middle_segment_prefixes_overlay_models() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="haikutiny",
            is_overlay_model=True,
            turn_count=3,
        ),
        shortcut_text="",
    )

    assert "▼haikutiny" in middle


def test_build_middle_segment_prefixes_codex_before_overlay() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-5-codex",
            is_codex_responses_model=True,
            is_overlay_model=True,
            turn_count=3,
        ),
        shortcut_text="",
    )

    assert "∞gpt-5-codex" in middle
    assert "▼gpt-5-codex" not in middle


@pytest.mark.parametrize(
    ("model_name", "runtime_provider", "expected_label"),
    [
        ("gpt-5.6-terra", Provider.COPILOT, "(cp) gpt-5.6-terra"),
        ("claude-sonnet-5", Provider.COPILOT, "(cp) claude-sonnet-5"),
        ("copilot.gpt-5.6-terra", Provider.COPILOT, "(cp) gpt-5.6-terra"),
        ("copilot.gpt-5.6-terra?reasoning=high", None, "(cp) gpt-5.6-terra"),
        ("copilot/claude-sonnet-5", None, "(cp) claude-sonnet-5"),
        ("gpt-5.6-terra", Provider.RESPONSES, "gpt-5.6-terra"),
        ("claude-sonnet-5", Provider.ANTHROPIC, "claude-sonnet-5"),
        ("gpt-5.6-terra", None, "gpt-5.6-terra"),
        ("copilot-custom", None, "copilot-custom"),
        ("openrouter/copilot/gpt-5.6-terra", None, "gpt-5.6-terra"),
        ("copilot.gpt-5.6-terra", Provider.GENERIC, "gpt-5.6-terra"),
        ("gpt-5-codex", Provider.CODEX_RESPONSES, "∞gpt-5-codex"),
        ("anthropic-vertex/claude", None, "claude · Vertex"),
    ],
)
def test_toolbar_copilot_label_preserves_model_identity(
    model_name: str, runtime_provider: Provider | None, expected_label: str
) -> None:
    llm = (
        _StubLlm(model_name=model_name, provider=runtime_provider)
        if runtime_provider is not None
        else None
    )
    agent = _StubAgent(config=_StubConfig(model=model_name), message_history=[], _llm=llm)
    provider = cast("AgentApp", _StubAgentProvider(agent))
    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=ToolbarRenderCache())

    middle = _build_middle_segment(result.state, shortcut_text="")

    assert f">{expected_label}</style>" in middle
    assert middle.count("(cp) ") == int(expected_label.startswith("(cp) "))
    assert result.state.model_name == model_name
    assert agent.config.model == model_name
    if llm is not None:
        assert llm.model_name == model_name
        assert llm.provider is runtime_provider


def test_toolbar_copilot_label_refreshes_on_llm_swap() -> None:
    agent = _StubAgent(
        config=_StubConfig(model="gpt-5.6-terra"),
        message_history=[],
        _llm=_StubLlm(model_name="gpt-5.6-terra", provider=Provider.RESPONSES),
    )
    provider = cast("AgentApp", _StubAgentProvider(agent))
    cache = ToolbarRenderCache()
    native = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    agent._llm = _StubLlm(model_name="gpt-5.6-terra", provider=Provider.COPILOT)
    copilot = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    cached = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)

    assert "(cp) " not in _build_middle_segment(native.state, shortcut_text="")
    assert "(cp) gpt-5.6-terra" in _build_middle_segment(copilot.state, shortcut_text="")
    assert copilot.cache_hit is False
    assert cached.cache_hit is True
    assert native.state.model_name == copilot.state.model_name == "gpt-5.6-terra"


def test_build_middle_segment_preserves_copilot_overlay_label() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="custom-model",
            is_copilot_model=True,
            is_overlay_model=True,
        ),
        shortcut_text="",
    )

    assert "(cp) ▼custom-model" in middle


def test_build_middle_segment_renders_attachment_indicator() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-4.1",
            model_name="gpt-4.1",
            model_gauges="RG",
            tdv_segment="TVD",
            service_tier_indicator="FAST",
            web_search_indicator="WEB",
            turn_count=3,
        ),
        shortcut_text="",
        attachment_summary=DraftAttachmentSummary(
            count=2,
            mime_types=("image/png",),
            any_questionable=False,
        ),
    )

    assert "▲2" in middle
    assert middle.index("TVD") < middle.index("▲2") < middle.index("RG") < middle.index("gpt-4.1")
    assert middle.index("gpt-4.1") < middle.index("FAST") < middle.index("WEB")
    plain = "".join(fragment[1] for fragment in to_formatted_text(HTML(middle)))
    assert "↻ | TVD" in plain
    assert "gpt-4.1FASTWEB 003" in plain
    assert "gpt-4.1FASTWEB | 003" not in plain


def test_build_middle_segment_places_active_processes_before_attachments() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-4.1",
            model_name="gpt-4.1",
            model_gauges="RG",
            active_process_count=2,
            turn_count=3,
        ),
        shortcut_text="",
        attachment_summary=DraftAttachmentSummary(
            count=1,
            mime_types=("image/png",),
            any_questionable=False,
        ),
    )

    assert "▲1" in middle
    assert "↻" in middle
    assert "ansiyellow" in middle
    assert "fg='ansiyellow' bg='ansiblack'" in middle
    assert middle.index("↻") < middle.index("▲1") < middle.index("RG")
    plain = "".join(fragment[1] for fragment in to_formatted_text(HTML(middle)))
    assert "↻ | " in plain
    assert "gpt-4.1 003" in plain
    assert "gpt-4.1 | 003" not in plain
    prefix = _format_toolbar_prefix(
        agent_identity_segment="<style fg='ansiblue' bg='ansiblack'> dev[S]</style>",
        middle=middle,
        mode_style="ansigreen",
        mode_text="NRM",
    )
    prefix_plain = "".join(fragment[1] for fragment in to_formatted_text(HTML(prefix)))
    assert "dev[S] ↻ |" in prefix_plain
    assert "dev[S]  ↻" not in prefix_plain


def test_build_middle_segment_renders_muted_process_indicator_when_idle() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-4.1",
            active_process_count=0,
            turn_count=3,
        ),
        shortcut_text="",
    )

    assert "↻" in middle
    assert "ansibrightblack" in middle


def test_agent_capability_indicator_styles_each_capability_independently() -> None:
    assert render_agent_capability_indicator(AgentCapabilityMode.STANDARD) == (
        "<style fg='ansiblack' bg='ansiwhite'>↳</style><style fg='ansiblack' bg='ansiwhite'>⌘ </style>"
    )
    assert render_agent_capability_indicator(AgentCapabilityMode.DELEGATE) == (
        "<style fg='ansigreen' bg='ansiblack'>↳</style><style fg='ansiblack' bg='ansiwhite'>⌘ </style>"
    )
    assert render_agent_capability_indicator(AgentCapabilityMode.HARNESS_ONLY) == (
        "<style fg='ansiblack' bg='ansiwhite'>↳</style><style fg='ansigreen' bg='ansiblack'>⌘ </style>"
    )
    assert render_agent_capability_indicator(AgentCapabilityMode.ORCHESTRATE) == (
        "<style fg='ansigreen' bg='ansiblack'>↳</style><style fg='ansigreen' bg='ansiblack'>⌘ </style>"
    )


def test_build_middle_segment_leaves_space_after_harness_indicator() -> None:
    middle = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-4.1",
            capability_mode=AgentCapabilityMode.ORCHESTRATE,
            turn_count=3,
        ),
        shortcut_text="",
    )

    plain = "".join(fragment[1] for fragment in to_formatted_text(HTML(middle)))
    assert "↻ ↳⌘ |" in plain


def test_build_middle_segment_warns_when_process_capacity_exceeds_seventy_five_percent() -> None:
    at_threshold = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-4.1",
            active_process_count=24,
            turn_count=3,
        ),
        shortcut_text="",
    )
    over_threshold = _build_middle_segment(
        ToolbarAgentState(
            model_display="gpt-4.1",
            active_process_count=25,
            turn_count=3,
        ),
        shortcut_text="",
    )

    assert "ansiyellow" in at_threshold
    assert "ansired" not in at_threshold
    assert "ansired" in over_threshold
    assert "fg='ansiyellow' bg='ansiblack'" in at_threshold
    assert "fg='ansired' bg='ansiblack'" in over_threshold
    assert "↻24" not in at_threshold
    assert "↻25" not in over_threshold


def test_should_resolve_attachment_summary_only_for_attachment_tokens() -> None:
    assert not _should_resolve_attachment_summary("hello world")
    assert not _should_resolve_attachment_summary("^server:resource")
    assert _should_resolve_attachment_summary("^file:/tmp/example.txt")
    assert _should_resolve_attachment_summary("look ^url:https://example.com")


def test_local_attachment_snapshot_uses_named_cache_key(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.txt"
    missing_snapshot = _snapshot_local_attachment_path(missing_path)

    assert missing_snapshot == AttachmentResourceSnapshot(
        kind="file",
        path=str(missing_path),
        exists=False,
        is_file=False,
        mtime_ns=None,
        size=None,
    )

    attachment_path = tmp_path / "draft.txt"
    attachment_path.write_text("hello", encoding="utf-8")
    existing_snapshot = _snapshot_local_attachment_path(attachment_path)

    assert existing_snapshot.kind == "file"
    assert existing_snapshot.path == str(attachment_path)
    assert existing_snapshot.exists is True
    assert existing_snapshot.is_file is True
    assert existing_snapshot.size == 5
    assert isinstance(existing_snapshot.mtime_ns, int)


def test_toolbar_agent_state_cache_hits_until_history_changes() -> None:
    agent = _StubAgent(
        config=_StubConfig(model="haiku"),
        message_history=[_StubMessage(role="user"), _StubMessage(role="assistant")],
    )
    provider = cast("AgentApp", _StubAgentProvider(agent))
    cache = ToolbarRenderCache()

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    assert result.cache_hit is False

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    assert result.cache_hit is True

    agent.message_history.append(_StubMessage(role="user"))

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    assert result.cache_hit is False


def test_toolbar_agent_state_cache_refreshes_when_active_process_count_changes() -> None:
    @dataclass
    class _Runtime:
        active_process_count: int = 0

    runtime = _Runtime()
    agent = _StubAgent(
        config=_StubConfig(model="unknown.custom"),
        message_history=[],
        _llm=_MinimalToolbarLlm(),
        shell_runtime=runtime,
    )
    provider = cast("AgentApp", _StubAgentProvider(agent))
    cache = ToolbarRenderCache()

    idle = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    cached = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    runtime.active_process_count = 1
    active = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)

    assert idle.state.active_process_count == 0
    assert cached.cache_hit is True
    assert active.cache_hit is False
    assert active.state.active_process_count == 1


def test_toolbar_agent_state_cache_refreshes_when_capability_mode_changes() -> None:
    agent = ToolAgent(AgentConfig("dev", model="unknown.custom"))
    provider = cast("AgentApp", _StubAgentProvider(agent))
    cache = ToolbarRenderCache()

    standard = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    cached = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    cycle_agent_capability_mode(agent)
    delegate = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)

    assert standard.state.capability_mode is AgentCapabilityMode.STANDARD
    assert cached.cache_hit is True
    assert delegate.cache_hit is False
    assert delegate.state.capability_mode is AgentCapabilityMode.DELEGATE


def test_toolbar_agent_state_uses_protocol_default_capabilities() -> None:
    agent = _StubAgent(
        config=_StubConfig(model=None),
        message_history=[_StubMessage(role="user")],
        _llm=_MinimalToolbarLlm(),
    )
    provider = cast("AgentApp", _StubAgentProvider(agent))
    cache = ToolbarRenderCache()

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)

    assert result.cache_hit is False
    assert result.state.model_name == "unknown.custom"
    assert result.state.model_display == "unknown.custom"
    assert result.state.model_gauges == ""
    assert result.state.service_tier_indicator is None
    assert result.state.web_search_indicator is None
    assert result.state.web_fetch_indicator is None


@pytest.mark.parametrize("text", ["ordinary prose", "^url:https://example.com"])
def test_toolbar_only_looks_up_tool_names_for_tool_mentions(text: str) -> None:
    class Agent:
        @property
        def ptc_mention_names(self) -> frozenset[str]:
            raise AssertionError("tool names requested for a draft without a tool mention")

    _resolve_attachment_summary(
        current_input_text=text, model_name=None, provider=None, cwd=None, cache=None, agent=Agent()
    )


def test_attachment_summary_cache_invalidates_when_file_appears(tmp_path: Path) -> None:
    attachment_path = tmp_path / "draft.txt"
    cache = ToolbarRenderCache()
    text = build_local_attachment_token(attachment_path)

    result = _resolve_attachment_summary(
        current_input_text=text,
        model_name="gpt-4.1",
        provider=None,
        cwd=tmp_path,
        cache=cache,
    )

    assert result.skipped is False
    assert result.cache_hit is False
    assert result.summary is not None
    assert result.summary.any_questionable is True

    attachment_path.write_text("hello", encoding="utf-8")

    result = _resolve_attachment_summary(
        current_input_text=text,
        model_name="gpt-4.1",
        provider=None,
        cwd=tmp_path,
        cache=cache,
    )

    assert result.skipped is False
    assert result.cache_hit is False
    assert result.summary is not None
    assert result.summary.any_questionable is False
    assert result.summary.mime_types == ("text/plain",)


def test_toolbar_agent_state_cache_invalidates_when_parallel_child_model_changes() -> None:
    child = _StubAgent(
        config=_StubConfig(model="anthropic.haiku"),
        message_history=[],
    )
    parallel_agent = object.__new__(ParallelAgent)
    parallel_agent.config = AgentConfig(name="parallel")
    parallel_agent._message_history = []
    parallel_agent._llm = None
    parallel_agent._context = None
    parallel_agent.fan_out_agents = cast("list[AgentProtocol]", [child])

    provider = cast("AgentApp", _StubAgentProvider(parallel_agent))
    cache = ToolbarRenderCache()

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    assert result.cache_hit is False
    assert result.state.model_display == "haiku"

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    assert result.cache_hit is True
    assert result.state.model_display == "haiku"

    child.config.model = "anthropic.sonnet"

    result = _resolve_toolbar_agent_state_cached("agent", provider, cache=cache)
    assert result.cache_hit is False
    assert result.state.model_display == "sonnet"


def test_toolbar_agent_state_deduplicates_parallel_child_models() -> None:
    children = [
        _StubAgent(config=_StubConfig(model="anthropic.haiku"), message_history=[]),
        _StubAgent(config=_StubConfig(model="anthropic.haiku"), message_history=[]),
        _StubAgent(config=_StubConfig(model="anthropic.sonnet"), message_history=[]),
    ]
    parallel_agent = object.__new__(ParallelAgent)
    parallel_agent.config = AgentConfig(name="parallel")
    parallel_agent._message_history = []
    parallel_agent._llm = None
    parallel_agent._context = None
    parallel_agent.fan_out_agents = cast("list[AgentProtocol]", children)

    provider = cast("AgentApp", _StubAgentProvider(parallel_agent))
    result = _resolve_toolbar_agent_state_cached(
        "agent",
        provider,
        cache=ToolbarRenderCache(),
    )

    assert result.state.model_display == "haiku,sonnet"


def _render_toolbar_text(
    monkeypatch: pytest.MonkeyPatch,
    *,
    width: int,
    attachments: HcAttachments = HcAttachments(),
    waited_seconds: float | None = None,
) -> tuple[str, str]:
    """The toolbar's markup and its visible text at a terminal width."""
    monkeypatch.setattr(renderer, "_resolve_toolbar_width", lambda: width)
    monkeypatch.setattr(renderer, "current_hc_attachments", lambda: attachments)
    waiting_since = None if waited_seconds is None else time.monotonic() - waited_seconds
    monkeypatch.setattr(renderer, "hc_waiting_since", lambda: waiting_since)
    html = render_input_toolbar(
        agent_name="dev",
        show_agent_name=True,
        toolbar_color="ansiblue",
        agent_provider=None,
        multiline_mode=False,
        shell_state=ShellToolbarState(),
        app_version="1.2.3",
        copy_notice=None,
        copy_notice_until=0.0,
        shell_path_switch_delay_seconds=1.0,
    ).html
    return html.value, fragment_list_to_text(to_formatted_text(html))


_WAITING = HcAttachments(
    resuming=(HcChild("t2", "probe"), HcChild("t3"), HcChild("t4", "review")), services=1
)
# bottom-toolbar renders in reverse video: fg=cyan/bg=black is the cyan pill.
_BADGE_STYLE = "<style fg='ansicyan' bg='ansiblack'>"


def test_toolbar_badge_on_the_left_names_the_children_that_will_resume_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markup, text = _render_toolbar_text(
        monkeypatch, width=200, attachments=_WAITING, waited_seconds=130
    )

    assert f"{_BADGE_STYLE} ⧗ probe, t3 +1 · 2m </style>" in markup
    assert text.index(" dev ") < text.index("⧗ probe") < text.index("NRM")
    assert text.endswith("fast-agent 1.2.3")
    # The badge already says it; services are not repeated on the right.
    assert "service" not in text


def test_toolbar_badge_compacts_and_drops_the_version_in_narrow_panes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markup, text = _render_toolbar_text(
        monkeypatch, width=30, attachments=_WAITING, waited_seconds=30
    )

    assert f"{_BADGE_STYLE} ⧗ 3 </style>" in markup
    assert "probe" not in text and "fast-agent" not in text


def test_toolbar_drops_the_version_rather_than_overflow_a_narrow_pane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, wide = _render_toolbar_text(monkeypatch, width=80)
    _, narrow = _render_toolbar_text(monkeypatch, width=len(wide) - 1)

    assert wide.endswith("fast-agent 1.2.3")
    assert "fast-agent" not in narrow


def test_toolbar_drops_version_when_cache_warmth_is_displayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        renderer,
        "_build_warm_segment",
        lambda *_args: " | <style fg='ansigreen' bg='ansiblack'>warm ✓ 10/10</style>",
    )
    _, text = _render_toolbar_text(monkeypatch, width=200)

    assert "warm ✓ 10/10" in text
    assert "fast-agent" not in text
    assert "|  |" not in text


def test_toolbar_services_alone_are_quiet_text_not_a_badge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markup, text = _render_toolbar_text(
        monkeypatch, width=200, attachments=HcAttachments(services=1)
    )

    assert " | <style fg='ansiblack' bg='ansicyan'>hc: 1 service</style>" in markup
    assert "⧗" not in text and _BADGE_STYLE not in markup


def test_toolbar_badge_shows_active_event_waits_and_combines_with_hc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subs = ("jobs/job.status_changed", "ci/build.finished")

    monkeypatch.setattr(renderer, "active_background_waits", lambda _agent: (subs, (), False))
    markup, text = _render_toolbar_text(monkeypatch, width=200)
    assert f"{_BADGE_STYLE} ⧗ 2 ev </style>" in markup
    assert "⧗ 2 ev" in text

    monkeypatch.setattr(renderer, "active_background_waits", lambda _agent: (subs, (), True))
    markup_paused, _ = _render_toolbar_text(monkeypatch, width=200)
    assert f"{_BADGE_STYLE} ⧗ 2 ev ⏸ </style>" in markup_paused

    monkeypatch.setattr(
        renderer, "active_background_waits", lambda _agent: ((), ("jobs/build",), False)
    )
    markup_task_only, _ = _render_toolbar_text(monkeypatch, width=200)
    assert f"{_BADGE_STYLE} ⧗ 1 task </style>" in markup_task_only

    monkeypatch.setattr(renderer, "active_background_waits", lambda _agent: (subs, (), False))
    hc_one = HcAttachments(resuming=(HcChild("t7"),))
    markup_both, _ = _render_toolbar_text(
        monkeypatch, width=200, attachments=hc_one, waited_seconds=720
    )
    assert f"{_BADGE_STYLE} ⧗ t7, 2 ev · 12m </style>" in markup_both

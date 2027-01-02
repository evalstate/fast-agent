"""Unit tests for conversation history compaction."""

import json
from pathlib import Path
from typing import Any

import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.config import CompactionSettings, Settings, get_settings
from fast_agent.constants import (
    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS,
    FAST_AGENT_SYNTHETIC_FINAL_CHANNEL,
    FAST_AGENT_USAGE,
    GOOGLE_SIGNED_PARTS,
    OPENAI_COMPACTION_ITEMS,
    REASONING,
)
from fast_agent.context import Context
from fast_agent.event_progress import ProgressAction
from fast_agent.history.compaction import (
    _CHARS_PER_TOKEN,
    _SUMMARY_TOKEN_ALLOWANCE,
    DEFAULT_COMPACTION_PROMPT,
    FAST_AGENT_COMPACTION_CHANNEL,
    LEGACY_SUMMARY_NOTICE,
    SUMMARY_NOTICE,
    CompactionError,
    CompactionSkipped,
    _plan_compaction_with_budget,
    _plan_mid_turn_compaction,
    build_summary_message,
    compact_conversation,
    estimate_restored_context,
    estimate_tokens,
    is_compacted_tail,
    is_compaction_message,
    normalize_compaction_notice,
    persist_compacted_session,
    plan_compaction,
    resolve_compaction_prompt,
    should_auto_compact,
)
from fast_agent.history.turns import total_user_turns, user_turn_starts
from fast_agent.llm.compaction_support import (
    CompactAt,
    CompactionStrategy,
    CompactionSupport,
    NativeCompaction,
)
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.tool_result_metadata import set_tool_result_media_preview
from fast_agent.session import SessionManager, reset_session_manager
from fast_agent.types import PromptMessageExtended
from fast_agent.types.llm_stop_reason import LlmStopReason


def _user(text: str, *, template: bool = False) -> PromptMessageExtended:
    msg = PromptMessageExtended(role="user", content=[TextContent(type="text", text=text)])
    msg.is_template = template
    return msg


def _tool_result(text: str) -> PromptMessageExtended:
    msg = PromptMessageExtended(role="user", content=[])
    msg.tool_results = {
        "call_1": CallToolResult(content=[TextContent(type="text", text=text)], is_error=False)
    }
    return msg


def _assistant(text: str, *, tool_call: bool = False) -> PromptMessageExtended:
    msg = PromptMessageExtended(role="assistant", content=[TextContent(type="text", text=text)])
    if tool_call:
        msg.stop_reason = LlmStopReason.TOOL_USE
        msg.tool_calls = {
            "call_1": CallToolRequest(
                method="tools/call",
                params=CallToolRequestParams(name="search", arguments={"q": text}),
            )
        }
    else:
        msg.stop_reason = LlmStopReason.END_TURN
    return msg


def _turn(user_text: str, assistant_text: str) -> list[PromptMessageExtended]:
    return [_user(user_text), _assistant(assistant_text)]


def _tool_turn(user_text: str) -> list[PromptMessageExtended]:
    return [
        _user(user_text),
        _assistant("calling tool", tool_call=True),
        _tool_result("tool output"),
        _assistant("done"),
    ]


@pytest.mark.unit
class TestPlanCompaction:
    def test_keeps_templates_and_tail_turns(self):
        history = (
            [_user("system-ish template", template=True)]
            + _turn("one", "1")
            + _turn("two", "2")
            + _turn("three", "3")
        )

        plan = plan_compaction(history, keep_turns=2)

        assert len(plan.templates) == 1
        assert plan.templates[0].is_template
        # First turn compacted, last two kept verbatim
        assert [m.first_text() for m in plan.compact_region] == ["one", "1"]
        assert plan.retained_tail[0].first_text() == "two"
        assert len(plan.retained_tail) == 4

    def test_tail_starts_at_turn_boundary_keeping_tool_pairs(self):
        history = _turn("one", "1") + _tool_turn("two")

        plan = plan_compaction(history, keep_turns=1)

        # The tool turn stays intact: user, tool_call, tool_result, final
        assert len(plan.retained_tail) == 4
        assert plan.retained_tail[1].tool_calls
        assert plan.retained_tail[2].tool_results

    def test_always_compacts_at_least_first_turn(self):
        history = _turn("one", "1") + _turn("two", "2")

        plan = plan_compaction(history, keep_turns=5)

        assert [m.first_text() for m in plan.compact_region] == ["one", "1"]
        assert len(plan.retained_tail) == 2

    def test_keep_zero_turns_keeps_last_prompt_and_final_reply(self):
        history = _turn("one", "1") + _tool_turn("two")

        plan = plan_compaction(history, keep_turns=0)

        assert [m.first_text() for m in plan.retained] == ["two", "done"]
        assert plan.compact_region == history[:-1]

    def test_keep_zero_turns_without_last_exchange_compacts_everything(self):
        history = _turn("one", "1") + _turn("two", "2")

        plan = plan_compaction(history, keep_turns=0, keep_last_exchange=False)

        assert len(plan.compact_region) == 4
        assert plan.retained == []

    def test_mid_turn_planner_keeps_three_complete_exchanges_and_pending_call(self):
        history = [_user("one")]
        for index in range(5):
            history.extend(
                [
                    _assistant(f"calling {index}", tool_call=True),
                    _tool_result(f"result {index}"),
                ]
            )
        history.append(_assistant("pending", tool_call=True))

        plan = _plan_mid_turn_compaction(
            history,
            recent_tool_exchanges=3,
        )

        assert [m.first_text() for m in plan.compact_region] == [
            "one",
            "calling 0",
            "<no text>",
            "calling 1",
            "<no text>",
        ]
        assert [m.first_text() for m in plan.retained_tail] == [
            "calling 2",
            "<no text>",
            "calling 3",
            "<no text>",
            "calling 4",
            "<no text>",
            "pending",
        ]
        assert [m.first_text() for m in plan.retained_prompt] == ["one"]
        assert plan.retained_prompt_index == 0

    def test_mid_turn_budget_reduces_recent_exchanges(self):
        history = [
            _user("one"),
            _assistant("old", tool_call=True),
            _tool_result("x" * 400),
            _assistant("recent", tool_call=True),
            _tool_result("y" * 400),
            _assistant("pending", tool_call=True),
        ]

        plan = _plan_compaction_with_budget(
            history,
            keep_turns=0,
            max_tokens_after=2200,
            recent_tool_exchanges=3,
        )

        assert [m.first_text() for m in plan.retained_tail] == ["pending"]
        assert plan.retained_prompt == [history[0]]

    @pytest.mark.parametrize("recent_tool_exchanges", [0, 3])
    def test_mid_turn_budget_summarizes_oversized_prompt(self, recent_tool_exchanges):
        template = _user("template", template=True)
        prompt = _user("x" * 12000)
        pending = _assistant("pending", tool_call=True)
        history = [
            template,
            prompt,
            _assistant("completed", tool_call=True),
            _tool_result("result"),
            pending,
        ]
        budget = 2500

        plan = _plan_compaction_with_budget(
            history,
            keep_turns=0,
            max_tokens_after=budget,
            recent_tool_exchanges=recent_tool_exchanges,
        )

        assert plan.templates == [template]
        assert plan.compact_region == history[1:-1]
        assert plan.retained == [pending]
        assert plan.messages_before == len(history)
        assert estimate_tokens(plan.templates + plan.retained) + _SUMMARY_TOKEN_ALLOWANCE <= budget

    def test_mid_turn_planner_compacts_single_long_tool_turn(self):
        history = [
            _user("one"),
            _assistant("completed", tool_call=True),
            _tool_result("result"),
            _assistant("pending", tool_call=True),
        ]

        plan = _plan_mid_turn_compaction(history, recent_tool_exchanges=0)

        assert [m.first_text() for m in plan.compact_region] == [
            "one",
            "completed",
            "<no text>",
        ]
        assert [m.first_text() for m in plan.retained_tail] == ["pending"]

    def test_skips_tiny_history(self):
        with pytest.raises(CompactionSkipped):
            plan_compaction([_user("hello")], keep_turns=2)

    def test_single_turn_history_compacts_fully(self):
        # A single (possibly huge) turn must remain compactable even when
        # keep_turns would otherwise retain it.
        plan = plan_compaction(_turn("one", "1"), keep_turns=2)
        assert len(plan.compact_region) == 2
        assert plan.retained_tail == []

    def test_single_tool_turn_keeps_its_prompt_and_final_reply(self):
        plan = plan_compaction(_tool_turn("one"), keep_turns=2)
        assert [m.first_text() for m in plan.retained] == ["one", "done"]

    def test_prior_summary_is_not_counted_as_a_turn(self):
        # Regression: a leading compaction summary used to be counted as a user
        # turn, so keep_turns protected it plus the recent real turns, leaving
        # nothing to compact even at high context usage.
        summary = build_summary_message(
            "prior summary",
            prompt_text="p",
            instructions=None,
            messages_compacted=20,
            tokens_before=5000,
            context_window=100_000,
            model="m",
        )
        history = [summary] + _turn("one", "1") + _turn("two", "2")

        plan = plan_compaction(history, keep_turns=2)

        # The old summary folds into the compact region (single rolling summary),
        # the first real turn is compacted, the last real turn is kept.
        assert is_compaction_message(plan.compact_region[0])
        assert [m.first_text() for m in plan.compact_region[1:]] == ["one", "1"]
        assert [m.first_text() for m in plan.retained_tail] == ["two", "2"]


@pytest.mark.unit
class TestSummaryMessage:
    def test_round_trip_metadata(self):
        message = build_summary_message(
            "the summary",
            prompt_text="the prompt",
            instructions="focus",
            messages_compacted=10,
            tokens_before=1000,
            context_window=200_000,
            model="gpt-5.4-mini",
        )

        assert message.role == "user"
        assert is_compaction_message(message)
        assert "the summary" in message.first_text()

        assert message.channels is not None
        blocks = message.channels[FAST_AGENT_COMPACTION_CHANNEL]
        assert isinstance(blocks[0], TextContent)
        metadata = json.loads(blocks[0].text)
        assert metadata["messages_compacted"] == 10
        assert metadata["prompt"] == "the prompt"
        assert metadata["instructions"] == "focus"
        assert metadata["tokens_before"] == 1000

    def test_regular_messages_are_not_compaction(self):
        assert not is_compaction_message(_user("hello"))

    def test_survives_serialization_round_trip(self):
        message = build_summary_message(
            "the summary",
            prompt_text="p",
            instructions=None,
            messages_compacted=1,
            tokens_before=None,
            context_window=None,
            model=None,
        )
        data = message.model_dump(mode="json")
        restored = PromptMessageExtended.model_validate(data)
        assert is_compaction_message(restored)


@pytest.mark.unit
class TestShouldAutoCompact:
    def _usage(self, current: int, window: int | None) -> UsageAccumulator:
        usage = UsageAccumulator()
        usage.set_context_window_size(window)
        usage.set_context_estimate(current)
        return usage

    def test_triggers_at_threshold(self):
        settings = CompactionSettings(auto=True, threshold=0.85)
        assert should_auto_compact(self._usage(85_000, 100_000), settings)
        assert not should_auto_compact(self._usage(84_000, 100_000), settings)
        assert should_auto_compact(
            self._usage(84_000, 100_000),
            settings,
            projected_context_tokens=85_000,
        )

    def test_disabled(self):
        settings = CompactionSettings(auto=False, threshold=0.85)
        assert not should_auto_compact(self._usage(99_000, 100_000), settings)

    def test_unknown_window_never_triggers(self):
        settings = CompactionSettings(auto=True, threshold=0.85)
        assert not should_auto_compact(self._usage(99_000, None), settings)
        assert not should_auto_compact(None, settings)


@pytest.mark.unit
class TestResolvePrompt:
    def test_default(self):
        assert resolve_compaction_prompt(None) == DEFAULT_COMPACTION_PROMPT
        assert resolve_compaction_prompt(CompactionSettings()) == DEFAULT_COMPACTION_PROMPT

    def test_inline_override(self):
        settings = CompactionSettings(prompt="Summarize tersely.")
        assert resolve_compaction_prompt(settings) == "Summarize tersely."

    def test_file_override(self, tmp_path):
        prompt_file = tmp_path / "compact.md"
        prompt_file.write_text("From file.", encoding="utf-8")
        settings = CompactionSettings(prompt=str(prompt_file))
        assert resolve_compaction_prompt(settings) == "From file."

    def test_relative_file_override_resolves_from_config_file(self, tmp_path, monkeypatch):
        config_dir = tmp_path / "config-home"
        config_dir.mkdir()
        prompt_file = config_dir / "compact.md"
        prompt_file.write_text("From config dir.", encoding="utf-8")
        settings = CompactionSettings(prompt="compact.md")
        settings._config_file = str(config_dir / "fastagent.config.yaml")

        other_cwd = tmp_path / "workspace"
        other_cwd.mkdir()
        monkeypatch.chdir(other_cwd)

        assert resolve_compaction_prompt(settings) == "From config dir."

    def test_relative_file_override_resolves_from_loaded_home_config(self, tmp_path, monkeypatch):
        home = tmp_path / "fast-agent-home"
        home.mkdir()
        (home / "compact.md").write_text("From FAST_AGENT_HOME config.", encoding="utf-8")
        (home / "fast-agent.yaml").write_text(
            "compaction:\n  prompt: compact.md\n",
            encoding="utf-8",
        )
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.chdir(workspace)

        settings = get_settings(home=home)

        assert resolve_compaction_prompt(settings.compaction) == "From FAST_AGENT_HOME config."


@pytest.mark.unit
class TestEstimateTokens:
    def test_counts_tool_traffic(self):
        plain = estimate_tokens(_turn("hello there", "hi"))
        with_tools = estimate_tokens(_tool_turn("hello there"))
        assert with_tools > plain > 0

    def test_counts_non_text_content_and_channels(self):
        plain = estimate_tokens([_user("hello")])
        msg = _user("hello")
        msg.content.append(ImageContent(type="image", data="x" * 20_000, mime_type="image/png"))
        msg.channels = {"diagnostics": [TextContent(type="text", text="y" * 20_000)]}

        assert estimate_tokens([msg]) > plain + 5_000

    @pytest.mark.parametrize("size", [4, 200_000])
    @pytest.mark.parametrize("location", ["content", "tool_results", "channels"])
    @pytest.mark.parametrize("kind", ["image", "link", "embedded"])
    def test_fixed_image_cost(self, size: int, location: str, kind: str):
        image = ImageContent(type="image", data="AAAA" * size, mime_type="image/png")
        if kind == "link":
            block = ResourceLink(
                type="resource_link",
                name="image",
                mime_type="image/png",
                uri="data:image/png;base64," + image.data,
            )
        elif kind == "embedded":
            block = EmbeddedResource(
                type="resource",
                resource=BlobResourceContents(
                    uri="file:///image.png",
                    mime_type="image/png",
                    blob=image.data,
                ),
            )
        else:
            block = image
        msg = _user("describe this image")
        text = TextContent(type="text", text="diagnostic text")
        if location == "tool_results":
            msg.tool_results = {"call_1": CallToolResult(content=[text])}
        elif location == "channels":
            msg.channels = {"diagnostics": [text]}
        baseline = estimate_tokens([msg])
        if location == "content":
            msg.content.extend([block, block])
        elif location == "tool_results":
            assert msg.tool_results is not None
            msg.tool_results["call_1"].content.extend([block, block])
        else:
            msg.channels = {"diagnostics": [text, block, block]}
        assert estimate_tokens([msg]) == baseline + 4000

    def test_retains_non_image_accounting(self):
        msg = _user("first")
        msg.content.append(TextContent(type="text", text="second"))
        audio = AudioContent(type="audio", data="AAAA" * 100, mime_type="audio/wav")
        link = ResourceLink(
            type="resource_link", name="document", uri="file:///notes.txt", mime_type="text/plain"
        )
        msg.content.extend([audio, link])
        result = CallToolResult(
            content=[audio],
            structured_content={"value": "x" * 100},
            meta={"custom": "m" * 400, "fast_agent/display": {"exit_code": 1}},
            is_error=True,
        )
        msg.tool_results = {"call_1": result}
        msg.channels = {"diagnostics": [audio]}
        expected_chars = len(msg.all_text()) + 2 * len(audio.model_dump_json())
        expected_chars += len(result.model_dump_json())
        assert estimate_tokens([msg]) == expected_chars // _CHARS_PER_TOKEN
        set_tool_result_media_preview(
            result, [ImageContent(type="image", data="AAAA" * 100_000, mime_type="image/png")]
        )
        assert estimate_tokens([msg]) == expected_chars // _CHARS_PER_TOKEN

    def test_opaque_google_signatures_do_not_inflate_token_estimates(self):
        history = _turn("hello there", "hi")
        baseline = estimate_tokens(history)
        history[-1].channels = {GOOGLE_SIGNED_PARTS: [TextContent(type="text", text="x" * 50_000)]}
        assert estimate_tokens(history) == baseline

    def test_restored_context_counts_content_but_not_provider_metadata(self):
        reply = _assistant("answer")
        baseline = estimate_restored_context([reply])
        channels: dict[str, list[ContentBlock]] = {
            REASONING: [TextContent(type="text", text="reasoning" * 100)]
        }
        reply.channels = channels
        with_reasoning = estimate_restored_context([reply])
        assert with_reasoning > baseline

        image = ImageContent(type="image", data="AAAA" * 50_000, mime_type="image/png")
        channels[FAST_AGENT_PENDING_MEDIA_ATTACHMENTS] = [image]
        assert estimate_restored_context([reply]) == with_reasoning + 2000
        metadata: list[ContentBlock] = [TextContent(type="text", text="x" * 40_000)]
        channels.update(
            {
                OPENAI_COMPACTION_ITEMS: metadata,
                FAST_AGENT_USAGE: metadata,
                "fast-agent-provider-diagnostics": metadata,
            }
        )
        assert estimate_restored_context([reply]) == with_reasoning + 2000

    def test_does_not_double_count_text(self):
        # Text is counted once via all_text(); the per-content loop must skip it
        # (docstring: "Count text plus serialized non-text payloads").
        text = "x" * 1200
        assert estimate_tokens([_user(text)]) == len(text) // _CHARS_PER_TOKEN


class _FakeLLM:
    compaction_support = CompactionSupport.CLIENT
    compact_at_override: CompactAt | None = None
    default_compact_at: CompactAt | None = None

    def __init__(self, summary: str = "SUMMARY OF WORK") -> None:
        self.summary = summary
        self.verb: str | ProgressAction | None = None
        self.requests: list[list[PromptMessageExtended]] = []

    async def generate(self, messages, request_params=None, tools=None):
        assert tools is None
        self.requests.append(list(messages))
        return PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=self.summary)],
            stop_reason=LlmStopReason.END_TURN,
        )


class _FakeAgent:
    def __init__(self, history: list[PromptMessageExtended], summary: str = "SUMMARY") -> None:
        self.name = "test-agent"
        self._history = list(history)
        self.llm: Any = _FakeLLM(summary)
        self.usage_accumulator = UsageAccumulator()
        self.usage_accumulator.set_context_window_size(100_000)
        self.usage_accumulator.set_context_estimate(90_000)
        self.context: Context | None = None

    @property
    def message_history(self) -> list[PromptMessageExtended]:
        return self._history

    def load_message_history(self, messages) -> None:
        self._history = list(messages or [])


_CHECKPOINT_CHANNEL = "provider-checkpoint"


class _NativeLLM(_FakeLLM):
    """An ON_DEMAND provider: an opaque checkpoint instead of a written summary."""

    compaction_support = CompactionSupport.ON_DEMAND

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__("client summary")
        self.fail = fail
        self.native_requests: list[list[PromptMessageExtended]] = []
        self.verbs_seen: list[object] = []

    async def native_compaction(self, messages):
        self.native_requests.append(list(messages))
        self.verbs_seen.append(self.verb)
        if self.fail:
            raise RuntimeError("provider rejected compaction")
        checkpoint: list[ContentBlock] = [TextContent(type="text", text="x" * 40_000)]
        response = PromptMessageExtended(
            role="assistant",
            content=[],
            stop_reason=LlmStopReason.END_TURN,
            channels={
                _CHECKPOINT_CHANNEL: checkpoint,
                "fast-agent-usage": [TextContent(type="text", text="{}")],
            },
        )
        return NativeCompaction(
            strategy=CompactionStrategy.OPENAI_COMPACTION,
            request="compaction request",
            response=response,
            checkpoint_channels={_CHECKPOINT_CHANNEL: checkpoint},
            description="opaque provider checkpoint",
            opaque_bytes=6_144,
        )


@pytest.mark.unit
@pytest.mark.anyio
class TestCompactConversation:
    async def test_compacts_history_and_sets_estimate(self):
        history = (
            [_user("template", template=True)]
            + _turn("one", "1")
            + _turn("two", "2")
            + _turn("three", "3")
        )
        agent = _FakeAgent(history, summary="checkpoint summary")
        settings = CompactionSettings(keep_turns=1)

        result = await compact_conversation(agent, settings=settings)

        # Templates + summary + last turn
        assert agent.message_history[0].is_template
        assert is_compaction_message(agent.message_history[1])
        assert "checkpoint summary" in agent.message_history[1].first_text()
        assert [m.first_text() for m in agent.message_history[2:]] == ["three", "3"]

        assert result.messages_before == 7
        assert result.messages_after == 4
        assert result.tokens_before == 90_000
        assert result.context_window == 100_000
        # Estimate override replaces the stale server-observed number
        assert agent.usage_accumulator.current_context_tokens == result.tokens_after_estimate
        assert result.tokens_after_estimate < 90_000
        assert result.tokens_after_estimate == estimate_restored_context(agent.message_history)
        assert is_compacted_tail(agent.message_history)

        # A user prompt or synthetic passthrough reply is not a provider response.
        synthetic = _assistant("stitched from tool results")
        synthetic.channels = {FAST_AGENT_SYNTHETIC_FINAL_CHANNEL: []}
        pending = [*agent.message_history, _user("pending prompt"), synthetic]
        assert is_compacted_tail(pending)
        assert not is_compacted_tail([*pending, _assistant("new tool call", tool_call=True)])
        assert not is_compacted_tail(history)

    async def test_pending_context_is_reserved_in_compaction_budget(self):
        history = (
            [_user("template", template=True)]
            + _turn("one", "x" * 20_000)
            + _turn("two", "y" * 20_000)
            + _turn("three", "z" * 20_000)
        )
        agent = _FakeAgent(history, summary="checkpoint summary")
        agent.usage_accumulator.set_context_estimate(18_000)

        result = await compact_conversation(
            agent,
            settings=CompactionSettings(keep_turns=2, threshold=0.85),
            pending_context_tokens=4_000,
        )

        assert result.tokens_before == 22_000
        assert (
            result.tokens_after_estimate == estimate_restored_context(agent.message_history) + 4_000
        )

    def test_checkpoint_guidance_defers_to_current_runtime(self):
        message = build_summary_message(
            "The subagent tool is unavailable.",
            prompt_text=DEFAULT_COMPACTION_PROMPT,
            instructions=None,
            messages_compacted=2,
            tokens_before=100,
            context_window=1_000,
            model="test",
        )

        text = message.first_text()
        assert "declared tools override conflicting runtime-state claims" in text
        assert "Do not claim that a tool or capability is currently available" in (
            DEFAULT_COMPACTION_PROMPT
        )

    def test_normalizes_legacy_checkpoint_guidance(self):
        message = build_summary_message(
            "The subagent tool is unavailable.",
            prompt_text=DEFAULT_COMPACTION_PROMPT,
            instructions=None,
            messages_compacted=2,
            tokens_before=100,
            context_window=1_000,
            model="test",
        )
        content = message.content[0]
        assert isinstance(content, TextContent)
        content.text = content.text.replace(
            SUMMARY_NOTICE,
            LEGACY_SUMMARY_NOTICE,
        )

        normalize_compaction_notice(message)

        assert SUMMARY_NOTICE in message.first_text()
        assert LEGACY_SUMMARY_NOTICE not in message.first_text()

    def test_history_load_normalizes_legacy_checkpoint_guidance(self):
        message = build_summary_message(
            "The subagent tool is unavailable.",
            prompt_text=DEFAULT_COMPACTION_PROMPT,
            instructions=None,
            messages_compacted=2,
            tokens_before=100,
            context_window=1_000,
            model="test",
        )
        content = message.content[0]
        assert isinstance(content, TextContent)
        content.text = content.text.replace(
            SUMMARY_NOTICE,
            LEGACY_SUMMARY_NOTICE,
        )
        agent = ToolAgent(AgentConfig(name="test", model="passthrough"))

        agent.load_message_history([message])

        loaded = agent.message_history[0].first_text()
        assert SUMMARY_NOTICE in loaded
        assert LEGACY_SUMMARY_NOTICE not in loaded

    async def test_summarizer_sees_compact_region_plus_prompt(self):
        history = _turn("one", "1") + _turn("two", "2") + _turn("three", "3")
        agent = _FakeAgent(history)
        settings = CompactionSettings(keep_turns=1)

        await compact_conversation(agent, settings=settings, instructions="focus on X")

        request = agent.llm.requests[0]
        assert [message.first_text() for message in request[:-1]] == ["one", "1", "two", "2"]
        final = request[-1].first_text()
        assert DEFAULT_COMPACTION_PROMPT in final
        assert "focus on X" in final

    @pytest.mark.parametrize("image_count, messages_after", [(1, 5), (10, 1)])
    async def test_image_tail_retention_uses_fixed_cost(
        self, image_count: int, messages_after: int
    ):
        huge_tail = _user("latest huge artifact")
        huge_tail.content.extend(
            ImageContent(type="image", data="x" * 300_000, mime_type="image/png")
            for _ in range(image_count)
        )
        history = _turn("one", "1") + _turn("two", "2") + [huge_tail, _assistant("after huge")]
        agent = _FakeAgent(history, summary="summary including huge artifact")
        agent.usage_accumulator.set_context_window_size(20_000)
        settings = CompactionSettings(keep_turns=2, threshold=0.85)

        await compact_conversation(agent, settings=settings)

        assert len(agent.message_history) == messages_after
        assert is_compaction_message(agent.message_history[0])
        assert (huge_tail in agent.message_history) == (image_count == 1)

    async def test_native_checkpoint_replaces_compact_region(self):
        history = (
            [_user("template", template=True)]
            + _turn("one", "1")
            + _turn("two", "2")
            + _turn("three", "3")
        )
        agent = _FakeAgent(history)
        llm = _NativeLLM()
        agent.llm = llm

        result = await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))

        # The provider saw templates + compact region, nothing retained, with checkpoint progress.
        [request] = llm.native_requests
        assert [m.first_text() for m in request] == ["template", "one", "1", "two", "2"]
        assert llm.verbs_seen == [ProgressAction.COMPACTING_CHECKPOINT]
        assert llm.verb is None
        assert llm.requests == []
        # Same layout as a summary: templates, checkpoint, retained tail.
        checkpoint = agent.message_history[1]
        assert is_compaction_message(checkpoint)
        assert "opaque provider checkpoint" in checkpoint.first_text()
        assert [m.first_text() for m in agent.message_history[2:]] == ["three", "3"]
        assert checkpoint.channels is not None
        assert _CHECKPOINT_CHANNEL in checkpoint.channels
        metadata_block = checkpoint.channels[FAST_AGENT_COMPACTION_CHANNEL][0]
        assert isinstance(metadata_block, TextContent)
        metadata = json.loads(metadata_block.text)
        assert metadata["strategy"] == CompactionStrategy.OPENAI_COMPACTION.value
        assert metadata["prompt"] is None
        assert metadata["summary_request"] == "compaction request"
        # The audited call keeps usage but not a duplicate of the checkpoint payload.
        assert _CHECKPOINT_CHANNEL not in metadata["summary_response"]["channels"]
        assert "fast-agent-usage" in metadata["summary_response"]["channels"]
        assert result.strategy == CompactionStrategy.OPENAI_COMPACTION.value
        assert result.checkpoint_bytes == metadata["checkpoint_bytes"] == 6_144
        # Visible text names the encrypted size and the archive holding the full history.
        assert (
            f"Encrypted size: 6.0 KB. Archive: {metadata['archive_file'] or 'session journal'}."
            in checkpoint.first_text()
        )
        # The opaque payload is not estimated as 40k characters of text.
        assert result.tokens_after_estimate < 5_000
        assert result.tokens_after_estimate == estimate_restored_context(agent.message_history)
        assert is_compacted_tail(agent.message_history)

    async def test_on_start_runs_only_when_compaction_proceeds(self):
        started: list[str] = []
        agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))

        await compact_conversation(
            agent,
            settings=CompactionSettings(keep_turns=1),
            on_start=lambda: started.append("started"),
        )
        with pytest.raises(CompactionSkipped):
            await compact_conversation(
                _FakeAgent([_user("only message")]),
                settings=CompactionSettings(keep_turns=1),
                on_start=lambda: started.append("skipped attempt"),
            )

        assert started == ["started"]

    async def test_focus_instructions_use_a_written_summary(self):
        agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))
        llm = _NativeLLM()
        agent.llm = llm

        result = await compact_conversation(
            agent, settings=CompactionSettings(keep_turns=1), instructions="keep file paths"
        )

        assert llm.native_requests == []
        assert result.strategy == "summary"
        assert "client summary" in agent.message_history[0].first_text()

    async def test_configured_prompt_uses_a_written_summary(self):
        agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))
        llm = _NativeLLM()
        agent.llm = llm

        result = await compact_conversation(
            agent, settings=CompactionSettings(keep_turns=1, prompt="Keep every file path.")
        )

        # A native checkpoint takes no prompt; configured requirements must not be dropped.
        assert llm.native_requests == []
        assert result.strategy == "summary"
        [request] = llm.requests
        assert request[-1].first_text() == "Keep every file path."

    async def test_client_strategy_overrides_native_support(self):
        agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))
        llm = _NativeLLM()
        agent.llm = llm

        await compact_conversation(
            agent, settings=CompactionSettings(keep_turns=1, strategy="client")
        )

        assert llm.native_requests == []

    async def test_native_failure_leaves_history_unchanged(self):
        history = _turn("one", "1") + _turn("two", "2")
        agent = _FakeAgent(history)
        agent.llm = _NativeLLM(fail=True)

        with pytest.raises(CompactionError, match="provider rejected compaction"):
            await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))

        assert agent.message_history == history
        assert agent.llm.verb is None

    @pytest.mark.parametrize("has_calls", [True, False])
    async def test_summary_rejects_tool_use_even_with_text(self, has_calls):
        from unittest.mock import AsyncMock

        history = _turn("one", "1") + _turn("two", "2")
        agent = _FakeAgent(history)
        response = _assistant("not a checkpoint", tool_call=has_calls)
        response.stop_reason = LlmStopReason.END_TURN if has_calls else LlmStopReason.TOOL_USE
        agent.llm.generate = AsyncMock(return_value=response)

        with pytest.raises(CompactionError, match="requested tool use"):
            await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))

        assert agent.message_history == history
        agent.llm.generate.assert_awaited_once()

    async def test_empty_summary_leaves_history_unchanged(self):
        from fast_agent.history.compaction import CompactionError

        history = _turn("one", "1") + _turn("two", "2")
        agent = _FakeAgent(history, summary="   ")
        settings = CompactionSettings(keep_turns=1)

        with pytest.raises(CompactionError):
            await compact_conversation(agent, settings=settings)

        assert [m.first_text() for m in agent.message_history] == ["one", "1", "two", "2"]

    async def test_recompaction_of_compacted_history(self):
        history = _turn("one", "1") + _turn("two", "2") + _turn("three", "3")
        agent = _FakeAgent(history, summary="first summary")
        settings = CompactionSettings(keep_turns=1)

        await compact_conversation(agent, settings=settings)
        first_pass = list(agent.message_history)
        assert is_compaction_message(first_pass[0])

        # Add more turns and compact again
        agent._history = first_pass + _turn("four", "4") + _turn("five", "5")
        agent.llm = _FakeLLM("second summary")
        await compact_conversation(agent, settings=settings)

        summaries = [m for m in agent.message_history if is_compaction_message(m)]
        assert len(summaries) == 1
        assert "second summary" in summaries[0].first_text()
        assert agent.message_history[-2].first_text() == "five"

    async def test_archives_to_resolved_session_when_none_is_current(self, tmp_path, monkeypatch):
        monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
        monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        reset_session_manager()
        try:
            history = _turn("one", "1") + _turn("two", "2")
            agent = _FakeAgent(history, summary="checkpoint summary")
            manager = SessionManager(
                session_format=8,
                cwd=workspace,
                home_override=workspace / ".fast-agent",
                respect_env_override=False,
            )
            agent.context = Context(config=Settings(session_history=True), session_manager=manager)
            settings = CompactionSettings(keep_turns=1)

            result = await compact_conversation(agent, settings=settings)

            assert result.archive_file is not None
            archive_path = Path(result.archive_file)
            assert archive_path.is_file()
            assert archive_path.parent.parent == workspace / ".fast-agent" / "sessions"
            assert manager.current_session is not None
            assert archive_path.name not in manager.current_session.snapshot.history_files
            from fast_agent.history.atif_reconstruction import (
                is_export_marker,
                reconstruct_history,
            )

            restored = reconstruct_history(agent.message_history, archive_path.parent, agent.name)
            assert [m for m in restored if not is_export_marker(m)] == history
        finally:
            reset_session_manager()

    async def test_turn_count_survives_repeated_compaction(self):
        agent = _FakeAgent(_turn("one", "1") + _turn("two", "2") + _tool_turn("three"))
        settings = CompactionSettings(keep_turns=1)

        await compact_conversation(agent, settings=settings)
        agent.load_message_history(agent.message_history + _turn("four", "4"))
        await compact_conversation(agent, settings=settings)

        assert len(user_turn_starts(agent.message_history)) == 1
        assert total_user_turns(agent.message_history) == 4

    @pytest.mark.parametrize("oversized_prompt", [False, True])
    async def test_mid_turn_compaction_keeps_prompt_and_reconstructs(
        self, tmp_path, monkeypatch, oversized_prompt
    ):
        monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        reset_session_manager()
        try:
            history = [
                *_turn("one", "1"),
                _user("x" * 12000 if oversized_prompt else "two"),
                _assistant("old", tool_call=True),
                _tool_result("old output"),
                _assistant("recent", tool_call=True),
                _tool_result("recent output"),
                _assistant("pending", tool_call=True),
            ]
            agent = _FakeAgent(history)
            manager = SessionManager(
                session_format=8,
                cwd=workspace,
                home_override=workspace / ".fast-agent",
                respect_env_override=False,
            )
            agent.context = Context(config=Settings(session_history=True), session_manager=manager)

            result = await compact_conversation(
                agent,
                # 2500 of the fake model's 100k tokens.
                settings=CompactionSettings(threshold=0.025),
                recent_tool_exchanges=1,
            )

            expected_tail = (
                ["pending"] if oversized_prompt else ["two", "recent", "<no text>", "pending"]
            )
            assert [m.first_text() for m in agent.message_history[1:]] == expected_tail
            assert result.tokens_after_estimate <= 2500
            from fast_agent.history.atif_reconstruction import (
                is_export_marker,
                reconstruct_history,
            )

            assert result.archive_file is not None
            restored = reconstruct_history(
                agent.message_history, Path(result.archive_file).parent, agent.name
            )
            assert [m for m in restored if not is_export_marker(m)] == history
        finally:
            reset_session_manager()

    async def test_persists_summary_call_for_trace_accounting(self, tmp_path, monkeypatch):
        monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        reset_session_manager()
        try:
            agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"), summary="the summary")
            agent.context = Context(
                config=Settings(session_history=True),
                session_manager=SessionManager(
                    cwd=workspace,
                    home_override=workspace / ".fast-agent",
                    respect_env_override=False,
                ),
            )

            await compact_conversation(
                agent, settings=CompactionSettings(keep_turns=1), instructions="focus"
            )

            summary = next(m for m in agent.message_history if is_compaction_message(m))
            block = (summary.channels or {})[FAST_AGENT_COMPACTION_CHANNEL][0]
            assert isinstance(block, TextContent)
            metadata = json.loads(block.text)
            # Exactly what the summarizer received and returned.
            assert metadata["summary_request"] == agent.llm.requests[0][-1].first_text()
            response = PromptMessageExtended.model_validate(metadata["summary_response"])
            assert response.role == "assistant"
            assert response.first_text() == "the summary"
        finally:
            reset_session_manager()

    async def test_no_home_skips_archive_session_writes(self, tmp_path, monkeypatch):
        monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
        monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.chdir(workspace)
        reset_session_manager()
        try:
            history = _turn("one", "1") + _turn("two", "2")
            agent = _FakeAgent(history, summary="checkpoint summary")
            settings_obj = Settings(session_history=True)
            settings_obj._fast_agent_no_home = True
            agent.context = Context(config=settings_obj)
            settings = CompactionSettings(keep_turns=1)

            result = await compact_conversation(agent, settings=settings)

            assert result.archive_file is None
            assert not (workspace / ".fast-agent").exists()
        finally:
            reset_session_manager()

    async def test_persist_compacted_session_explicit_no_home_short_circuits(self, monkeypatch):
        agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))

        def fail_session_persistence_enabled(_agent: object) -> bool:
            raise AssertionError(
                "session persistence should not be checked in explicit no_home mode"
            )

        monkeypatch.setattr(
            "fast_agent.history.compaction._session_persistence_enabled",
            fail_session_persistence_enabled,
        )

        await persist_compacted_session(agent, no_home=True)


@pytest.mark.unit
class TestUsageEstimateOverride:
    def test_add_turn_clears_estimate(self):
        from fast_agent.llm.provider_types import Provider
        from fast_agent.llm.usage_tracking import (
            CompletionTokenUsage,
            PromptTokenUsage,
            TurnUsage,
            UsageSchema,
        )

        usage = UsageAccumulator()
        usage.set_context_estimate(1234)
        assert usage.current_context_tokens == 1234

        usage.add_turn(
            TurnUsage(
                provider=Provider.OPENAI,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model="fake",
                prompt=PromptTokenUsage(total=400),
                completion=CompletionTokenUsage(total=40),
            )
        )
        assert usage.current_context_tokens != 1234

    def test_context_estimate_does_not_change_usage_summary(self):
        from fast_agent.llm.provider_types import Provider
        from fast_agent.llm.usage_tracking import (
            CompletionTokenUsage,
            PromptTokenUsage,
            TurnUsage,
            UsageSchema,
        )

        usage = UsageAccumulator()
        usage.add_turn(
            TurnUsage(
                provider=Provider.OPENAI,
                usage_schema=UsageSchema.OPENAI_CHAT,
                model="fake",
                prompt=PromptTokenUsage(total=400),
                completion=CompletionTokenUsage(total=40),
            )
        )

        assert usage.summary.prompt.total == 400
        assert usage.summary.completion.total == 40
        assert usage.summary.total == 440

        usage.set_context_estimate(123)

        assert usage.current_context_tokens == 123
        assert usage.summary.prompt.total == 400
        assert usage.summary.completion.total == 40
        assert usage.summary.total == 440
        assert usage.get_summary()["current_context_tokens"] == 123
        assert usage.get_summary()["total"] == 440


@pytest.mark.anyio
async def test_archival_failure_preserves_original_history(tmp_path, monkeypatch):
    from fast_agent.history.compaction import CompactionError

    agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))
    agent.context = Context(
        config=Settings(session_history=True),
        session_manager=SessionManager(cwd=tmp_path, session_format=8),
    )
    before = list(agent.message_history)
    monkeypatch.setattr("fast_agent.history.compaction._archive_history", lambda *_: None)
    with pytest.raises(CompactionError, match="history unchanged"):
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
    assert agent.message_history == before


@pytest.mark.anyio
async def test_disabled_persistence_compacts_but_cannot_claim_full_export(tmp_path):
    from fast_agent.history.atif_reconstruction import (
        HistoryReconstructionError,
        reconstruct_history,
    )

    agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))
    agent.context = Context(config=Settings(session_history=False))
    result = await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
    assert result.archive_file is None
    with pytest.raises(HistoryReconstructionError):
        reconstruct_history(agent.message_history, tmp_path, agent.name)


def test_archives_are_atomic_unique_and_never_overwrite(tmp_path, monkeypatch):
    from fast_agent.history.compaction import _archive_history
    from fast_agent.mcp.prompt_serialization import load_messages

    manager = SessionManager(
        session_format=8,
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
    )
    agent = _FakeAgent(_turn("one", "1") + _turn("two", "2"))
    agent.context = Context(config=Settings(session_history=True), session_manager=manager)
    first = _archive_history(agent, agent.message_history)
    second = _archive_history(agent, agent.message_history)
    assert first and second and first != second
    assert load_messages(first) == agent.message_history
    assert load_messages(second) == agent.message_history
    original = Path(first).read_bytes()

    def fail_link(*args):
        raise FileExistsError("collision")

    monkeypatch.setattr("fast_agent.history.compaction.os.link", fail_link)
    assert _archive_history(agent, agent.message_history) is None
    assert Path(first).read_bytes() == original
    assert not list(Path(first).parent.glob(".compaction-*"))
    assert len(list(Path(first).parent.glob("compacted_*"))) == 2

    def partial_write(messages, filename):
        Path(filename).write_text("{")
        raise OSError("partial write")

    monkeypatch.setattr("fast_agent.mcp.prompt_serialization.save_messages", partial_write)
    assert _archive_history(agent, agent.message_history) is None
    assert len(list(Path(first).parent.glob("compacted_*"))) == 2
    assert not list(Path(first).parent.glob(".compaction-*"))


def test_llm_layer_does_not_import_harness_compaction() -> None:
    """Providers read compaction facts from settings; harness policy stays in history/."""
    import ast

    import fast_agent.llm

    root = Path(fast_agent.llm.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(module.startswith("fast_agent.history.compaction") for module in modules):
                offenders.append(str(path.relative_to(root)))

    assert offenders == []


@pytest.mark.parametrize(
    ("prompt", "file_text", "custom"),
    [
        (None, None, False),
        ("   ", None, False),
        ("Keep every file path.", None, True),
        ("prompt.md", "From file.", True),
        # An empty prompt file falls back to the built-in prompt.
        ("prompt.md", "  \n", False),
    ],
)
def test_custom_prompt_flag_matches_prompt_resolution(
    tmp_path: Path, prompt: str | None, file_text: str | None, custom: bool
) -> None:
    if file_text is not None:
        (tmp_path / "prompt.md").write_text(file_text, encoding="utf-8")
    settings = CompactionSettings(prompt=prompt)
    settings._config_file = str(tmp_path / "fastagent.config.yaml")

    assert settings.has_custom_prompt is custom
    # The flag providers read agrees with the harness's resolved prompt.
    assert (resolve_compaction_prompt(settings) != DEFAULT_COMPACTION_PROMPT) is custom

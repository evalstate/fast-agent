"""Unit tests for the hook loader."""

from dataclasses import fields
from pathlib import Path

import pytest

from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.mcp.helpers.content_helpers import text_content
from fast_agent.tools.hook_loader import (
    VALID_HOOK_TYPES,
    _create_hook_wrapper,
    load_hook_function,
    load_tool_runner_hooks,
)
from fast_agent.types import PromptMessageExtended


def _write_hooks(directory: Path, source: str) -> Path:
    hook_file = directory / "hooks.py"
    hook_file.write_text(source)
    return hook_file


@pytest.mark.unit
class TestLoadHookFunction:
    """Tests for load_hook_function."""

    def test_valid_spec_loads_function(self, tmp_path: Path):
        hook_file = _write_hooks(tmp_path, "async def my_hook(ctx):\n    pass\n")

        func = load_hook_function(f"{hook_file}:my_hook")

        assert callable(func)
        assert func.__name__ == "my_hook"

    def test_invalid_spec_missing_colon(self):
        with pytest.raises(AgentConfigError) as exc_info:
            load_hook_function("hooks.py")

        assert "Invalid hook spec" in str(exc_info.value)
        assert "Expected format" in str(exc_info.value)

    def test_missing_file_raises_error(self, tmp_path: Path):
        with pytest.raises(AgentConfigError, match="not found"):
            load_hook_function(f"{tmp_path / 'nonexistent.py'}:my_hook")

    @pytest.mark.parametrize(
        ("source", "message"),
        [
            pytest.param("async def other_hook(ctx):\n    pass\n", "not found", id="missing"),
            # Hook functions must be async because wrappers await them.
            pytest.param("def my_hook(ctx):\n    pass\n", "must be async", id="sync"),
            pytest.param('my_hook = "not a function"\n', "not callable", id="non-callable"),
            # A present None attribute should not be reported as missing.
            pytest.param("my_hook = None\n", "not callable", id="none-attribute"),
        ],
    )
    def test_invalid_hook_attribute_raises_error(self, tmp_path: Path, source: str, message: str):
        hook_file = _write_hooks(tmp_path, source)

        with pytest.raises(AgentConfigError) as exc_info:
            load_hook_function(f"{hook_file}:my_hook")

        assert message in str(exc_info.value)

    def test_relative_path_with_base_path(self, tmp_path: Path):
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        _write_hooks(subdir, "async def relative_hook(ctx):\n    pass\n")

        func = load_hook_function("hooks.py:relative_hook", base_path=subdir)

        assert callable(func)
        assert func.__name__ == "relative_hook"


@pytest.mark.unit
class TestLoadToolRunnerHooks:
    """Tests for load_tool_runner_hooks."""

    def test_creates_hooks_from_config(self, tmp_path: Path):
        hook_file = _write_hooks(
            tmp_path, "async def before_hook(ctx): pass\nasync def after_hook(ctx): pass\n"
        )
        config = {
            "before_llm_call": f"{hook_file}:before_hook",
            "after_llm_call": f"{hook_file}:after_hook",
        }

        hooks = load_tool_runner_hooks(config, base_path=tmp_path)

        assert hooks is not None
        assert hooks.before_llm_call is not None
        assert hooks.after_llm_call is not None
        assert hooks.before_tool_call is None
        assert hooks.after_tool_call is None

    def test_invalid_hook_type_raises_error(self, tmp_path: Path):
        hook_file = _write_hooks(tmp_path, "async def my_hook(ctx):\n    pass\n")

        with pytest.raises(AgentConfigError, match="Invalid hook types"):
            load_tool_runner_hooks({"invalid_hook_type": f"{hook_file}:my_hook"})

    @pytest.mark.parametrize("config", [None, {}])
    def test_empty_config_returns_none(self, config: dict[str, str] | None):
        assert load_tool_runner_hooks(config) is None

    def test_all_valid_hook_types(self, tmp_path: Path):
        hook_types = (
            "before_llm_call",
            "after_llm_call",
            "before_tool_call",
            "after_tool_call",
            "after_turn_complete",
        )
        hook_file = _write_hooks(
            tmp_path, "".join(f"async def {name}(ctx): pass\n" for name in hook_types)
        )

        hooks = load_tool_runner_hooks({name: f"{hook_file}:{name}" for name in hook_types})

        assert hooks is not None
        for name in hook_types:
            assert getattr(hooks, name) is not None

    @pytest.mark.asyncio
    async def test_hook_wrappers_build_expected_contexts(self):
        """Wrapper signatures should both pass a HookContext to the user's hook."""
        seen: list[tuple[str, str, object]] = []

        class MockAgent:
            pass

        class MockRunner:
            _agent = MockAgent()

        async def record_hook(ctx):
            seen.append((ctx.hook_type, ctx.message.all_text(), ctx.agent))

        runner = MockRunner()
        before_wrapper = _create_hook_wrapper(record_hook, "before_llm_call")
        message_wrapper = _create_hook_wrapper(record_hook, "after_llm_call")
        message = PromptMessageExtended(role="assistant", content=[text_content("done")])

        await before_wrapper(runner, [])
        await message_wrapper(runner, message)

        assert seen == [
            ("before_llm_call", "", runner._agent),
            ("after_llm_call", "done", runner._agent),
        ]


@pytest.mark.unit
def test_valid_hook_types_match_tool_runner_hook_fields():
    """Config hook names should stay aligned with the ToolRunnerHooks fields."""
    assert VALID_HOOK_TYPES == frozenset(field.name for field in fields(ToolRunnerHooks))

from __future__ import annotations

from fast_agent.config import Settings, apply_isolation
from fast_agent.plugins.models import (
    PluginPostUserTurnSpec,
    PluginToolCallReviewSpec,
    PluginToolSpec,
)


def test_apply_isolation_clears_plugin_extensions_and_reviewers() -> None:
    settings = Settings()
    settings.session_history = True
    settings.plugins.enabled = ["demo"]
    settings._plugin_post_user_turn = (
        PluginPostUserTurnSpec(plugin_name="demo", handler="/tmp/demo.py:post_turn"),
    )
    settings._plugin_tools = (
        PluginToolSpec(
            plugin_name="demo",
            name="demo_tool",
            description="demo",
            handler="/tmp/demo.py:demo_tool",
        ),
    )
    settings._plugin_tool_call_review = (
        PluginToolCallReviewSpec(plugin_name="demo", handler="/tmp/demo.py:review"),
    )

    apply_isolation(settings)

    assert settings.session_history is False
    assert settings.logger.type == "none"
    assert settings.otel is None
    assert settings.skills.directories == []
    assert settings.plugins.enabled == []
    assert settings.commands is None
    assert settings._plugin_post_user_turn == ()
    assert settings._plugin_tools == ()
    assert settings._plugin_tool_call_review == ()

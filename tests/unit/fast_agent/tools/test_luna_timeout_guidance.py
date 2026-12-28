from fast_agent.tools.shell_tool_definitions import build_luna_exec_tool, build_ptc_shell_tool


def test_luna_timeout_guidance_changes_only_the_top_level_description() -> None:
    tool = build_luna_exec_tool(shell_name="bash")
    description = tool.description
    assert description is not None

    assert "Omit `timeout` for ordinary commands" in description
    assert "intentionally bounding disposable exploratory work" in description
    assert "complete required work without blindly repeating" in description
    assert set(tool.input_schema["properties"]) == {
        "background",
        "command",
        "timeout",
        "working_directory",
    }
    assert tool.input_schema["properties"]["timeout"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 600,
        "description": (
            "Optional foreground hard deadline in seconds. Suppresses "
            "normal auto-yield and terminates the process group on expiry."
        ),
    }


def test_luna_and_ptc_shell_docstrings_clarify_background_vs_foreground_exit_lifecycle() -> None:
    for tool in (build_luna_exec_tool(shell_name="bash"), build_ptc_shell_tool(shell_name="bash")):
        description = tool.description or ""
        bg_desc = tool.input_schema["properties"]["background"]["description"]

        assert (
            "detached persistent session that survives when the agent session exits" in description
        )
        assert "process(action='stop', ...)" in description
        assert "session-scoped and terminated when the agent session exits" in description
        assert "Do not use shell `&`, `nohup`, or `disown`." in description
        assert "survives when the agent session exits" in bg_desc

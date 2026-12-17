import inspect

import click
import pytest
import typer
from typer.testing import CliRunner

from fast_agent.cli.commands import go as go_command
from fast_agent.cli.commands import serve as serve_command


def test_serve_http_host_defaults_to_loopback() -> None:
    host_default = inspect.signature(serve_command.serve).parameters["host"].default

    assert host_default.default == "127.0.0.1"


def test_serve_a2a_host_defaults_to_loopback() -> None:
    host_default = inspect.signature(serve_command.serve_a2a).parameters["host"].default

    assert host_default.default == "127.0.0.1"


def test_serve_security_warnings_for_wildcard_host() -> None:
    messages = serve_command._serve_security_warning_messages(
        transport=serve_command.ServeTransport.HTTP,
        host="0.0.0.0",
        shell=False,
    )

    assert len(messages) == 1
    assert "exposes fast-agent to remote network clients" in messages[0]


def test_serve_security_warnings_for_wildcard_host_with_shell() -> None:
    messages = serve_command._serve_security_warning_messages(
        transport=serve_command.ServeTransport.HTTP,
        host="0.0.0.0",
        shell=True,
    )

    assert len(messages) == 2
    assert "[bold red]" in messages[1]
    assert "shell execution tool is available to remote callers" in messages[1]


def test_serve_security_warnings_for_a2a_wildcard_host_with_shell() -> None:
    messages = serve_command._serve_security_warning_messages(
        transport=serve_command.ServeTransport.A2A,
        host="0.0.0.0",
        shell=True,
    )

    assert len(messages) == 2
    assert "exposes fast-agent to remote network clients" in messages[0]
    assert "shell execution tool is available to remote callers" in messages[1]


def test_serve_security_warnings_for_shell_on_loopback() -> None:
    messages = serve_command._serve_security_warning_messages(
        transport=serve_command.ServeTransport.HTTP,
        host="127.0.0.1",
        shell=True,
    )

    assert len(messages) == 1
    assert "--shell is enabled" in messages[0]
    assert "remote callers" not in messages[0]


def test_serve_security_warnings_for_shell_on_stdio_and_acp() -> None:
    for transport in (serve_command.ServeTransport.STDIO, serve_command.ServeTransport.ACP):
        messages = serve_command._serve_security_warning_messages(
            transport=transport,
            host="0.0.0.0",
            shell=True,
        )

        assert len(messages) == 1
        assert "--shell is enabled" in messages[0]
        assert "remote callers" not in messages[0]


def test_serve_security_warnings_remote_bind_only_for_http_and_a2a() -> None:
    assert (
        serve_command._serve_security_warning_messages(
            transport=serve_command.ServeTransport.HTTP,
            host="127.0.0.1",
            shell=False,
        )
        == []
    )
    assert (
        serve_command._serve_security_warning_messages(
            transport=serve_command.ServeTransport.HTTP,
            host="localhost",
            shell=False,
        )
        == []
    )
    assert serve_command._serve_security_warning_messages(
        transport=serve_command.ServeTransport.HTTP,
        host="192.168.1.10",
        shell=False,
    )
    assert (
        serve_command._serve_security_warning_messages(
            transport=serve_command.ServeTransport.STDIO,
            host="0.0.0.0",
            shell=False,
        )
        == []
    )
    assert (
        serve_command._serve_security_warning_messages(
            transport=serve_command.ServeTransport.ACP,
            host="0.0.0.0",
            shell=False,
        )
        == []
    )


def test_run_async_agent_passes_serve_mode() -> None:
    run_kwargs = go_command._build_run_agent_kwargs(
        name="test-agent",
        instruction="test instruction",
        config_path=None,
        servers=None,
        urls=None,
        auth=None,
        client_metadata_url=None,
        agent_cards=None,
        card_tools=None,
        model=None,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=None,
        stdio_commands=None,
        agent_name="agent",
        target_agent_name=None,
        skills_directory=None,
        home=None,
        shell_enabled=False,
        mode="serve",
        transport="http",
        host="127.0.0.1",
        port=9123,
        tool_description=None,
        tool_name_template=None,
        instance_scope="shared",
        permissions_enabled=True,
        reload=False,
        watch=False,
    )

    assert run_kwargs["mode"] == "serve"
    assert run_kwargs["transport"] == "http"
    assert run_kwargs["host"] == "127.0.0.1"
    assert run_kwargs["port"] == 9123
    assert run_kwargs["instance_scope"] == "shared"


def test_serve_command_builds_run_request() -> None:
    ctx = typer.Context(click.Command("serve"))
    request = serve_command._build_run_request(
        ctx=ctx,
        name="fast-agent",
        instruction=None,
        config_path=None,
        servers=None,
        agent_cards=["./agents"],
        card_tools=["./tool-cards"],
        urls=None,
        auth=None,
        client_metadata_url=None,
        model=None,
        skills_dir=None,
        home=None,
        no_home=False,
        npx=None,
        uvx=None,
        stdio="python tool_server.py",
        transport=serve_command.ServeTransport.STDIO,
        host="127.0.0.1",
        port=7010,
        shell=False,
        instance_scope=serve_command.InstanceScope.CONNECTION,
        no_permissions=False,
        reload=True,
        watch=False,
    )

    assert request.mode == "serve"
    assert request.transport == "stdio"
    assert request.host == "127.0.0.1"
    assert request.port == 7010
    assert request.instance_scope == "connection"
    assert request.agent_cards == ["./agents"]
    assert request.card_tools == ["./tool-cards"]
    assert request.reload is True
    assert request.watch is False
    assert request.startup_mcp_servers is not None
    first_stdio_config = next(iter(request.startup_mcp_servers.values()))
    assert first_stdio_config.command == "python"
    assert first_stdio_config.args == ["tool_server.py"]


def test_serve_command_no_home_forces_permissions_disabled() -> None:
    ctx = typer.Context(click.Command("serve"))
    request = serve_command._build_run_request(
        ctx=ctx,
        name="fast-agent",
        instruction=None,
        config_path=None,
        servers=None,
        agent_cards=None,
        card_tools=None,
        urls=None,
        auth=None,
        client_metadata_url=None,
        model=None,
        skills_dir=None,
        home=None,
        no_home=True,
        npx=None,
        uvx=None,
        stdio=None,
        transport=serve_command.ServeTransport.ACP,
        host="127.0.0.1",
        port=7010,
        shell=False,
        instance_scope=serve_command.InstanceScope.CONNECTION,
        no_permissions=False,
        reload=False,
        watch=False,
    )

    assert request.no_home is True
    assert request.permissions_enabled is False


def test_serve_command_builds_request_with_missing_shell_cwd_override() -> None:
    ctx = typer.Context(click.Command("serve"))
    request = serve_command._build_run_request(
        ctx=ctx,
        name="fast-agent",
        instruction=None,
        config_path=None,
        servers=None,
        agent_cards=None,
        card_tools=None,
        urls=None,
        auth=None,
        client_metadata_url=None,
        model=None,
        skills_dir=None,
        home=None,
        no_home=False,
        npx=None,
        uvx=None,
        stdio=None,
        transport=serve_command.ServeTransport.ACP,
        host="127.0.0.1",
        port=7010,
        shell=False,
        instance_scope=serve_command.InstanceScope.CONNECTION,
        no_permissions=False,
        reload=False,
        watch=False,
        missing_shell_cwd=serve_command.MissingShellCwdPolicy.ERROR,
    )

    assert request.missing_shell_cwd_policy == "error"


def test_serve_command_rejects_watch_for_mcp_serve() -> None:
    ctx = typer.Context(click.Command("serve"))

    with pytest.raises(typer.BadParameter, match="--watch is not supported"):
        serve_command._build_run_request(
            ctx=ctx,
            name="fast-agent",
            instruction=None,
            config_path=None,
            servers=None,
            agent_cards=None,
            card_tools=None,
            urls=None,
            auth=None,
            client_metadata_url=None,
            model=None,
            skills_dir=None,
            home=None,
            no_home=False,
            npx=None,
            uvx=None,
            stdio=None,
            transport=serve_command.ServeTransport.HTTP,
            host="127.0.0.1",
            port=7010,
            shell=False,
            instance_scope=serve_command.InstanceScope.CONNECTION,
            no_permissions=False,
            reload=False,
            watch=True,
        )


def test_resolve_instance_scope_defaults_acp_to_connection() -> None:
    ctx = typer.Context(click.Command("serve"))
    ctx.set_parameter_source("instance_scope", click.core.ParameterSource.DEFAULT)

    resolved = serve_command._resolve_instance_scope(
        ctx,
        transport=serve_command.ServeTransport.ACP,
        instance_scope=serve_command.InstanceScope.SHARED,
    )

    assert resolved == serve_command.InstanceScope.CONNECTION


def test_resolve_instance_scope_rejects_explicit_shared_for_acp() -> None:
    ctx = typer.Context(click.Command("serve"))
    ctx.set_parameter_source("instance_scope", click.core.ParameterSource.COMMANDLINE)

    with pytest.raises(typer.BadParameter, match="ACP is always connection-scoped"):
        serve_command._resolve_instance_scope(
            ctx,
            transport=serve_command.ServeTransport.ACP,
            instance_scope=serve_command.InstanceScope.SHARED,
        )


def test_resolve_instance_scope_rejects_explicit_request_for_acp() -> None:
    ctx = typer.Context(click.Command("serve"))
    ctx.set_parameter_source("instance_scope", click.core.ParameterSource.COMMANDLINE)

    with pytest.raises(typer.BadParameter, match="ACP is always connection-scoped"):
        serve_command._resolve_instance_scope(
            ctx,
            transport=serve_command.ServeTransport.ACP,
            instance_scope=serve_command.InstanceScope.REQUEST,
        )


# Tests for _check_remote_shell_safety


def test_check_remote_shell_safety_refuses_remote_shell_without_auth() -> None:
    with pytest.raises(typer.BadParameter, match="--shell"):
        serve_command._check_remote_shell_safety(
            transport=serve_command.ServeTransport.HTTP,
            host="0.0.0.0",
            shell=True,
            allow_remote_shell=False,
        )


def test_check_remote_shell_safety_error_mentions_serve_oauth_and_allow_flag() -> None:
    with pytest.raises(typer.BadParameter) as exc_info:
        serve_command._check_remote_shell_safety(
            transport=serve_command.ServeTransport.HTTP,
            host="0.0.0.0",
            shell=True,
            allow_remote_shell=False,
        )
    message = str(exc_info.value)
    assert "FAST_AGENT_SERVE_OAUTH" in message
    assert "--allow-remote-shell" in message


def test_check_remote_shell_safety_allow_flag_permits_remote_shell() -> None:
    serve_command._check_remote_shell_safety(
        transport=serve_command.ServeTransport.HTTP,
        host="0.0.0.0",
        shell=True,
        allow_remote_shell=True,
    )


def test_check_remote_shell_safety_loopback_host_permits_shell_without_flag() -> None:
    serve_command._check_remote_shell_safety(
        transport=serve_command.ServeTransport.HTTP,
        host="127.0.0.1",
        shell=True,
        allow_remote_shell=False,
    )


def test_check_remote_shell_safety_no_shell_remote_host_is_fine() -> None:
    serve_command._check_remote_shell_safety(
        transport=serve_command.ServeTransport.HTTP,
        host="0.0.0.0",
        shell=False,
        allow_remote_shell=False,
    )


def test_check_remote_shell_safety_stdio_transport_remote_shell_is_fine() -> None:
    serve_command._check_remote_shell_safety(
        transport=serve_command.ServeTransport.STDIO,
        host="0.0.0.0",
        shell=True,
        allow_remote_shell=False,
    )


def test_check_remote_shell_safety_a2a_remote_shell_refused_without_auth() -> None:
    with pytest.raises(typer.BadParameter, match="--shell"):
        serve_command._check_remote_shell_safety(
            transport=serve_command.ServeTransport.A2A,
            host="0.0.0.0",
            shell=True,
            allow_remote_shell=False,
        )


def test_check_remote_shell_safety_serve_oauth_env_permits_remote_shell(monkeypatch) -> None:
    monkeypatch.setenv("FAST_AGENT_SERVE_OAUTH", "huggingface")
    serve_command._check_remote_shell_safety(
        transport=serve_command.ServeTransport.HTTP,
        host="0.0.0.0",
        shell=True,
        allow_remote_shell=False,
    )


def test_build_run_request_refuses_remote_shell_without_auth() -> None:
    ctx = typer.Context(click.Command("serve"))

    with pytest.raises(typer.BadParameter, match="--shell"):
        serve_command._build_run_request(
            ctx=ctx,
            name="fast-agent",
            instruction=None,
            config_path=None,
            servers=None,
            agent_cards=None,
            card_tools=None,
            urls=None,
            auth=None,
            client_metadata_url=None,
            model=None,
            skills_dir=None,
            home=None,
            no_home=False,
            npx=None,
            uvx=None,
            stdio=None,
            transport=serve_command.ServeTransport.HTTP,
            host="0.0.0.0",
            port=7010,
            shell=True,
            instance_scope=serve_command.InstanceScope.SHARED,
            no_permissions=False,
            reload=False,
            watch=False,
        )


def test_serve_http_remote_shell_refused_via_cli(monkeypatch) -> None:
    captured: list[object] = []

    def fake_run_request(request: object) -> None:
        captured.append(request)

    monkeypatch.setattr(serve_command, "run_request", fake_run_request)

    result = CliRunner().invoke(
        serve_command.app,
        [
            "--transport",
            "http",
            "--host",
            "0.0.0.0",
            "--shell",
            "--model",
            "passthrough",
            "--no-home",
        ],
    )

    assert result.exit_code != 0
    assert len(captured) == 0
    assert "FAST_AGENT_SERVE_OAUTH" in (result.output + (result.stderr or ""))


def test_serve_http_remote_shell_allowed_via_allow_flag(monkeypatch) -> None:
    captured: list[object] = []

    def fake_run_request(request: object) -> None:
        captured.append(request)

    monkeypatch.setattr(serve_command, "run_request", fake_run_request)

    result = CliRunner().invoke(
        serve_command.app,
        [
            "--transport",
            "http",
            "--host",
            "0.0.0.0",
            "--shell",
            "--allow-remote-shell",
            "--model",
            "passthrough",
            "--no-home",
        ],
    )

    assert result.exit_code == 0
    assert len(captured) == 1


def test_serve_http_remote_shell_allowed_via_serve_oauth_env(monkeypatch) -> None:
    captured: list[object] = []

    def fake_run_request(request: object) -> None:
        captured.append(request)

    monkeypatch.setattr(serve_command, "run_request", fake_run_request)
    monkeypatch.setenv("FAST_AGENT_SERVE_OAUTH", "huggingface")

    result = CliRunner().invoke(
        serve_command.app,
        [
            "--transport",
            "http",
            "--host",
            "0.0.0.0",
            "--shell",
            "--model",
            "passthrough",
            "--no-home",
        ],
    )

    assert result.exit_code == 0
    assert len(captured) == 1


def test_serve_a2a_remote_shell_refused_via_cli(monkeypatch) -> None:
    captured: list[object] = []

    def fake_run_request(request: object) -> None:
        captured.append(request)

    monkeypatch.setattr(serve_command, "run_request", fake_run_request)

    result = CliRunner().invoke(
        serve_command.app,
        [
            "a2a",
            "--host",
            "0.0.0.0",
            "--shell",
            "--model",
            "passthrough",
            "--no-home",
        ],
    )

    assert result.exit_code != 0
    assert len(captured) == 0

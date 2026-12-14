from acp.schema import EnvVariable, HttpHeader, HttpMcpServer, McpServerStdio, SseMcpServer

from fast_agent.acp.server.mcp_server_conversion import convert_acp_mcp_server


def test_convert_stdio_session_mcp_server() -> None:
    settings = convert_acp_mcp_server(
        McpServerStdio(
            name="filesystem",
            command="/usr/bin/python",
            args=["server.py", "--stdio"],
            env=[
                EnvVariable(name="API_KEY", value="secret"),
                EnvVariable(name="MODE", value="test"),
            ],
        )
    )

    assert settings.name == "filesystem"
    assert settings.transport == "stdio"
    assert settings.command == "/usr/bin/python"
    assert settings.args == ["server.py", "--stdio"]
    assert settings.env == {"API_KEY": "secret", "MODE": "test"}
    assert settings.cwd is None


def test_convert_stdio_session_mcp_server_preserves_session_cwd() -> None:
    from fast_agent.acp.server.session_runtime import ACPServerSessionRuntime

    stdio_server = McpServerStdio(
        name="filesystem",
        command="/usr/bin/python",
        args=["server.py", "--stdio"],
        env=[],
    )
    settings = convert_acp_mcp_server(stdio_server, cwd="/workspace/project")
    assert settings.cwd == "/workspace/project"

    requested = ACPServerSessionRuntime._copy_requested_mcp_servers(
        [stdio_server],
        cwd="/workspace/project",
    )
    assert requested["filesystem"].server_config is not None
    assert requested["filesystem"].server_config.cwd == "/workspace/project"


def test_convert_http_session_mcp_server() -> None:
    settings = convert_acp_mcp_server(
        HttpMcpServer(
            name="docs",
            type="http",
            url="https://example.com/mcp",
            headers=[
                HttpHeader(name="Authorization", value="Bearer token"),
                HttpHeader(name="X-Client", value="pytest"),
            ],
        )
    )

    assert settings.name == "docs"
    assert settings.transport == "http"
    assert settings.url == "https://example.com/mcp"
    assert settings.headers == {
        "Authorization": "Bearer token",
        "X-Client": "pytest",
    }


def test_convert_sse_session_mcp_server() -> None:
    settings = convert_acp_mcp_server(
        SseMcpServer(
            name="events",
            type="sse",
            url="https://example.com/sse",
            headers=[HttpHeader(name="X-API-Key", value="secret")],
        )
    )

    assert settings.name == "events"
    assert settings.transport == "sse"
    assert settings.url == "https://example.com/sse"
    assert settings.headers == {"X-API-Key": "secret"}


def test_acp_proxy_transport_is_explicitly_rejected() -> None:
    import pytest
    from acp.exceptions import RequestError
    from acp.schema import AcpMcpServer

    with pytest.raises(RequestError) as exc_info:
        convert_acp_mcp_server(AcpMcpServer(name="proxy", server_id="client-server", type="acp"))
    assert exc_info.value.code == -32602

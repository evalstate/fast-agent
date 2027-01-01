"""Integration tests for the MCP stderr handler's file-like interface."""

import os

import pytest

from fast_agent.mcp.logger_textio import LoggerTextIO, get_stderr_handler


@pytest.mark.integration
def test_logger_textio_fileno():
    with LoggerTextIO("test-server") as logger_io:
        message = b"Test message\n"
        assert os.write(logger_io.fileno(), message) == len(message)


@pytest.mark.integration
def test_get_stderr_handler():
    delivered: list[str] = []
    with get_stderr_handler("test-handler", on_line=delivered.append) as handler:
        assert isinstance(handler, LoggerTextIO)
        assert handler.server_name == "test-handler"

        handler.write("Test message\n")
        assert delivered == ["Test message"]

"""The browser callback and the live UI's paste prompt race for the authorization."""

from __future__ import annotations

import asyncio
import socket
import threading
from contextlib import suppress
from dataclasses import replace
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
import pytest

from fast_agent.mcp import oauth_client
from fast_agent.mcp.oauth_client import (
    OAuthCallbackRejectedError,
    OAuthCallbackTimeoutError,
    OAuthFlowCancelledError,
    _handle_oauth_callback,
    _OAuthCallbackContext,
)
from fast_agent.mcp.oauth_prompt import use_live_oauth_callback_prompt

if TYPE_CHECKING:
    from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest


def _context() -> _OAuthCallbackContext:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return _OAuthCallbackContext(
        event_handler=None,
        server_name="demo",
        emit_console_output=True,
        abort_event=None,
        selected_redirect_port=port,
        redirect_path="/callback",
        allow_paste_fallback=True,
        authorization_url="https://auth.example/authorize",
    )


@pytest.mark.asyncio
async def test_browser_callback_wins_and_dismisses_the_prompt() -> None:
    context = _context()
    shown: asyncio.Future[OAuthCallbackPromptRequest] = asyncio.Future()
    dismissed = asyncio.Event()

    async def prompt(request: OAuthCallbackPromptRequest) -> str | None:
        shown.set_result(request)
        try:
            await asyncio.Event().wait()
        finally:
            dismissed.set()
        return None

    with use_live_oauth_callback_prompt(prompt):
        flow = asyncio.create_task(_handle_oauth_callback(context))
        request = await asyncio.wait_for(shown, 3)
        assert request.awaiting_browser
        assert request.authorization_url == context.authorization_url
        async with httpx.AsyncClient(trust_env=False) as client:
            await client.get(
                f"http://127.0.0.1:{context.selected_redirect_port}/callback?code=c1&state=s1"
            )
        result = await asyncio.wait_for(flow, 3)

    assert result.endswith(f":{context.selected_redirect_port}/callback?code=c1&state=s1")
    assert dismissed.is_set()


@pytest.mark.asyncio
async def test_pasted_url_completes_without_a_browser_callback() -> None:
    async def prompt(request: OAuthCallbackPromptRequest) -> str | None:
        return f"{request.redirect_uri}?code=c2&state=s2"

    with use_live_oauth_callback_prompt(prompt):
        result = await asyncio.wait_for(_handle_oauth_callback(_context()), 3)

    assert result.endswith("/callback?code=c2&state=s2")


@pytest.mark.asyncio
async def test_dismissing_the_prompt_cancels_authorization() -> None:
    async def prompt(_request: OAuthCallbackPromptRequest) -> str | None:
        return None

    with use_live_oauth_callback_prompt(prompt), pytest.raises(OAuthFlowCancelledError):
        await asyncio.wait_for(_handle_oauth_callback(_context()), 3)


@pytest.mark.asyncio
async def test_cancellation_does_not_wait_for_the_callback_listener() -> None:
    shown = asyncio.Event()

    async def prompt(_request: OAuthCallbackPromptRequest) -> str | None:
        shown.set()
        await asyncio.Event().wait()
        return None

    with use_live_oauth_callback_prompt(prompt):
        flow = asyncio.create_task(_handle_oauth_callback(_context()))
        await asyncio.wait_for(shown.wait(), 3)
        flow.cancel()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(flow, 3)
        assert flow.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("paste", [False, True], ids=["listener", "stdin"])
async def test_non_live_cancellation_does_not_wait_for_user_input(
    monkeypatch: pytest.MonkeyPatch, paste: bool
) -> None:
    # No external abort event: cancelling the task must not wait for the browser
    # timeout or for a user to paste a URL. Keep the worker bounded even on failure.
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def wait_for_user(
        _source: object, abort_event: threading.Event | None, **kwargs: object
    ) -> str:
        loop.call_soon_threadsafe(started.set)
        (abort_event or release).wait(10)
        raise OAuthFlowCancelledError("cancelled")

    if paste:
        monkeypatch.setattr(oauth_client, "_read_callback_url_with_abort", wait_for_user)
        flow = asyncio.create_task(oauth_client._capture_pasted_oauth_callback(_context()))
    else:
        monkeypatch.setattr(oauth_client._CallbackServer, "wait", wait_for_user)
        flow = asyncio.create_task(_handle_oauth_callback(_context()))

    try:
        await asyncio.wait_for(started.wait(), 3)
        flow.cancel()
        await asyncio.wait({flow}, timeout=3)
        assert flow.cancelled()
    finally:
        release.set()
        await asyncio.gather(flow, return_exceptions=True)


async def _browser_returns(context: _OAuthCallbackContext, query: str) -> None:
    async with httpx.AsyncClient(trust_env=False) as client:
        await client.get(f"http://127.0.0.1:{context.selected_redirect_port}/callback?{query}")


@pytest.mark.asyncio
async def test_denial_in_the_browser_ends_the_login_without_a_second_prompt() -> None:
    context = _context()
    requests: list[OAuthCallbackPromptRequest] = []
    shown = asyncio.Event()

    async def prompt(request: OAuthCallbackPromptRequest) -> str | None:
        requests.append(request)
        shown.set()
        await asyncio.Event().wait()
        return None

    with use_live_oauth_callback_prompt(prompt):
        flow = asyncio.create_task(_handle_oauth_callback(context))
        await asyncio.wait_for(shown.wait(), 3)
        await _browser_returns(context, "error=access_denied&state=s")
        with pytest.raises(OAuthCallbackRejectedError):
            await asyncio.wait_for(flow, 3)

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_pasted_denial_ends_the_login_without_a_second_prompt() -> None:
    requests: list[OAuthCallbackPromptRequest] = []

    async def prompt(request: OAuthCallbackPromptRequest) -> str | None:
        requests.append(request)
        return f"{request.redirect_uri}?error=access_denied"

    with use_live_oauth_callback_prompt(prompt), pytest.raises(OAuthCallbackRejectedError):
        await asyncio.wait_for(_handle_oauth_callback(_context()), 3)

    assert len(requests) == 1


@pytest.mark.asyncio
async def test_queued_login_is_not_timed_until_its_link_is_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(oauth_client, "_OAUTH_CALLBACK_TIMEOUT_SECONDS", 1)

    async def prompt(request: OAuthCallbackPromptRequest) -> str | None:
        assert request.on_shown is not None
        request.on_shown()
        await asyncio.sleep(0.7)  # Two of these exceed one login's deadline.
        return f"{request.redirect_uri}?code={request.server_name}&state=s"

    first = _context()
    # The default configuration: both logins want the same redirect port.
    second = replace(first, server_name="second")
    with use_live_oauth_callback_prompt(prompt):
        results = await asyncio.wait_for(
            asyncio.gather(_handle_oauth_callback(first), _handle_oauth_callback(second)), 5
        )

    assert [parse_qs(urlsplit(url).query)["code"] for url in results] == [["demo"], ["second"]]


@pytest.mark.asyncio
async def test_shown_link_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oauth_client, "_OAUTH_CALLBACK_TIMEOUT_SECONDS", 0.3)

    async def prompt(request: OAuthCallbackPromptRequest) -> str | None:
        assert request.on_shown is not None
        request.on_shown()
        await asyncio.Event().wait()
        return None

    with use_live_oauth_callback_prompt(prompt), pytest.raises(OAuthCallbackTimeoutError):
        await asyncio.wait_for(_handle_oauth_callback(_context()), 3)


@pytest.mark.asyncio
async def test_link_is_printed_when_the_prompt_cannot_open(
    capsys: pytest.CaptureFixture[str],
) -> None:
    context = _context()
    failed = asyncio.Event()

    async def prompt(_request: OAuthCallbackPromptRequest) -> str | None:
        failed.set()
        raise RuntimeError("no view")

    with use_live_oauth_callback_prompt(prompt):
        flow = asyncio.create_task(_handle_oauth_callback(context))
        await asyncio.wait_for(failed.wait(), 3)
        await asyncio.sleep(0.4)
        await _browser_returns(context, "code=c&state=s")
        await asyncio.wait_for(flow, 3)

    assert context.authorization_url is not None
    assert context.authorization_url in capsys.readouterr().out

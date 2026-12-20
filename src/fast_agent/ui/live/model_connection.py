"""Explicit endpoint discovery and temporary routes for the Live model picker."""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import httpx

from fast_agent.cli.commands.url_parser import normalize_auth_token
from fast_agent.llm.llamacpp_discovery import (
    DEFAULT_LLAMA_CPP_URL,
    DEFAULT_LOCAL_PROBE_TIMEOUT_SECONDS,
    LEGACY_LLAMA_CPP_URL,
    candidate_local_llamacpp_urls,
)
from fast_agent.llm.model_overlays import LoadedModelOverlay, register_ephemeral_model_overlay
from fast_agent.llm.model_url_discovery import (
    ModelUrlAccessDenied,
    ModelUrlDiscoveryCatalog,
    ModelUrlDiscoveryError,
    ModelUrlEmptyCatalog,
    ModelUrlModelListing,
    build_ephemeral_model_url_overlay,
    default_model_url_overlay_name,
    discover_model_url_catalog,
    interrogate_model_url_model,
    normalize_model_url,
)
from fast_agent.llm.reasoning_effort import available_reasoning_values, format_reasoning_setting
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    InputEvent,
    InteractiveSheet,
    KeyEvent,
    PasteEvent,
    SheetStep,
    TextEvent,
    apply_single_line_edit_key,
    step_list_cursor,
)
from fast_agent.ui.model_picker_common import ModelCapabilities
from fast_agent.ui.sheet_hints import action_hint, enter_hint, esc_hint, list_hints
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

type _Field = Literal["url", "auth", "env", "bearer"]
type _Auth = Literal["none", "env", "bearer"]
type _RouteAction = Literal["select", "tune", "save"]

_AUTH_MODES: tuple[_Auth, ...] = ("none", "env", "bearer")
_AUTH_LABELS = {"none": "None", "env": "Environment variable", "bearer": "Session bearer"}
_FIELD_LABELS = {
    "url": "Endpoint URL",
    "auth": "Authentication",
    "env": "Variable name",
    "bearer": "Bearer token",
}
_LIMITS = {"url": 2048, "env": 128, "bearer": 8192}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BEARER = re.compile(r"[\x21-\x7e]+")
_RECONFIGURE = "Reconnect with an environment variable or no authentication to save this route."
_EMPTY_STATUS = "No credentials are used unless you explicitly select them."


class _FormError(ValueError):
    def __init__(self, field: _Field, message: str) -> None:
        super().__init__(message)
        self.field = field


@dataclass(slots=True)
class _Draft:
    value: str = field(default="", repr=False)
    caret: int = 0

    def set(self, value: str) -> None:
        self.value = value
        self.caret = len(value)


@dataclass(slots=True)
class _Route:
    overlay: LoadedModelOverlay
    runtime_window: int | None
    query: str = ""
    saved_spec: str | None = None

    @property
    def spec(self) -> str:
        return self.overlay.name + self.query


def _url_input(value: str) -> str:
    value = re.sub(r"^--model-url(?:\s+|=)", "", value.strip()).strip()
    if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
        return value[1:-1]
    return value


def _sensitive_url(value: str) -> bool:
    # Do not render pasted URL credentials or CLI flags that may be followed by secrets.
    return any(ch in value for ch in "@?#") or "--model-auth" in value.casefold()


def _endpoint(value: str, auth: _Auth) -> str:
    raw = _url_input(value)
    if not raw.casefold().startswith(("http://", "https://")) or any(
        ch.isspace() or not ch.isprintable() or ch == "\\" for ch in raw
    ):
        raise _FormError("url", "Enter a full http:// or https:// URL.")
    if "?" in raw or "#" in raw:
        raise _FormError("url", "Remove the query string or fragment.")
    try:
        parsed = urlsplit(raw)
        if parsed.username is not None or parsed.password is not None:
            raise _FormError("url", "Remove credentials from the URL.")
        if not parsed.hostname or "%" in parsed.netloc:
            raise _FormError("url", "Check the hostname and port.")
        # Runtime clients can use environment proxies, even for loopback hosts.
        if auth != "none" and parsed.scheme != "https":
            raise _FormError("url", "Use HTTPS for credentials, including on localhost.")
        return normalize_model_url(raw).request_base_url
    except _FormError:
        raise
    except (ValueError, ModelUrlDiscoveryError):
        raise _FormError("url", "Check the hostname and port.") from None


_VLLM_URL = "http://localhost:8000/v1"


def _local_urls(config: dict[str, object]) -> tuple[str, ...]:
    """Only probe known loopback addresses, never arbitrary configured hosts."""
    candidates = [os.getenv("LLAMA_CPP_URL"), os.getenv("VLLM_BASE_URL")]
    for provider in ("generic", "openresponses", "openai"):
        candidates.append(os.getenv(f"{provider.upper()}_BASE_URL"))
        section = config.get(provider)
        if isinstance(section, dict):
            candidates.append(section.get("base_url"))
    try:
        candidates.extend(candidate_local_llamacpp_urls())
    except ValueError:  # Invalid LLAMA_ARG_HOST must not hide the default ports.
        candidates.extend((DEFAULT_LLAMA_CPP_URL, LEGACY_LLAMA_CPP_URL))
    candidates.append(_VLLM_URL)
    urls: dict[str, str] = {}
    for candidate in candidates:
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        raw = candidate.strip()
        try:
            url = _endpoint(raw if "://" in raw else f"http://{raw}", "none")
        except _FormError:
            continue
        parsed = urlsplit(url)
        if httpx.URL(url).host not in {"localhost", "127.0.0.1", "::1"}:
            continue
        # Don't offer the same HTTP server twice for a configured IPv4
        # loopback address and a default localhost URL. Keep TLS names distinct.
        key = url
        if parsed.scheme == "http" and parsed.hostname == "127.0.0.1":
            key = parsed._replace(netloc=parsed.netloc.replace("127.0.0.1", "localhost")).geturl()
        urls.setdefault(key, url)
    return tuple(urls.values())


@dataclass(frozen=True, slots=True)
class LocalServer:
    url: str
    name: str
    status: str
    catalog: ModelUrlDiscoveryCatalog | None = None

    def picker_row(self, *, checking: bool) -> SheetRow:
        ready = self.catalog is not None
        address = self.url.removeprefix("http://").removesuffix("/v1")
        return SheetRow(
            key=f"local:{self.name}:{self.url}",
            label=f"{self.name}  {address}" if ready else f"Connect to {self.name}…  {address}",
            state_glyph="●" if ready else "○",
            state_slot="state.ok_tick" if ready else "muted",
            trail="Checking…" if checking else self.status,
        )


def local_choices(servers: tuple[LocalServer, ...]) -> tuple[LocalServer, ...]:
    """Keep each provider accessible even when it hasn't started yet."""
    choices: list[LocalServer] = []
    for name, url in (("llama.cpp", DEFAULT_LLAMA_CPP_URL), ("vLLM", _VLLM_URL)):
        matches = [s for s in servers if s.name == name]
        choices.extend(matches or [LocalServer(url, name, "Not detected")])
    choices.extend(s for s in servers if s.name == "Compatible")
    return tuple(choices)


async def find_local_servers(config: dict[str, object]) -> tuple[LocalServer, ...]:
    results = await asyncio.gather(*(_probe_local_server(url) for url in _local_urls(config)))
    return tuple(server for server in results if server is not None)


async def _probe_local_server(url: str) -> LocalServer | None:
    # For protected/empty endpoints, offer the appropriate connection form
    # without claiming to have identified the backend.
    port = urlsplit(url).port
    hint = "llama.cpp" if port in (9931, 8080) else "vLLM" if port == 8000 else "Compatible"
    try:
        async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
            catalog = await discover_model_url_catalog(
                url,
                allow_implicit_auth=False,
                timeout_seconds=DEFAULT_LOCAL_PROBE_TIMEOUT_SECONDS,
                transport=transport,
            )
    except ModelUrlAccessDenied:
        return LocalServer(url, hint, "Authentication required")
    except ModelUrlEmptyCatalog:
        return LocalServer(url, hint, "No models")
    except ModelUrlDiscoveryError:
        return None
    count = len(catalog.models)
    return LocalServer(
        url, catalog.server_label, f"{count} model{'s' if count != 1 else ''}", catalog
    )


def _contains_credential(value: str, token: str | None) -> bool:
    return bool(token and (token in value or token in unquote(value)))


def _safe_identifier(value: str, token: str | None) -> bool:
    return len(value) <= 2048 and value.isprintable() and not _contains_credential(value, token)


def _route_capabilities(route: _Route) -> ModelCapabilities:
    params = route.overlay.build_model_parameters()
    effort = params.reasoning_effort_spec if params is not None else None
    return ModelCapabilities(
        provider=route.overlay.provider,
        model_name=route.overlay.model_name,
        reasoning_values=tuple(available_reasoning_values(effort)),
        default_reasoning=format_reasoning_setting(effort.default if effort else None),
        web_search_supported=False,
        context_window=params.context_window if params else None,
        supports_long_context=False,
        long_context_enabled=False,
        long_context_window=None,
        cache_ttl_default=None,
    )


class ModelConnection:
    """Connect a user-supplied endpoint without inheriting provider credentials."""

    def __init__(
        self,
        *,
        initial_url: str = "",
        config_payload: dict[str, object] | None = None,
        insert: bool = False,
        on_saved: Callable[[LoadedModelOverlay, str], None] | None = None,
        config_path: Path | None = None,
        start_path: Path | None = None,
    ) -> None:
        initial = _url_input(initial_url)[: _LIMITS["url"]]
        self._drafts: dict[_Field, _Draft] = {
            "url": _Draft(initial, len(initial)),
            "env": _Draft(),
            "bearer": _Draft(),
        }
        self._auth: _Auth = "none"
        self._focus: _Field = "url"
        self._insert = insert
        self._config_path = config_path
        self._start_path = start_path
        self._config_payload = config_payload or {}
        self._servers: tuple[LocalServer, ...] = ()
        self._server_cursor = 0
        self._catalog: ModelUrlDiscoveryCatalog | None = None
        self._models: tuple[ModelUrlModelListing, ...] = ()
        self._routes: dict[str, _Route] = {}
        self._cursor = 0
        self._pending = False
        self._effect_task: asyncio.Task[object] | None = None
        self._status = ""
        self._status_kind: Literal["error", "info"] = "info"
        self._on_saved = on_saved
        self._tune_draft: tuple[InteractiveSheet[str | None], str] | None = None
        self._child: InteractiveSheet[str | None] | None = None
        self._child_action: Literal["tune", "save"] = "tune"
        self._finish: Callable[[str | None], None] | None = None

    def set_finish_callback(self, callback: Callable[[str | None], None]) -> None:
        self._finish = callback

    def on_effect_error(self, exc: Exception) -> None:
        # Exceptions from endpoint I/O can contain untrusted text or credentials.
        self._pending = False
        if isinstance(exc, ModelUrlAccessDenied):
            self._set_error("Access denied. Check authentication and permissions.")
        elif isinstance(exc, ModelUrlEmptyCatalog):
            self._set_error("The server listed no models. Load a model and try again.")
        else:
            self._set_error(
                "Endpoint action failed. Check the endpoint and authentication, then retry."
            )

    def frame(self) -> SheetFrame:
        if self._child is not None:
            frame = self._child.frame()
            if self._child_action == "tune":
                route = self._selected_route()
                assert route is not None
                _, sep, query = (frame.echo or "").partition("?")
                return replace(
                    frame,
                    summary=route.overlay.model_name,
                    echo=route.overlay.name + sep + query if frame.echo is not None else None,
                )
            return frame
        if self._catalog is not None:
            return self._models_frame(self._catalog)
        if self._servers:
            return self._servers_frame()
        return self._form_frame()

    def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
        if self._child is not None:
            return self._handle_child(event)
        key = event.name if isinstance(event, KeyEvent) else ""
        if key == "escape" and self._servers and not self._pending:
            if self._catalog is not None:
                self._release_routes()
            else:
                self._servers = ()
            self._set_status()
            return SheetStep()
        if key in ("escape", "ctrl_c"):
            self._pending = False
            # Returning to the parent picker does not close its sheet host.
            if self._effect_task is not None:
                self._effect_task.cancel()
            self._release_routes()
            return SheetStep(done=True, result=None)
        if self._pending:
            return SheetStep()
        if self._catalog is not None:
            return self._handle_models(event, key)
        if self._servers:
            return self._handle_servers(event, key)
        return self._handle_form(event, key)

    def _set_error(self, status: str) -> None:
        self._status = status
        self._status_kind = "error"

    def _set_status(self, status: str = "") -> None:
        self._status = status
        self._status_kind = "info"

    def _fields(self) -> tuple[_Field, ...]:
        if self._auth == "none":
            return ("url", "auth")
        return ("url", "auth", self._auth)

    def _field_meta(self, name: _Field) -> str:
        if name == "auth":
            return _AUTH_LABELS[self._auth]
        draft = self._drafts[name]
        value = draft.value
        if (
            name == "bearer"
            or (name == "url" and (_sensitive_url(value) or not value.isprintable()))
            or (name == "env" and value and not _ENV_NAME.fullmatch(value))
        ):
            value = "•" * len(value)
        value = (
            value
            or {
                "url": "e.g. http://localhost:8000/v1",
                "env": "Name only",
                "bearer": "Not saved",
            }[name]
        )
        if self._focus == name:
            value = f"{value[: draft.caret]}{CARET_SENTINEL}{value[draft.caret :]}"
        return value

    def _form_frame(self) -> SheetFrame:
        fields = self._fields()
        try:
            target = _endpoint(self._drafts["url"].value, self._auth)
        except _FormError:
            target = None
        hints = [esc_hint("back"), action_hint("tab", "field")]
        if self._focus == "auth":
            hints.extend((action_hint("←", ""), action_hint("→", "auth method")))
        if not self._pending:
            hints.extend((enter_hint("discover"), action_hint("ctrl+r", "find local servers")))
        return SheetFrame(
            title="Connect an endpoint",
            rows=tuple(
                SheetRow(key=name, label=_FIELD_LABELS[name], meta=self._field_meta(name))
                for name in fields
            ),
            cursor=fields.index(self._focus),
            status=self._status or _EMPTY_STATUS,
            status_kind=self._status_kind,
            echo=target,
            echo_label="Discovery target",
            hints=tuple(hints),
            min_rows=8,
        )

    def _models_frame(self, catalog: ModelUrlDiscoveryCatalog) -> SheetFrame:
        rows = []
        for listing in self._models:
            route = self._routes.get(listing.model_id)
            saved = route.saved_spec if route else None
            window = route.runtime_window if route else listing.max_model_len
            meta = ""
            if window:
                meta = f"ctx {window:,}"
            elif listing.configured_context_window:
                meta = f"configured ctx {listing.configured_context_window:,}"
            elif listing.training_context_window:
                meta = f"training ctx {listing.training_context_window:,}"
            if catalog.server_kind == "llamacpp" and listing.status in (
                "loaded",
                "sleeping",
                "loading",
                "unloaded",
                "incomplete",
            ):
                meta = f"{listing.status} · {meta}" if meta else listing.status
            rows.append(
                SheetRow(
                    key=str(len(rows)),
                    label=listing.model_id,
                    meta=saved or meta,
                    badge="saved" if saved else "temporary",
                )
            )
        route = self._selected_route()
        saved = route.saved_spec if route else None
        bearer = self._auth == "bearer"
        actions = [action_hint("f3", "tune"), action_hint("ctrl+r", "reconnect")]
        if not bearer and not saved:
            actions.insert(1, action_hint("ctrl+s", "save as…"))
        enter = "use model"
        if self._insert:
            enter = "insert name" if saved else "save first"
        status = self._status
        if not status and bearer:
            status = (
                "Session only · not resumable. " + _RECONFIGURE
                if self._insert
                else ("Session only · not resumable. Bearer tokens cannot be saved.")
            )
        elif not status and not saved:
            status = "This session only. Save the model to use it after restarting."
        return SheetFrame(
            title="Discovered models",
            summary=f"{catalog.endpoints.request_base_url} · {catalog.server_kind} · "
            f"{_AUTH_LABELS[self._auth]} · cost unknown",
            rows=tuple(rows),
            cursor=self._cursor,
            hints=(esc_hint("back"),)
            if self._pending
            else list_hints(
                enter=enter,
                actions=actions,
                in_subview=True,
            ),
            status=status,
            status_kind=self._status_kind,
            echo=(saved or route.spec) if route is not None else None,
            echo_label="Spec",
            tall=True,
        )

    def _handle_form(self, event: InputEvent, key: str) -> SheetStep[str | None]:
        fields = self._fields()
        if key in ("tab", "shift_tab", "up", "down"):
            delta = -1 if key in ("shift_tab", "up") else 1
            self._focus = fields[(fields.index(self._focus) + delta) % len(fields)]
            return SheetStep()
        if key == "focus_row" and isinstance(event, KeyEvent):
            if event.row_index is not None and 0 <= event.row_index < len(fields):
                self._focus = fields[event.row_index]
            return SheetStep()
        if key == "ctrl_r":
            return self._find_local()
        if key == "enter":
            return self._start_discovery()
        if self._focus == "auth":
            if key in ("left", "right", "space") or (
                isinstance(event, TextEvent) and event.text == " "
            ):
                direction = -1 if key == "left" else 1
                self._auth = _AUTH_MODES[
                    (_AUTH_MODES.index(self._auth) + direction) % len(_AUTH_MODES)
                ]
                self._drafts["bearer"].set("")
                self._set_status()
            return SheetStep()
        draft = self._drafts[self._focus]
        if isinstance(event, (TextEvent, PasteEvent)):
            chunk = event.text
            if isinstance(event, PasteEvent):
                chunk = _url_input(chunk) if self._focus == "url" else chunk.strip()
            if chunk and (
                not chunk.isprintable() or len(draft.value) + len(chunk) > _LIMITS[self._focus]
            ):
                self._set_error("Use a single line within the field length limit.")
            elif chunk:
                draft.value = draft.value[: draft.caret] + chunk + draft.value[draft.caret :]
                draft.caret += len(chunk)
                self._set_status()
        elif key == "space":
            return self._handle_form(TextEvent(" "), "")
        else:
            edited = apply_single_line_edit_key(draft.value, draft.caret, key)
            if edited is not None:
                draft.value, draft.caret, mutated = edited
                if mutated:
                    self._set_status()
        return SheetStep()

    def _find_local(self) -> SheetStep[str | None]:
        self._servers = ()
        self._pending = True
        self._set_status("Looking for local servers without credentials…")

        async def discover() -> None:
            results = await find_local_servers(self._config_payload)
            if not self._pending:
                return
            self._servers = results
            self._server_cursor = 0
            if not self._servers:
                self._set_status("No local servers found. Enter a URL or press Ctrl+R to retry.")

        return self._effect(discover)

    def _servers_frame(self) -> SheetFrame:
        selected = self._servers[self._server_cursor]
        return SheetFrame(
            title="Local servers",
            rows=tuple(
                SheetRow(
                    key=s.url,
                    label=s.url,
                    trail=f"{s.name} · {s.status}" if s.catalog else s.status,
                )
                for s in self._servers
            ),
            cursor=self._server_cursor,
            status="No credentials sent. Choose a server to see its models."
            if selected.catalog
            else "Open the connection form to review this endpoint.",
            status_kind="info",
            hints=list_hints(
                enter="show models" if selected.catalog else "review URL",
                actions=[action_hint("ctrl+r", "refresh")],
                in_subview=True,
                move=len(self._servers) > 1,
            ),
            min_rows=8,
        )

    def _handle_servers(self, event: InputEvent, key: str) -> SheetStep[str | None]:
        if key == "ctrl_r":
            return self._find_local()
        if key == "enter":
            self.open_server(self._servers[self._server_cursor])
            return SheetStep()
        if isinstance(event, KeyEvent):
            cursor = step_list_cursor(
                self._server_cursor, len(self._servers), key, row_index=event.row_index
            )
            if cursor is not None:
                self._server_cursor = cursor
        return SheetStep()

    def open_server(self, server: LocalServer) -> None:
        # Never carry credentials from the manual form to another endpoint.
        self._drafts["bearer"].set("")
        self._drafts["env"].set("")
        self._drafts["url"].set(server.url)
        self._auth = "none"
        self._focus = "url"
        if server.catalog is not None:
            self._show_catalog(server.catalog)
        else:
            self._servers = ()
            self._set_status(f"{server.status}. Check the endpoint and authentication.")

    def _start_discovery(self) -> SheetStep[str | None]:
        env_name: str | None = None
        bearer: str | None = None
        try:
            url = _endpoint(self._drafts["url"].value, self._auth)
            token: str | None = None
            if self._auth == "env":
                env_name = self._drafts["env"].value.strip()
                if not _ENV_NAME.fullmatch(env_name):
                    raise _FormError(
                        "env", "Enter an environment variable name (letters, digits, underscores)."
                    )
                token = os.getenv(env_name)
                if not token:
                    raise _FormError("env", "The selected environment variable is unset or empty.")
                if not _BEARER.fullmatch(token):
                    raise _FormError(
                        "env", "The selected variable does not contain a valid bearer token."
                    )
            elif self._auth == "bearer":
                try:
                    bearer = normalize_auth_token(self._drafts["bearer"].value)
                except ValueError:
                    raise _FormError("bearer", "Enter a bearer token.") from None
                if not _BEARER.fullmatch(bearer):
                    raise _FormError("bearer", "Use a bearer token without whitespace.")
                token = bearer
            if _contains_credential(url, token):
                self._drafts["url"].set("")
                raise _FormError("url", "Remove the credential from the endpoint URL.")
        except _FormError as exc:
            self._focus = exc.field
            self._set_error(str(exc))
            return SheetStep()

        self._pending = True
        self._set_status("Discovering models…")

        async def discover() -> None:
            async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
                catalog = await discover_model_url_catalog(
                    url,
                    model_auth=bearer,
                    api_key_env=env_name,
                    allow_implicit_auth=False,
                    transport=transport,
                )
            if self._pending:
                self._show_catalog(catalog)

        return self._effect(discover)

    def _show_catalog(self, catalog: ModelUrlDiscoveryCatalog) -> None:
        models = tuple(
            listing
            for listing in catalog.models
            if _safe_identifier(listing.model_id, catalog.auth.token)
        )
        if not models:
            self._servers = ()
            self._set_error("The endpoint returned no displayable model IDs.")
            return
        self._catalog = catalog
        self._models = models
        self._cursor = 0
        self._drafts["bearer"].set("")
        self._set_status()

    def _effect(self, action: Callable[[], Awaitable[None]]) -> SheetStep[str | None]:
        async def run() -> None:
            if not self._pending:  # Dismissed before the host started the effect.
                return
            self._effect_task = asyncio.current_task()
            try:
                await action()
            except Exception as exc:
                self.on_effect_error(exc)
            finally:
                self._effect_task = None
                self._pending = False

        return SheetStep(effect=run)

    def _selected_route(self) -> _Route | None:
        return self._routes.get(self._models[self._cursor].model_id)

    def _handle_models(self, event: InputEvent, key: str) -> SheetStep[str | None]:
        if key == "ctrl_r":
            self._servers = ()
            self._release_routes()
            self._set_status()
            return SheetStep()
        if isinstance(event, KeyEvent):
            cursor = step_list_cursor(
                self._cursor, len(self._models), key, row_index=event.row_index
            )
            if cursor is not None:
                self._cursor = cursor
                self._set_status()
                return SheetStep()
        if key not in ("enter", "f3", "ctrl_s"):
            return SheetStep()
        route = self._selected_route()
        if key == "enter" and route is not None and route.saved_spec is not None:
            return self._complete(route.saved_spec)
        action: _RouteAction
        if key == "f3":
            action = "tune"
        elif key == "ctrl_s" or self._insert:
            action = "save"
            if self._auth == "bearer":
                self._set_error(_RECONFIGURE)
                return SheetStep()
        else:
            action = "select"
        if route is not None:
            return self._act(route, action)

        catalog = self._catalog
        assert catalog is not None
        listing = self._models[self._cursor]
        self._pending = True
        self._set_status("Reading model capabilities…")

        async def prepare() -> None:
            async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
                discovered = await interrogate_model_url_model(
                    catalog=catalog, model_id=listing.model_id, transport=transport
                )
            if not self._pending:
                return
            if discovered.model_alias and not _safe_identifier(
                discovered.model_alias, catalog.auth.token
            ):
                discovered = replace(discovered, model_alias=None)
            slug = default_model_url_overlay_name(listing.model_id, server_kind=catalog.server_kind)
            # A separate key for each discovered route prevents a new endpoint from
            # shadowing a different active route for the same wire model.
            overlay = build_ephemeral_model_url_overlay(
                discovered=discovered,
                catalog=catalog,
                overlay_name=f"{slug[:48]}-{uuid4().hex[:16]}",
            )
            prepared = _Route(overlay, discovered.runtime_context_window)
            self._routes[listing.model_id] = prepared
            self._set_status()
            step = self._act(prepared, action)
            if step.done and self._finish is not None:
                self._finish(step.result)

        return self._effect(prepare)

    def _act(self, route: _Route, action: _RouteAction) -> SheetStep[str | None]:
        self._set_status()
        if action == "select":
            # Do not register credentials while merely discovering, editing or saving.
            if self._finish is not None or not self._pending:
                register_ephemeral_model_overlay(route.overlay)
                return self._complete(route.spec)
            return SheetStep()
        if action == "tune":
            from fast_agent.ui.live.model_tuning import ModelTuning

            # Tuning edits model parameters, not the endpoint or opaque wire ID.
            # Use a parseable placeholder; copy only the query back to the route.
            proxy_spec = route.overlay.compiled_placeholder_spec("endpoint-model").partition("?")[0]
            self._child = ModelTuning(
                proxy_spec + route.query,
                _route_capabilities(route),
                allow_profile=True,
                inherited_profile=route.overlay.manifest.profile,
                allow_save=self._auth != "bearer",
            )
            self._child_action = "tune"
        else:
            from fast_agent.ui.live.model_overlay_save import ModelOverlaySave

            self._child = ModelOverlaySave(
                route.spec,
                overlay=route.overlay,
                on_saved=self._on_saved,
                start_path=self._start_path,
                config_path=self._config_path,
            )
            self._child_action = "save"
        return SheetStep()

    def _handle_child(self, event: InputEvent) -> SheetStep[str | None] | None:
        child = self._child
        assert child is not None
        step = child.handle(event)
        if step is None or not step.done:
            return step
        self._child = None
        route = self._selected_route()
        assert route is not None
        if self._tune_draft:
            tune, query = self._tune_draft
            self._tune_draft = None
            if step.result is None:
                self._child, self._child_action = tune, "tune"
                return SheetStep()
            route.query = query
        if step.result is not None:
            if self._child_action == "save":
                route.saved_spec = step.result
                self._servers = ()  # Esc returns directly to the newly saved alias.
                self._set_status("Model saved. Press Enter to use it.")
            else:
                _, separator, query = step.result.partition("?")
                next_query = separator + query
                if isinstance(event, KeyEvent) and event.name == "ctrl_s":
                    self._tune_draft = child, next_query
                    return self._act(replace(route, query=next_query), "save")
                if next_query != route.query:
                    route.saved_spec = None
                    route.query = next_query
                self._set_status("Tuning applied.")
        return SheetStep(receipt=step.receipt)

    def _complete(self, spec: str) -> SheetStep[str | None]:
        self._release_routes()
        return SheetStep(done=True, result=spec)

    def _release_routes(self) -> None:
        self._drafts["bearer"].set("")
        self._catalog = None
        self._models = ()
        self._routes.clear()
        self._cursor = 0

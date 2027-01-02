"""User-facing MCP entry editor for the F5 harness sheet."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from rich.text import Text

from fast_agent.mcp.server_entry import ENTRY_KINDS, McpEnvBinding, McpServerDraft, draft_from_card
from fast_agent.ui.live.mcp_auth import auth_line
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    InputEvent,
    KeyEvent,
    PasteEvent,
    TextEvent,
    apply_single_line_edit_key,
    is_space_event,
)
from fast_agent.ui.sheet_hints import action_hint, enter_hint, esc_hint, tab_fields_hint
from fast_agent.ui.sheet_primitives import SheetFrame, SheetRow
from fast_agent.utils.text import sanitize_display_text

if TYPE_CHECKING:
    from fast_agent.mcp.server_config import McpConfig, McpServerConfig
    from fast_agent.mcp.server_persistence import FileScope


class McpEntryEditor:
    """Keep edits in the sheet until the host rechecks the active agent and commits."""

    def __init__(
        self,
        config: McpConfig,
        action: Literal["add", "edit", "remove"],
        server: McpServerConfig | None = None,
    ) -> None:
        self._config = config
        self._action = action
        self._server = server
        self._paths = config.destinations(server) if action != "remove" else {}
        self._connection = config.connection_display(server) if server else None
        # An existing file has just one writable origin. New targets stay local
        # until the user chooses a file; never promote an existing override implicitly.
        self._file_scope = (
            next(iter(self._paths), None)
            if server and server.source in ("central", "global")
            else None
        )
        self._scope: FileScope | None = (
            None if server and server.description_overridden else self._file_scope
        )
        self._scopes = (self._file_scope, None) if self._file_scope else (None, *self._paths)
        self._replace_target = False
        self._prompt_page = 0
        self._auto_connect = bool(server and server.auto_connect)
        self._confirmation: SheetFrame | None = None
        if action == "add":
            self._load(McpServerDraft())
            self._focus = "name"
        elif action == "edit":
            assert server is not None
            self._load(config.draft(server))
            self._focus = "description"

    def _load(self, draft: McpServerDraft) -> None:
        self._original = draft
        self._kind = draft.kind
        binding = str(draft.binding or "")
        self._values = {
            "binding": (binding, len(binding)),
            "name": (draft.key, len(draft.key)),
            "description": (draft.description, len(draft.description)),
            **{kind: ("", 0) for kind in ENTRY_KINDS},
        }
        self._values[self._kind] = (draft.target, len(draft.target))

    def _fields(self) -> tuple[str, ...]:
        settings = ("description",)
        if self._paths:
            settings += ("scope",)
        if self._scope:
            settings += ("auto_connect",)
        target = ("target",) if self._original.from_card else ("kind", "target")
        if not self._server:
            return ("name", *target, *settings, "binding")
        if not self._server.target_editable:
            # An attached shortcut can have a binding for its next use, not its live transport.
            return (*settings, "binding") if self._scope and self._original.target else settings
        if self._original.target:
            return (*target, *settings, "binding")
        # Don't offer empty fields that look like a saved connection lost its settings.
        fields = (*settings, "connection")
        return (*fields, *target, "binding") if self._replace_target else fields

    def _row(self, field: str) -> SheetRow:
        if field == "scope":
            choices = [scope.title() if scope else "Session" for scope in self._scopes]
            current = self._scopes.index(self._scope)
            choices[current] = f"[{choices[current]}]"
            return SheetRow(field, "Save to", meta="  ".join(choices))
        if field == "connection":
            return SheetRow(
                field,
                "Connection",
                meta="Keep  [Replace]" if self._replace_target else "[Keep]  Replace",
                meta_slot="state.attention" if self._replace_target else "muted",
            )
        if field == "auto_connect":
            return SheetRow(
                field, "Auto-connect", meta="Off  [On]" if self._auto_connect else "[Off]  On"
            )
        if field == "kind":
            choices = ["HTTP" if k == "http" else k for k in ENTRY_KINDS]
            current = ENTRY_KINDS.index(self._kind)
            choices[current] = f"[{choices[current]}]"
            return SheetRow("kind", "Type", meta="  ".join(choices))
        label, placeholder = {
            "name": ("Name", "server shortcut"),
            "target": {
                "http": (
                    "HTTP endpoint" if self._original.from_card else "Endpoint",
                    "e.g. https://example.com/mcp",
                ),
                "npx": ("Package", "e.g. -y @scope/server [args]"),
                "uvx": ("Package", "e.g. mcp-server [args]"),
            }[self._kind],
            "description": ("Description", "(optional)"),
            "binding": (
                ("HTTP header", "e.g. Authorization: Bearer ${TOKEN}")
                if self._kind == "http"
                else ("Environment", "e.g. API_KEY=${MY_KEY}")
            ),
        }[field]
        value, caret = self._values[self._kind if field == "target" else field]
        meta = value or placeholder
        if self._focus == field:
            meta = meta[:caret] + CARET_SENTINEL + meta[caret:]
        return SheetRow(field, label, meta=meta)

    def _review(self) -> SheetFrame:
        assert self._scope is not None
        draft = self._draft()
        if (
            self._file_scope
            and self._server
            and not self._server.description_overridden
            and self._auto_connect == self._server.auto_connect
            and draft == self._original
        ):
            raise ValueError("No changes to review. Press Esc to go back.")
        target = draft.target or "unchanged"
        if draft.target and draft.kind != "http":
            target = f"{draft.kind} {target}"
        startup = "On · starts on future interactive launches" if self._auto_connect else "Off"
        binding = ""
        if draft.binding:
            label = "HTTP header" if self._kind == "http" else "Environment"
            binding = f"\n{label}: {draft.binding}"
        if not draft.target:
            note = "Existing connection settings and credentials are unchanged."
        elif binding:
            note = "YAML stores the variable reference, not its value."
        else:
            note = "Check for secrets before saving. Existing credentials aren’t copied."
        return SheetFrame(
            title=f"Save {draft.key} to {self._scope} config?",
            summary="all projects" if self._scope == "global" else "this project",
            prompt=(
                f"{self._paths[self._scope]}\nDescription: {draft.description or 'none'}"
                f"\nTarget: {target}{binding}\nAuto-connect: {startup}"
            ),
            status=note,
            hints=(enter_hint("write file"), esc_hint("back")),
            empty_message="",
        )

    def frame(self) -> SheetFrame:
        server = self._server
        if self._confirmation:
            return replace(self._confirmation, prompt_page=self._prompt_page)
        if self._action == "remove":
            assert server is not None
            local = server.source == "session"
            verb = "Remove" if local else "Hide"
            return SheetFrame(
                title=f"{verb} {server.label}?",
                prompt=(
                    "Delete this session entry. Any underlying definition will be visible again."
                    if local
                    else "Hide this server for this agent only. Press r in MCP Config to restore it. No files are changed."
                ),
                hints=(enter_hint(verb.lower()), esc_hint("cancel")),
                empty_message="",
            )

        fields = self._fields()
        summary = f"{self._scope.title()} config" if self._scope else "Session only"
        if server and server.source in ("central", "global"):
            origin = self._file_scope or ("global" if server.source == "global" else "project")
            summary = f"Source: {origin.title()}"
        prompt: str | Text = "Saving won't connect or start a server now."
        if server and server.source == "runtime" and not self._original.target:
            prompt = "This target cannot be copied safely. Add a new entry without secrets."
        elif server and not self._original.target:
            if self._connection and self._connection.endpoint:
                prompt = Text(f"Current URL: {self._connection.endpoint}")
                if auth := auth_line(self._connection):
                    prompt.append("\n").append_text(auth)
            elif server.launcher:
                prompt = f"Current: {server.launcher} · package and arguments hidden"
            else:
                prompt = f"Current: {server.transport} · connection details hidden"
            if not server.target_editable:
                prompt += "\nDisconnect before changing the connection."
        elif server and not server.target_editable:
            prefix = "" if self._kind == "http" else f"{self._kind} "
            prompt = f"Current target (read-only): {prefix}{self._original.target}"
        if self._focus == "scope":
            note = (
                str(self._paths[self._scope])
                if self._scope
                else "Temporary change for this agent only. No file will be written."
            )
        elif self._focus == "connection":
            note = (
                "Enter the new target below. Existing credentials won't be copied."
                if self._replace_target
                else "Keep the current connection settings, or choose Replace to enter a new target."
            )
        elif self._focus == "auto_connect":
            note = "Start this server on future interactive launches, not when saving."
        elif self._focus == "binding":
            note = (
                "Leave blank for OAuth if requested. For a token use ${TOKEN} or X-API-Key: ${KEY}."
                if self._kind == "http"
                else "Optional: pass ${KEY} to the package as KEY, or use API_KEY=${KEY}."
            )
            if server and not self._values[self._kind][0]:
                note = "Enter a replacement target first. Edit existing credentials in YAML."
        elif (
            server
            and not server.target_editable
            and self._paths
            and self._original.target
            and not self._scope
        ):
            note = (
                "Select Project or Global to save an HTTP header using ${TOKEN}."
                if self._kind == "http"
                else "Select Project or Global to pass an environment variable to the package."
            )
        elif server and self._focus == "description":
            if self._scope:
                location = "all projects" if self._scope == "global" else "this project"
                note = f"Changes apply to {location}. Review before writing the file."
            elif server.description_overridden:
                note = "Session override. Clear the description to restore the configured value."
            else:
                note = "Temporary change for this agent only. No file will be written."
        elif self._original.from_card:
            note = "Review this Server Card’s public HTTPS endpoint. Publisher not verified."
        elif server and server.source != "session":
            note = "A replacement won't inherit credentials, arguments or environment variables."
        elif self._kind == "http" and not server:
            note = "Enter the exact endpoint, or paste a Server Card or inline AI Catalog entry."
        elif self._kind != "http":
            note = f"Enter the package and optional arguments, without the {self._kind} prefix."
        else:
            note = "Enter the exact HTTP(S) endpoint without credentials."
        return SheetFrame(
            title=f"Edit {server.label}" if server else "Add MCP server",
            summary=summary,
            rows=[self._row(field) for field in fields],
            cursor=fields.index(self._focus),
            prompt=prompt,
            prompt_page=self._prompt_page,
            status=note,
            hints=(
                *((tab_fields_hint("field"),) if len(fields) > 1 else ()),
                action_hint("space", "change")
                if self._focus in ("kind", "scope", "auto_connect", "connection")
                else action_hint("ctrl+u", "clear"),
                enter_hint("review" if self._scope else "save"),
                esc_hint("cancel"),
            ),
        )

    def handle(self, event: InputEvent) -> Literal["save", "cancel"] | None:
        key = event.name if isinstance(event, KeyEvent) else ""
        if key in ("pageup", "pagedown"):
            self._prompt_page += 1 if key == "pagedown" else -1
            return None
        if self._confirmation and key == "escape":
            self._prompt_page = 0
            self._confirmation = None
            return None
        if key in ("escape", "ctrl_c", "ctrl_d", "f5"):
            return "cancel"
        if key == "enter":
            if self._scope and not self._confirmation:
                self._prompt_page = 0
                self._confirmation = self._review()
                return None
            self._confirmation = None
            return "save"
        if self._confirmation or self._action == "remove":
            return None
        if (
            self._action == "add"
            and isinstance(event, PasteEvent)
            and event.text.lstrip().startswith("{")
        ):
            self._load(draft_from_card(event.text))
            self._focus = "target"
            return None
        fields = self._fields()
        if key in ("up", "down", "tab", "shift_tab"):
            delta = -1 if key in ("up", "shift_tab") else 1
            self._focus = fields[(fields.index(self._focus) + delta) % len(fields)]
        elif isinstance(event, KeyEvent) and key == "focus_row":
            if event.row_index is not None and 0 <= event.row_index < len(fields):
                self._focus = fields[event.row_index]
        elif self._focus in ("kind", "scope", "auto_connect", "connection"):
            old_kind = self._kind
            if key in ("left", "right") or is_space_event(event):
                delta = -1 if key == "left" else 1
                if self._focus == "kind":
                    self._kind = ENTRY_KINDS[
                        (ENTRY_KINDS.index(self._kind) + delta) % len(ENTRY_KINDS)
                    ]
                elif self._focus == "scope":
                    index = self._scopes.index(self._scope) + delta
                    self._scope = self._scopes[index % len(self._scopes)]
                elif self._focus == "connection":
                    self._replace_target = not self._replace_target
                else:
                    self._auto_connect = not self._auto_connect
            elif isinstance(event, TextEvent):
                if self._focus == "kind":
                    for kind in ENTRY_KINDS:
                        if event.text == kind[0]:
                            self._kind = kind
                elif self._focus == "scope":
                    for scope in self._scopes:
                        if event.text == (scope or "session")[0]:
                            self._scope = scope
            if self._kind != old_kind:
                self._values["binding"] = ("", 0)
        else:
            field = self._kind if self._focus == "target" else self._focus
            value, caret = self._values[field]
            if isinstance(event, (PasteEvent, TextEvent)) or key == "space":
                raw = event.text if isinstance(event, (PasteEvent, TextEvent)) else " "
                chunk = sanitize_display_text(raw, preserve_newlines=False).replace(
                    CARET_SENTINEL, ""
                )
                if len(chunk) + len(value) > 4096:
                    raise ValueError("Use at most 4096 characters per field.")
                updated = value[:caret] + chunk + value[caret:]
                if field == "binding" and isinstance(event, PasteEvent):
                    McpEnvBinding.parse(self._kind, updated)
                self._values[field] = (updated, caret + len(chunk))
            elif edited := apply_single_line_edit_key(value, caret, key):
                self._values[field] = edited[:2]
            if field == self._kind and self._original.target and value != self._values[field][0]:
                # Editing a destination must not silently forward its old credentials.
                self._values["binding"] = ("", 0)
        return None

    def _draft(self) -> McpServerDraft:
        fields = self._fields()
        if "connection" in fields and not self._replace_target:
            return replace(self._original, description=self._values["description"][0])
        binding = self._original.binding
        if "binding" in fields:
            binding = McpEnvBinding.parse(self._kind, self._values["binding"][0])
        target = self._values[self._kind][0].strip()
        if "target" in fields and not target:
            if self._replace_target:
                raise ValueError("Enter a replacement target or choose Keep.")
            raise ValueError("Enter the URL or package to connect to.")
        return McpServerDraft(
            key=self._server.key if self._server else self._values["name"][0].strip(),
            kind=self._kind,
            target=target,
            description=self._values["description"][0],
            from_card=self._original.from_card,
            binding=binding,
        )

    def receipt(self) -> str:
        if self._action == "remove":
            if self._server and self._server.source == "session":
                return "Removed from this session."
            return "Hidden for this session. Press r to restore."
        return f"Saved to {self._scope} config." if self._scope else "Saved for this session."

    def commit(self) -> str:
        """Return the row key to keep focused, even if removing an override reveals a file entry."""
        server = self._server
        if self._action == "remove":
            assert server is not None
            self._config.remove(server)
            return server.key
        draft = self._draft()
        if self._scope:
            return self._config.persist(
                draft,
                scope=self._scope,
                path=self._paths[self._scope],
                auto_connect=self._auto_connect,
                replacing=server,
            ).key
        # A blank file-backed target is redacted, not an instruction to replace it.
        if (
            server
            and draft.kind == self._original.kind
            and draft.target == self._original.target
            and draft.binding == self._original.binding
        ):
            return self._config.set_description(server, draft.description).key
        return self._config.save(draft, replacing=server).key

---
title: Quick Start - MCP Elicitations
description: Collect request-scoped user input from modern MCP servers
social:
  title: MCP Elicitations
  tagline: Collect structured user input while an MCP request is active.
  description: Collect structured user input while an MCP request is active.
  alt: fast-agent social card — MCP Elicitations
---

# MCP elicitations

An MCP server can pause a tool call to [ask for input](https://modelcontextprotocol.io/specification/2026-07-28/client/elicitation).
In Live, the request appears above the fields. Check the **server name** and
**question** before you submit. The bottom of the form shows help for the
current field and the shortcuts you can use.

- **Answering a request?** Use **Tab** to move, **Ctrl+S** to submit or **Esc** to cancel.
  See [form controls](#form-controls) and [URL consent](#url-consent).
- **Building a tool?** [Run the local demo](#try-the-sandbox) or see
  [how a tool asks for input](#how-a-tool-asks-for-input).
- **Collecting input in a script?** [Use a standalone form](#standalone-forms-in-python)
  without starting an agent or an MCP server.

In this fullscreen Live session, the local sandbox simulator asks for a region,
duration and budget. Two hours at `$0.40` per hour fit under the `$1.00` cap.
The simulator reports `$0.80` without provisioning or billing anything.

<div class="fa-terminal-demo" role="group" aria-label="Live sandbox approval walkthrough"
  data-fa-asciinema-cast="../../assets/mcp/elicitation-sandbox.cast"
  data-fa-asciinema-cols="92"
  data-fa-asciinema-rows="24"
  data-fa-asciinema-poster="npt:0:06.65"
  data-fa-asciinema-speed="1"
  data-fa-asciinema-idle-time-limit="1.3"
  data-fa-asciinema-fit="width"
>
  <div class="fa-terminal-theme-switch" aria-label="Terminal theme">
    <button type="button" data-fa-terminal-theme="auto">Auto</button>
    <button type="button" data-fa-terminal-theme="light">Light</button>
    <button type="button" data-fa-terminal-theme="dark">Dark</button>
  </div>
  <div data-fa-asciinema-target></div>
</div>

<!--
Cast asset:
- Source: docs/docs/assets/mcp/elicitation-sandbox.cast
- Regenerate: uv run scripts/docs.py cast-build elicitation-sandbox
-->

## Form controls

The same form works in Live chat and in standalone scripts. A `*` marks a
required field. A failed submission moves focus to the first error. For a
long question, use **Page Up** and **Page Down** to read the remaining text.

| To | Use |
| --- | --- |
| Move between fields | **Tab** or **Shift+Tab** |
| Choose one option | **←** or **→**, or type the start of its name |
| Change a yes/no answer | **Space** to toggle, **Y** for yes, **N** for no |
| Choose multiple options | **↑** or **↓** to move, **Space** or **Enter** to toggle. **→** expands a folded list. |
| Clear an optional choice | **Delete** where the footer shows **clear** |
| Submit the whole form | **Ctrl+S** from any field |
| Decline a server request | **Ctrl+D** on a choice or at the end of a value. Inside text it deletes the next character. |
| Cancel without answering | **Esc** or **Ctrl+C** |
| Stop prompts from this server for the session | **Ctrl+X** twice. The current request and later prompts from this server are cancelled. |

**In Live chat**, **Enter** advances through ordinary fields and submits on
the last one. **Ctrl+J** and **Alt+Enter** submit immediately from a
single-line field. In multiline text, all three insert a newline. Use
**Ctrl+E** to open your external editor when the footer offers it.

**In a standalone form**, **Enter** submits from any ordinary field. Press
**Ctrl+T** to switch between navigating fields and moving the text cursor.
In a field that accepts line breaks, **Ctrl+J** adds a line in field mode
and **Enter** adds one in text mode.

In multiline fields, **Alt+Enter**, **Shift+Enter** and **Ctrl+M** insert
line breaks when your terminal reports them distinctly. Many terminals
send **Ctrl+M** as **Enter**. Check the footer before using it to avoid
submitting early.

[`fast-agent config display` and `fast-agent config shell`](../ref/terminal.md#changing-settings)
use the standalone controls. Check the **Editing** path above the fields
before saving. **Esc** leaves the file unchanged.

## Try the sandbox

Install [uv](https://docs.astral.sh/uv/), then create a project directory.
The examples use the built-in `passthrough` model and local MCP servers.
You can run them without a provider account or API key.

=== "Linux/macOS"

    ```bash
    mkdir fast-agent && cd fast-agent
    uv venv
    source .venv/bin/activate
    uv pip install fast-agent-mcp
    ```

=== "Windows"

    ```pwsh
    mkdir fast-agent
    cd fast-agent
    uv venv
    .venv\Scripts\Activate.ps1
    uv pip install fast-agent-mcp
    ```

Generate the examples and run the tool directly to open a standalone form.

```bash
fast-agent quickstart elicitations
cd elicitations
uv run sandbox_demo.py
```

To try the same request **inside Live**, run the following command from
`elicitations`, then type `***CALL_TOOL start_t4_small_sandbox` in the chat
prompt and press **Enter**.

```bash
fast-agent go --model passthrough --servers sandbox_server
```

To reproduce the recording, press **←** to choose `eu-west-1`. Press **Tab**,
then **Ctrl+U** to clear the duration and type `2`. Repeat with `1` for the
budget and press **Ctrl+S**. The simulator returns a maximum cost of `$0.80`.

## Standalone forms in Python

Use `await form(...)` in async code or `form_sync(...)` in a synchronous
script. Both take a JSON Schema dictionary or a `FormSchema` from
`fast_agent.human_input.form_fields`. An active Live session presents the
form in chat. Standalone forms appear inline on supported POSIX terminals
and use fullscreen on Windows. Without an interactive terminal, the form
returns `None` and leaves piped input untouched.

![Sandbox request with Region selected, Hours, Budget and Notes below it, and keyboard hints along the bottom](../assets/mcp/standalone-form.png)

=== "Dictionary with form()"

    ```python
    import asyncio

    from fast_agent.human_input.simple_form import form

    schema = {
        "type": "object",
        "required": ["region", "hours", "budget"],
        "properties": {
            "region": {
                "type": "string",
                "title": "Region",
                "enum": ["eu-west-1", "us-east-1", "ap-northeast-1"],
                "default": "eu-west-1",
                "description": "Where should the sandbox run?",
            },
            "hours": {
                "type": "integer",
                "title": "Hours",
                "default": 2,
                "minimum": 1,
                "maximum": 8,
            },
            "budget": {
                "type": "number",
                "title": "Budget (USD)",
                "default": 1.0,
                "minimum": 0.4,
            },
            "notes": {
                "type": "string",
                "title": "Notes",
                "maxLength": 300,
                "description": "Optional notes for the team",
            },
        },
    }
    answer = asyncio.run(form(schema, "Start a test sandbox for $0.40 per hour?", "Sandbox request"))
    if answer is not None:
        print(answer)
    ```

=== "Pydantic with form_sync()"

    ```python
    from typing import Literal

    from pydantic import BaseModel, Field

    from fast_agent.human_input.simple_form import form_sync


    class Reservation(BaseModel):
        region: Literal["eu-west-1", "us-east-1"]
        hours: int = Field(2, ge=1, le=8)
        notify: bool | None = None


    answer = form_sync(Reservation.model_json_schema(), "Reserve a sandbox?")
    if answer is not None:
        reservation = Reservation.model_validate(answer)
        print(reservation)
    ```

An accepted form returns a dictionary of typed values. Check `is not None`
because a confirmation with no fields can return `{}`. Declining, cancelling
or running without an interactive terminal returns `None`. Unset optional
choices are omitted. Explicit `False` and empty lists are values and still
have to satisfy the schema.

For Pydantic, pass `model_json_schema()` and validate the accepted dictionary
with `model_validate()` to run your own validators. Use `await form(...)`
inside a Live callback. Calling `form_sync()` on the Live event loop raises
`RuntimeError` because it would block keyboard input.

### Migrating existing forms

`ask()` remains the async shortcut for `form()`. To distinguish a decline
from a cancellation, use `fast_agent.ui.show_simple_elicitation_form()`
(also exported as `form_dialog`) or `ElicitationForm(...).run_async()`.
These return `(action, data)`. A server prompt can also return `"disable"`,
which a custom handler can apply for the session as shown in `url_demo.py`.

The Live form replaces the `prompt_toolkit` widgets. Remove imports of
`fast_agent.ui.ELICITATION_STYLE`. Use schema titles and descriptions for
field labels and help, or [supply a handler](#custom-handler) for your own UI.

## URL consent

A URL request asks permission to navigate to a site. In Live, check the
destination shown next to **consent link**. Follow the terminal link or
use **Ctrl+Y** to copy the full URL when available. Neither action sends
a reply. Press **Enter** to review, then **Enter** again to accept. Use
**Ctrl+D** to decline or **Esc** to cancel at either step. The form blocks
invalid or non-HTTP(S) links and never opens a browser automatically.

**Outside Live**, the built-in URL handler displays or queues the URL and
immediately returns `accept`. If your script needs explicit consent,
register a handler like the one in `url_demo.py`. It opens the same
two-step URL prompt in your terminal.

```bash
uv run url_demo.py
```

In `url_server.py`, `request_console_access` returns an `InputRequiredResult`
with a URL request keyed by `authorize_console`. The example uses
`example.com` and grants no console access. Accepting means consent to
navigate. A server must verify its browser callback before it treats an
external operation such as sign-in as complete. Keep passwords, API keys
and payment details out of form fields.

## How a tool asks for input

In the modern MCP flow, the client calls a tool, receives a request for
input, and retries **that same call** with the original arguments, the
keyed response and the server's opaque `requestState`. The response action
carries the decision. Only `accept` sends form values. Use `decline` for an
explicit refusal and `cancel` for dismissal without a decision.

### Server

In `sandbox_server.py`, the resolver supplies a question and a Pydantic
model. Keep the resolver deterministic and free of side effects because
the server can run it again when the call resumes.

```python title="sandbox_server.py"
def request_sandbox_details() -> Elicit[SandboxRequest]:
    return Elicit("Start t4-small sandbox at $0.40 per hour?", SandboxRequest)


@server.tool()
def start_t4_small_sandbox(
    request: Annotated[
        ElicitationResult[SandboxRequest],
        Resolve(request_sandbox_details),
    ],
) -> str: ...
```

Handle `AcceptedElicitation`, `DeclinedElicitation` and `CancelledElicitation`
separately in the tool body. Validate the accepted data before doing any work.
In the sandbox example, the tool checks that the budget covers the duration.

### Client

`sandbox_demo.py` calls `await sandbox.call_tool("start_t4_small_sandbox", {})`
directly. An agent can also select the same tool from a natural-language
request. Both paths keep the question attached to the active call.

### Custom handler

Set `elicitation_handler` on `@fast.agent(...)` to customize a particular
agent. Run `uv run custom_handler_demo.py` to see a test handler supply
two hours in `eu-west-1` with a `$1.00` budget. Reserve automatic acceptance
for simulations or tests with known inputs.

```{.python title="custom_handler_demo.py"}
--8<-- "examples/mcp/elicitations/custom_handler_demo.py"
```

## Configuration

Set the [MCP server policy](client-servers.md#elicitations) in
`fast-agent.yaml`. `forms` is the default. `auto-cancel` advertises
elicitation and automatically cancels requests. `none` leaves the capability
out of negotiation.

```yaml title="fast-agent.yaml"
mcp:
  servers:
    sandbox_server:
      target: "uv run sandbox_server.py"
      protocol_mode: modern
      elicitation:
        mode: forms
```

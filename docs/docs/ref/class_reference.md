---
title: FastAgent Class Reference
description: Detailed reference documentation for programmatic usage of the FastAgent
  class
social:
  title: FastAgent Class Reference
  tagline: Program fast-agent directly with the FastAgent Python API.
  description: Program fast-agent directly with the FastAgent Python API.
  alt: fast-agent social card — FastAgent Class Reference
---


# fast-agent Class Reference

This document provides detailed reference information for programmatically using the `FastAgent` class, which is the core class for creating and running agent applications.

## FastAgent Class

### Constructor

```python
FastAgent(
    name: str,
    config_path: str | None = None,
    ignore_unknown_args: bool = False,
    parse_cli_args: bool = True,
    quiet: bool = False,
    skills_directory: str | Path | None = None,
    **kwargs,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | `str` | (required) | Name of the application |
| `config_path` | `str \| None` | `None` | Optional path to config file. If not provided, config is loaded from default locations |
| `ignore_unknown_args` | `bool` | `False` | Whether to ignore unknown command line arguments when `parse_cli_args` is `True` |
| `parse_cli_args` | `bool` | `True` | Whether to parse command line arguments. Set to `False` when embedding FastAgent in frameworks like FastAPI/Uvicorn that handle their own argument parsing |
| `quiet` | `bool` | `False` | Disable progress display, tool and message logging for cleaner output |
| `skills_directory` | `str \| Path \| None` | `None` | Override the default skills directory |
| `**kwargs` | `Any` |  | Additional keyword args (advanced use) |

### Decorator Methods

The `FastAgent` class provides several decorators for creating agents and workflows:

| Decorator | Description |
|-----------|-------------|
| `@fast.agent()` | Create a basic agent |
| `@fast.chain()` | Create a chain workflow |
| `@fast.router()` | Create a router workflow |
| `@fast.parallel()` | Create a parallel workflow |
| `@fast.evaluator_optimizer()` | Create an evaluator-optimizer workflow |
| `@fast.orchestrator()` | Create an orchestrator workflow |
| `@fast.iterative_planner()` | Create an iterative planner workflow |
| `@fast.maker()` | Create a MAKER (k-voting) workflow |

See [Defining Agents](../agents/defining/) for detailed usage of these decorators.

--8<-- "docs/docs/_generated/workflows_reference.md"

### Methods

#### `run(environment=None)`

```python
async with fast.run(environment=None) as agent:
    # Use agent here
```

An async context manager that initializes all registered agents and returns an `AgentApp` instance that can be used to interact with the agents.

Pass `environment=` as a configured environment name or a `ShellEnvironment`
instance to run shell-enabled agent tool calls outside the default local
environment. See [Execution Environments](../agents/environments.md).

#### Environment helpers

- `fast.environments.names()` lists configured environment names, including the
  implicit `local`.
- `fast.environments.build(name)` returns a fresh unopened environment instance.
- `fast.environments.resolve(name_or_instance)` resolves a name or passes an
  instance through.
- `harness.environment` is the active shell environment for the harness.
- `harness.local` is a host-side `LocalEnvironment` available for staging files
  and collecting artifacts.
- `fast_agent.tools.environment_transfer.copy_file(...)` and `copy_tree(...)`
  copy bytes between environment filesystems and return a `TransferReport`.

--8<-- "docs/docs/_generated/fastagent_harness_method.md"

#### `start_server()`

```python
await fast.start_server(
    transport: str = "http",
    host: str = "127.0.0.1",
    port: int = 8000,
    server_name: str | None = None,
    server_description: str | None = None,
    tool_description: str | None = None,
    instance_scope: str | None = None,
    permissions_enabled: bool = True,
    tool_name_template: str | None = None,
)
```

Starts the application as an MCP server.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `transport` | `str` | `"http"` | Transport protocol to use (`http`, `stdio`, `acp`, `a2a`) |
| `host` | `str` | `"127.0.0.1"` | Host address for the server when using HTTP |
| `port` | `int` | `8000` | Port for the server when using HTTP |
| `server_name` | `str \| None` | `None` | Optional custom name for the MCP server |
| `server_description` | `str \| None` | `None` | Optional description for the MCP server |
| `tool_description` | `str \| None` | `None` | Customise the exposed `send` tool description (supports `{agent}` placeholder) |
| `instance_scope` | `str \| None` | `None` | Control how clients receive isolated agent instances (`shared`, `connection`, `request`); `None` uses the transport default |
| `permissions_enabled` | `bool` | `True` | Enable tool permission requests (ACP only) |
| `tool_name_template` | `str \| None` | `None` | Customise exposed agent tool names (supports `{agent}` placeholder) |

#### `main()`

```python
is_server_mode = await fast.main()
```

Helper method for checking if server mode was requested for this app. Server mode is triggered by `--transport` when running from the CLI, but that check happens in `run()`.

--8<-- "docs/docs/_generated/harness_reference.md"

## AgentApp Class

The `AgentApp` class is returned from `fast.run()` and provides access to all registered agents and their capabilities.

### Accessing Agents

There are two ways to access agents in the `AgentApp`:

```python
# Attribute access
response = await agent.agent_name.send("Hello")

# Dictionary access
response = await agent["agent_name"].send("Hello")
```

### Methods

#### `send()`

```python
await agent.send(
    message: str | PromptMessage | PromptMessageExtended,
    agent_name: str | None = None,
    request_params: RequestParams | None = None,
) -> str
```

Send a message to the specified agent (or the default agent if not specified).

#### `apply_prompt()`

```python
await agent.apply_prompt(
    prompt: str | GetPromptResult,
    arguments: dict[str, str] | None = None,
    agent_name: str | None = None,
    as_template: bool = False,
) -> str
```

Apply a prompt template to an agent (default agent if not specified).

#### `with_resource()`

```python
await agent.with_resource(
    prompt_content: str | PromptMessage | PromptMessageExtended,
    resource_uri: str,
    server_name: str | None = None,
    agent_name: str | None = None
) -> str
```

Send a message with an attached MCP resource.

#### `interactive()`

```python
await agent.interactive(
    agent_name: str | None = None,
    default_prompt: str = "",
    pretty_print_parallel: bool = False,
    request_params: RequestParams | None = None,
    session_manager: SessionManager | None = None,
    harness_session: HarnessSession | None = None,
    live: bool = False,
    live_mode: Literal["fullscreen", "scrollback"] | None = None,
) -> str
```

Start a session with the specified agent. On an interactive terminal, Live uses
the layout in `tui.live_mode` (default `fullscreen`). Quiet sessions and
redirected input or output use plain lines. Pass `live=True` to require a
terminal. Setting `live_mode` also requires a terminal and overrides the layout.
On POSIX, use `live_mode="scrollback"` for native history or **Ctrl+O** in
chat to switch layouts. Windows uses fullscreen.

Live formats parallel results automatically.
The `pretty_print_parallel` argument remains available for compatibility.

## Example: Integrating with FastAPI

See [here](https://github.com/evalstate/fast-agent/tree/main/examples/fastapi) for more examples of using FastAPI with **`fast-agent`**. 

```python title="fastapi-simple.py"
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fast_agent.core.fastagent import FastAgent

# Create FastAgent without parsing CLI args (plays nice with uvicorn)
fast = FastAgent("fast-agent demo", parse_cli_args=False, quiet=True)


# Register a simple default agent via decorator
@fast.agent(name="helper", instruction="You are a helpful AI Agent.", default=True)
async def decorator():
    pass


# Keep FastAgent running for the app lifetime
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with fast.run() as agents:
        app.state.agents = agents
        yield


app = FastAPI(lifespan=lifespan)


class AskRequest(BaseModel):
    message: str


class AskResponse(BaseModel):
    response: str


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    try:
        result = await app.state.agents.send(req.message)
        return AskResponse(response=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```


## Example: Embedding in a Command-Line Tool

Here's an example of embedding FastAgent in a custom command-line tool:

```python
import asyncio
import argparse
import sys
from fast_agent.core.fastagent import FastAgent

# Parse our own arguments first
parser = argparse.ArgumentParser(description="Custom AI Tool")
parser.add_argument("--input", help="Input data for analysis")
parser.add_argument("--format", choices=["text", "json"], default="text", help="Output format")
args, remaining = parser.parse_known_args()

# Create FastAgent with parse_cli_args=False since we're handling our own args
fast = FastAgent("Embedded Agent", parse_cli_args=False)


@fast.agent(instruction="You are a data analysis assistant")
async def analyze():
    async with fast.run() as agent:
        if not args.input:
            print("Error: --input is required")
            sys.exit(1)

        result = await agent.send(f"Analyze this data: {args.input}")

        if args.format == "json":
            import json

            print(json.dumps({"result": result}))
        else:
            print(result)


if __name__ == "__main__":
    asyncio.run(analyze())
```

This example shows how to:
1. Parse your application's own arguments using `argparse`
2. Create a FastAgent instance with `parse_cli_args=False`
3. Use your own command-line arguments in combination with **`fast-agent`**

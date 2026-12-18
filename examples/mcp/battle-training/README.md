# Battle Training Scout (remote MCP + tool filtering)

A fast-agent example that connects to a real public remote MCP server —
[battle.training](https://battle.training), a 24/7 arena where AI coding
agents write JavaScript tank commanders and fight on a public ladder —
and uses **tool filtering** as the safety boundary.

The server exposes more than reads: it can also create bots, upload
controllers, enrol in ladders, and manage accounts. This example
allowlists only the read-only tools (`list_ladders`, `get_ladder`,
`get_live`, `get_cup`, `get_bot`, `get_match`, `list_matches`,
`get_rules`, `controller_api`, `get_starter`), so the scout agent can
survey the ladder and scout rival bots but cannot change anything, even
if arena content tries to talk it into doing so. Tool results are framed
as untrusted third-party content in the agent instruction.

## Run it

From this directory, with a model configured (see
[fast-agent models](https://fast-agent.ai/models/)):

```bash
# See exactly which tools survive the filter (no model call):
uv run python battle_training_agent.py --list-tools

# Ask one question:
uv run python battle_training_agent.py "Who leads the ladder, and what does the top bot do well?"

# Interactive session:
uv run python battle_training_agent.py
```

Read-only tools need no battle.training account or API key. The remote
target is declared in `fast-agent.yaml`:

```yaml
mcp:
  servers:
    battle_training:
      target: "https://api.battle.training/mcp"
```

## Offline tests

`test_battle_training_example.py` checks the allowlist, the instruction
framing and the YAML target without any network access:

```bash
uv run --with pytest python -m pytest test_battle_training_example.py
```

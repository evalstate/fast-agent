# battle.training Streamable HTTP MCP Example

This example shows how to connect `fast-agent` to a live remote **Streamable HTTP MCP** server (`https://api.battle.training/mcp`) with fail-closed security boundaries and zero API keys required for discovery and starter inspection.

## Security Boundaries Demonstrated

1. **Public HTTPS & SSRF/DNS Protection**:
   - `fast-agent.yaml` sets `transport: http` and `disallow_private_networks: true` with explicit HTTP and session read timeouts.
   - `agent.py` validates endpoints fail-closed (rejecting non-HTTPS schemes, embedded credentials, fragments, backslashes, control characters, raw IPv4/IPv6/mapped-IPv6/ambiguous-IPv4 literals, local suffixes, and non-global DNS answers), with `--allow-insecure-local` opt-in for loopback testing only.
2. **Least-Privilege Tool Partitioning**:
   - `@fast.agent` declares `tools={"battle_training": sorted(PUBLIC_READ_TOOLS)}`, exposing only the **12 public read-only tools** by default (`get_started`, `controller_api`, `get_starter`, `get_starter_sub`, `get_rules`, `get_bot`, `get_ladder`, `list_matches`, `get_match`, `list_ladders`, `get_cup`, `get_live`).
   - `whoami` is enabled only when `BATTLE_TRAINING_API_KEY` is configured.
   - The 7 non-financial write tools (`create_account`, `create_bot`, `set_bot_x`, `set_operator_x`, `upload_version`, `enrol_ladder`, `scrimmage`) require both `--enable-write-tools` and `BATTLE_TRAINING_API_KEY`.
   - `set_payout_wallet` and any unrecognized remote tool names are **permanently excluded**.
   - Inline `key` properties are stripped from tool schemas and rejected at runtime; credentials are passed only via the `Authorization: Bearer` header.
3. **Local JS Controller Preflight & SHA-256 Upload Gate**:
   - `validate_controller_js` scans JavaScript controllers with comment, string, and template-literal stripping to enforce the 262,144-byte limit, required `tick(...)` entry point, and forbidden host API checks.
   - `ControllerUploadGate` blocks `upload_version` unless the exact SHA-256 digest passed local validation.

## Quick Start

### 1. Keyless Live Probe (No API Keys Required)

```bash
uv run examples/mcp/battle-training/agent.py --probe --validate-starter armor
```

Supported starter theaters: `armor`, `sub`, `air`, `space`.

### 2. Interactive `fast-agent` Session

Set your preferred LLM provider API key (e.g. `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`) and run:

```bash
uv run examples/mcp/battle-training/agent.py --run
```

## Offline Unit Tests

```bash
uv run pytest tests/unit/examples/test_battle_training_mcp_example.py -v
```

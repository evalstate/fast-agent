# fast-agent-acp

Launch [fast-agent](https://fast-agent.ai/acp/) over the Agent Client Protocol (ACP)
from an editor or other stdio client. This wrapper installs `fast-agent-mcp` and forwards
to its `fast-agent-acp` command.

## Usage

Set the editor's command to `uvx`, with `fast-agent-acp` as the first argument.
With no configured model or agent card, the launcher answers with local setup instructions,
not a model response. To test the connection without a provider:

```bash
uvx fast-agent-acp --model passthrough
```

For a real assistant, choose a model with `--model` or `FAST_AGENT_MODEL`. For example,
to use Codex, sign in from a separate terminal under the same account, then configure the
editor to run the second command:

```bash
uvx fast-agent-acp auth provider login codex
uvx fast-agent-acp --model codexplan
```

For an API-key model, configure credentials in the agent process environment or
`fast-agent.secrets.yaml`, never in chat. Use `/setup` for guidance. Restart the agent after
changing credentials and explicitly retry your message.

`-x` enables native shell and file tools; add `--acp-client-tools` to delegate supported
operations to the editor. A working directory is **not** a sandbox. `--no-home` keeps
approvals one-time only; `--no-permissions` disables them. See the
[ACP guide](https://fast-agent.ai/acp/) for permission scope and session behavior.

## License

Apache License 2.0 - See the [main repository](https://github.com/evalstate/fast-agent) for details.

## More Information

For full documentation and the main project, visit: https://github.com/evalstate/fast-agent

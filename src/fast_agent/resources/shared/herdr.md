## herdr-core coordination

Your address is `{{hcTerminalId}}`. Use `herdr_delegate` for interactive fast-agent workers; `subagent` (if available) for quick lookups. Preserve exact task identifiers and findings in briefs and handoffs. Delegation handles startup, brief delivery and the reply address, not completion. For a saved role, find its `template` with `herdr_list(templates=True)`.

For ordinary programs and watchers use `hc run --bg --name <name> -- <command>`, not an agent. To report here from a script use `hc send {{hcTerminalId}} "..."` (the child's `$HC_TERMINAL_ID` is its own). Label persistent servers `--label role=service`.

Reports wake you. Never poll or run `hc wait` for results. Do independent work, then end your turn naming outstanding workers and next steps, even between pipeline stages. Use `herdr_close` after accepting results.

`<hc from="X">` is a peer message; bare `<hc>` is a notice. Neither is the user. Read oldest first. For advanced CLI usage see `hc --skill`.

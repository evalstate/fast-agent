---
title: Skills over MCP
social:
  title: Skills over MCP
  tagline: Use skills MCP Servers with integrity checks.
  description: Use skills from MCP Servers with integrity checks.
  alt: fast-agent social card - Skills over MCP
---

## Compatibility

`fast-agent` implements the provisional
[Skills Extension](https://github.com/modelcontextprotocol/ext-skills/blob/main/specification/beta/skills.mdx)
(`io.modelcontextprotocol/skills`) for **live runtime MCP skills** as well as
optional local-copy installation.

It uses `skills/list` and `skills/get`, reading declared files lazily with
`resources/read` (and `resources/directory/read` when advertised for dynamic skills).

When a connected MCP server advertises this capability, `fast-agent` shows it as
an MCP-backed skills registry. Opening `/skills registry` calls the paginated
`skills/list` method. Installing a listed skill refreshes its entry with
`skills/get`, downloads every file named by its `resources` manifest through
`resources/read`, and requires each downloaded file to match its declared
byte size and SHA-256 digest before writing the local copy. Sidecar metadata
records the host-assigned MCP server identity, skill URI, and resource manifest.

The MCP Python SDK verifies `SKILL.md` against the advertised frontmatter
using YAML 1.2. Quote ambiguous strings such as `yes` for compatibility with
local YAML 1.1 readers. Avoid duplicate keys, aliases and tags. The SDK limits
the YAML header to 65,536 characters and 32 levels of nesting.

!!! warning "Integrity is not trust"

    A successful SHA-256 check means the downloaded bytes match the manifest
    supplied by that MCP server. It does not authenticate the server or
    publisher, endorse the skill, or establish that its instructions are safe.
    Connect only to MCP servers you trust, and review installed skill content
    before enabling or using it.

Skill names are labels rather than identifiers. `fast-agent` preserves
same-named entries in an MCP listing and uses their URIs to disambiguate them.
The local managed skills directory can contain only one installed skill with a
given name. Because a server may return a partial or empty list, you can also
install a skill omitted from the listing when you know its URI:

```text
/skills add skill://acme/example/SKILL.md
```

The selected MCP server confirms that URI through `skills/get`. Skills with
`resources: "dynamic"` are shown in listings, but installation is explicitly
unsupported: there is no complete manifest for integrity checks or update
revisions.


## Trying it

Run or connect to a server using the Skills wire format described above.
This example uses the hosted Hugging Face MCP Server:

```text
/mcp connect --name hf https://huggingface.co/mcp
/mcp
/skills registry
/skills available --registry hf
/skills search datasets --registry hf
/skills add <number|name> --registry hf
```

`/mcp` shows when a server advertises the
`io.modelcontextprotocol/skills` extension and points you to the one-shot
`/skills available --registry <server>` browse command. Select the server and
open its **skills** tab to see what it offers and preview a `SKILL.md` with
`Enter` or `F1`; previewing does not activate the skill for the model. Use
`/skills registry <server>` when you want to make that server the active source
for subsequent skills commands.

Listings show `integrity: SHA-256 manifest; checked on install` when the server
supplies a complete resource manifest. A listing has not yet checked the served
file bytes.

The fullscreen Live demo uses a local `field-guide` MCP server with three sample
skills. It opens the catalog from `/mcp`, searches for `field-notes`, and installs
a local copy to demonstrate the manifest check. For normal use, leave MCP skills
on the server and use them live at runtime.

<div
  class="fa-terminal-demo"
  role="group"
  aria-label="Fullscreen Live demo: browse an MCP skills catalog and verify a local copy"
  data-fa-asciinema-cast="../../assets/tui/skills-over-mcp.cast"
  data-fa-asciinema-cols="96"
  data-fa-asciinema-rows="26"
  data-fa-asciinema-poster="npt:0:08.4"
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
- Source: docs/docs/assets/tui/skills-over-mcp.cast
- Regenerate: uv run scripts/docs.py cast-build skills-over-mcp
- Replay locally: asciinema play docs/docs/assets/tui/skills-over-mcp.cast
-->

## Runtime MCP skills (recommended)

When an attached MCP server advertises `io.modelcontextprotocol/skills` and
`resources`, `fast-agent` exposes its skills to the agent at runtime in **both**
programmatic tool calling (PTC) and direct (non-PTC) modes:

- **Turn-level catalog (`<fastagent:mcp-skills>`):** Available skills are
  delivered in a fingerprinted `<fastagent:mcp-skills>` context block tagged
  with `fast-agent`'s host-assigned server name. The block is emitted only when
  the catalog changes (preserving prompt caches), refreshes lazily on TTL
  expiry or `notifications/resources/list_changed`, and recovers automatically
  after compaction.
- **Lazy, verified reads (`read_mcp_skill`):** The built-in `read_mcp_skill`
  tool loads `SKILL.md` and relative companion files on demand via
  `resources/read` without unpacking files onto local disk. Static manifests
  verify byte size, SHA-256 digest, and frontmatter on every read; dynamic
  skills (`resources: "dynamic"`) verify UTF-8 and frontmatter and support
  `action="list_files"` when the server advertises `directoryRead`.
- **Policy controls:**
  - Global (`fastagent.config.yaml`): `skills.mcp.enabled` (or `skills: { mcp: false }`)
    and `skills.mcp.allow_dynamic`.
  - Per-server (`mcp.servers.<name>.skills`): `true` (default), `false`, or
    `"static_only"`.
  - Per-agent (`AgentConfig.mcp_skills`): `true` (default) or `false`.

## Local-copy installation (advanced / not recommended)

Installing MCP skills to local disk with `/skills add` is retained as an
**advanced / not recommended** option for workflows that explicitly need offline
or pinned local copies. Installed content is an explicit local copy rather than
a transparent MCP cache; only install trusted skills from an MCP server.

`/skills update` calls `skills/get` and compares the complete resource-set
revision with the installed revision. Any file addition, removal, URI change, or
digest or declared-size change creates a new revision. Updates re-fetch the
complete resource set and check every file's size and SHA-256 digest against the
refreshed server manifest; this is not publisher verification.
The top-level `fast-agent skills` CLI remains marketplace/file/GitHub oriented;
select MCP registries from an interactive session after connecting the MCP
server.

Thanks to [olaservo](https://github.com/olaservo) for contributing this feature.

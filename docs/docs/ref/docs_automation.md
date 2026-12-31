---
social:
  title: Docs Automation
  tagline: Generate reference docs, social cards, screenshots, and site builds.
  description: Generate reference docs, social cards, screenshots, and site builds.
  alt: fast-agent social card — Docs Automation
---

# Docs Automation

The docs live in this repository, so pages can include source examples directly and generated
content can be refreshed from the codebase.

## Current Flow

```bash
uv run scripts/docs.py generate
uv run scripts/docs.py assets
uv run scripts/docs.py social
uv run scripts/docs.py build
uv run scripts/docs.py screenshot
uv run scripts/docs.py assess
```

- `generate` refreshes `_generated/` from the Python source tree.
- `assets` refreshes the cast index and verifies interactive docs assets, including the vendored player.
- `social` renders per-page Open Graph PNGs from HTML using `google-chrome`.
- `build` verifies the committed social PNGs exist, then runs a strict Zensical build.
  Both `build` and `serve` run a pinned Zensical version with `uv tool run`, outside
  the project environment. Use `uv run scripts/docs.py install` to cache it before working offline.
- `screenshot` captures the built local site and the live site for visual comparison with
  `google-chrome`.
- `assess` runs deterministic screenshot checks for capture dimensions, blank or unstyled pages,
  the designed home-page header, and visible terminal areas.

## Homepage Artwork

The homepage uses cropped, display-sized WebP exports, not the full authoring PNGs.
After changing the source artwork, regenerate the committed exports with:

```bash
uv run docs/generate_home_assets.py
uv run pytest tests/unit/test_homepage_assets.py
```

The artwork test checks the combined image budget and intrinsic dimensions. Terminal-player
assets load only on pages with demos, including when reached through instant navigation.
Generated include fragments use `_generated/.meta.yml` to stay out of search; their content
remains searchable in the guides and reference pages that include them.

## Terminal Captures

Use `scripts/docs_terminal_capture.py` to run a command and write a terminal-style SVG that can be
embedded in docs:

```bash
uv run scripts/docs_terminal_capture.py \
  --command "fast-agent check models --for-model haiku,deepseek" \
  --title "Model requirements" \
  --output docs/docs/ref/terminal-model-requirements.svg
```

The script uses a pseudo-terminal through `script(1)` when available, then renders the captured ANSI
output with Rich. This makes CLI examples reproducible while still looking close to what users see
in a terminal.

Use a clean environment with no provider credentials. This example shows which environment
variables two models need, without making a model request. Use a cast instead for interactive
sessions or output that repaints lines.

![Model requirements for Haiku and DeepSeek in a clean environment](terminal-model-requirements.svg)

## Interactive Terminal Assets

The site plays checked-in `.cast` files with a vendored player. Normal builds
don't need a model, a running server or recording tools. To refresh a demo,
install `asciinema` (v2) and `tmux`, then run from the checkout:

```bash
uv run scripts/docs.py assets list          # scenarios and embed counts
uv run scripts/docs.py cast-build tui-shell # record one scenario
uv run scripts/docs.py assets              # refresh the index after editing embeds
uv run scripts/docs.py cast-check          # check the committed assets and index
```

`cast-build` is an alias for `assets-record`. The default recordings exercise
the local CLI with temporary workspaces and sample data. They don't require
account credentials. Choose the scenario by what you want to show:

| Scenario | What it records |
| --- | --- |
| `tui-history` | Recall a prompt, filter history with **Ctrl+R** and edit the match without sending it. |
| `tui-transcript` | Focus the transcript with **Shift+↑** and open the search and Python call for a local Hugging Face fixture. |
| `tui-tools` | Filter the local catalog with **Ctrl+F** and add a tool definition to the draft without invoking the tool. |
| `tui-shell` | Review Git changes, check inference with **F4**, then copy shell output into a draft. |
| `model-picker` | Filter for `sol`, tune reasoning, context and compaction, then save `sol-focus` with placeholder credentials. |
| `llamacpp-quickstart` | Start a chat with `fast-agent local`. Requires one active llama.cpp model on port `9931` or `8080`. The recorder warms up the model first. |
| `llamacpp-local` | Connect through **My Models** and translate a greeting. Requires one model on `http://localhost:19931` (see [SSH forwarding](../models/providers/llamacpp.md#connect-through-ssh)). A separate prompt warms it up before capture. |
| `skills-direct-install`, `skills-slash-commands` | Install and check for updates from a temporary Git repository using the CLI or fullscreen Live. |
| `skills-over-mcp` | Browse and install from a local SEP-2640 server. The manifest digest checks integrity, not publisher identity. |
| `mcp-tool-schema` | Browse `/tools` and inspect the input and output schemas of `hf__hf_whoami`. |
| `hf-image-generation` | Replay an alpine landscape through a local MCP server and scripted model, then inspect transport activity. Half-cell rendering preserves the image in terminal cells. |
| `elicitation-sandbox` | Review and submit a simulated sandbox request without provisioning infrastructure. |
| `mcp-inspect-legacy` | Inspect session and health information on a local legacy Streamable HTTP connection. |

The [A2A guides](../a2a/client.md) have a separate batch recorder:
`uv run scripts/a2a_docs_pipeline.py record`. It needs `curl`, `jq` and free
loopback ports `41241` and `41242`. This refreshes both A2A casts and the index;
use `generate` separately to update the example snippets. See
`docs/docs/assets/asciinema-index.json` for the recording commands, dimensions
and pages that embed each cast.

Before publishing, replay the cast in the built guide. Choose a
`data-fa-asciinema-poster` time when the feature is fully visible, not halfway
through typing. Check both **Light** and **Dark**, including the last frame.
Review the raw recording for private paths, credentials and unexpected terminal
output, even if they aren't visible in the poster.

## Social Cards

Every Markdown page gets a committed 1200×630 PNG under `docs/assets/social/`. `overrides/main.html`
points Open Graph and Twitter metadata at those page-specific images.

Regenerate cards locally after adding or renaming docs pages:

```bash
uv run scripts/docs.py social
```

The script renders a designed HTML card with `google-chrome`, then optimizes the PNG. The normal
docs build does not require Chrome; it only fails if an expected image is missing, which catches
Cloudflare Pages builds where a new page was committed without its card.

## Visual Assessment

`scripts/docs_visual_assess.py` adapts the screenshot QA pattern used by the visual inspection tools
in `/home/ssmith/temp/html-agent-dev`: deterministic checks run first, and an optional vision judge
can inspect the same screenshots with a docs-specific rubric.

```bash
# Run deterministic checks only
uv run scripts/docs.py assess

# Write the vision prompt/card without calling a model
uv run scripts/docs_visual_assess.py --dry-run

# Run the vision judge when credentials are available
uv run scripts/docs_visual_assess.py --vision --model gpt-5.5
```

The deterministic path is intended for routine local and CI use. The vision path adds checks that
pixel metrics cannot reliably catch: literal Markdown artifacts, overlapping labels, awkward mobile
wrapping, weak feature copy, and whether CLI examples read like real terminal output.

## Source-Backed Includes

`pymdownx.snippets` is configured with both `docs/docs` and the repository root. Documentation
pages can include examples directly from `examples/`:

```markdown
--8<-- "examples/workflows/parallel.py"
```

Prefer direct includes for examples that are meant to stay runnable. This keeps docs and examples
on one source of truth and makes drift visible in ordinary code review.

## Source-Backed Configuration

For defaults that appear in code, docs, and sample config, keep the Pydantic settings model as the
authority and generate reusable snippets. `docs/generate_reference_docs.py` writes compaction
snippets from `fast_agent.config.CompactionSettings`; docs pages include those snippets instead of
copying values such as `compaction.threshold` by hand.

The annotated setup template lives at `examples/setup/fast-agent.yaml`, and the packaged setup
resource is copied from that path during build. When a setup value mirrors a code default, add or
update a focused test that parses the setup template and compares that value with the corresponding
settings model.

## Plugin API Reference

`docs/generate_plugin_api_docs.py` reads the plugin command dataclasses and runtime protocol from
`src/fast_agent/command_actions/`, writes `_generated/plugin_api.md`, and the plugins guide includes
that snippet. This keeps handler signatures, context fields, result fields, and runtime methods
aligned with the implementation.

## Proposed Next Automations

- Add a CI docs job that runs `uv run scripts/docs.py generate`, fails if generated files changed,
  then runs `uv run scripts/docs.py build` and `uv run scripts/docs.py assess`.
- Add a snippet verifier that scans docs for `--8<--` includes and confirms every referenced file
  exists under an allowed root.
- Add example smoke tests for docs-included examples so pages cannot point at broken sample code.
- Store baseline screenshots for the home page and provider docs page, then compare new Chrome
  screenshots in CI with a small pixel-difference threshold.

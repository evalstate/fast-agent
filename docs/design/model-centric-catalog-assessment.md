# Group by model, select a route

**Design assessment · 31 December 2026 · `5ff84caad6` plus the current worktree.**
[Open the offline model atlas](model-centric-catalog.html) in a browser. Try **Kimi · video**,
**GLM · JSON**, **Astra · plans** and **Qwen · local**, then switch to **By provider**.
The atlas is a snapshot, not a second catalog or a proposed dispatch implementation.

## Decision

**Make the model the unit of explanation, the route the unit of selection,
and the deployment the unit of observation.** Start with the reference and
search. Keep provider setup and the existing ready-to-run picker paths.

Three findings drive that recommendation:

- There is real duplication: **108 current routes fit in 71 useful browsing
  groups** in the experiment. But 47 groups have just one route. A compulsory
  model → provider wizard would add a step for most groups.
- Much of the **plumbing** of profiling is shared. The **evidence** is not.
  The database can supply an effort ladder and the UI can cycle it without
  knowing the provider. It cannot tell us that a deployed template accepts
  that effort or replays a tool call correctly.
- A model-first view should make a **wrong route harder to choose**. Today
  five generated reference rows point at a different provider when typed,
  and a picker filter can hide the exact preset behind another billing route.
  Fix that before changing any defaults.

| Option | What it buys | Where it fails | Decision |
|---|---|---|---|
| Keep provider-first everywhere | Easy setup, minimal work | The user has to know which guide, namespace and backend to compare | Keep as an access lens |
| One model with a preferred or first available provider | Shortest possible list | Changes account, price, privacy, API and replay based on installed credentials; fails for opaque deployments | Reject |
| Model index + explicit route options + independent endpoint entry | One explanation, visible exceptions, old strings still mean the same thing | Needs a small set of reviewed links and route-aware preview data | **Pilot** |

## What it would look like

A model page should answer “can I use this for my task, and what do I type?”
before explaining setup. For example:

> **Kimi K3.1 Pro** · text and images · 1,048,576 context · 131,072 output ceiling<br>
> Low / high / max reasoning. Both catalog entries use JSON schema and suppress
> regular tools during structured generation.<br>
> **Hugging Face → Fireworks** · `kimi` · `hf.moonshotai/Kimi-K3.1-Pro:fireworks-ai`<br>
> Text and images. `reasoning=off` sends **low**.<br>
> **Moonshot direct** · `kimik31` · `moonshot.kimi-k3.1-pro`<br>
> Also lists **video**. `reasoning=off` sends **max**. Separate credentials.

This is one explanation with two accountable actions. It is **not** an
assertion of identical weights. Show shared facts only when compatible across
the displayed routes. If one route has no evidence, say *unknown* there;
don't promote a union to a guarantee or hide a useful capability in an
intersection. “Catalog supports”, “adapter requests”, “endpoint reports”
and “observed in a test” are different claims.

For a terminal, keep ready choices directly selectable. A comparison view
could look like this (illustrative access, not a probe of this machine):

```text
Ready      My Models      Not ready               filter: sol

GPT-6.2 Sol
  Codex plan        sol            high     500k    long 872k
  OpenAI API        gpt62sol       medium   272k    long 1,050k
  GitHub Copilot    copilot.sol    medium   272k    no long option

Selected: Codex plan · codexresponses.gpt-6.2-sol?reasoning=high
```

The heading is not executable. On a narrow display keep account/billing and
the selected spec visible before confirmation. Show a single route inline;
expand alternatives or presets without forcing a second step. Never move the
cursor to a different account as a credential check finishes.

## The inventory is several different populations

Offline counts from Python objects after module initialization, not text
matches. No home overrides, user credentials, discovery results or external
requests. Includes the internal utilities where the catalog includes them.

| Source | Measured | Meaning |
|---|---:|---|
| `llm/provider_types.py`, `llm/model_factory.py:152–200,1436–1486` | 24 provider codes | 23 class mappings plus Copilot dispatch by exact model; internal models also have special classes |
| `llm/model_database.py:52–228` and `ModelDatabase.MODELS` | 171 static keys; 43 fields | 122 distinct serialized parameter sets. 14 keys have no default provider. Not 171 callable model names or checkpoints |
| `_PROVIDER_MODEL_OVERRIDES` / `_PROVIDER_WIRE_MODEL_NAMES` | 107 overrides across 9 codes; 17 wire spellings | Materialized variants, including generated copies. The wire-name map is HF-specific |
| `llm/model_aliases.py` | 266 built-ins → 178 literal targets | 58 carry queries; 23 names contain spaces; 26 names overlap database keys. 11 retired HF names are error hints, not redirects |
| `llm/model_selection.py:28–81,417–628` | 139 curated rows, 17 nonempty provider buckets | 117 current, 22 non-current; 34 marked fast, 32 current and fast. Includes labels, descriptions and order |
| `llm/provider/openai/huggingface_router_profiles.py` | 66 ordered rules for 33 profile keys | 18 keys have multiple rules. 23 current HF rows, 22 pinned, 21 match a rule; a rule is not evidence of hosting |
| `llm/provider/copilot/models.py` | 30 allowed IDs, 19 current picker rows | 12 Messages, 13 Responses, 5 Chat Completions contracts across the 30 |
| `docs/docs/_generated/models_reference.md` | 170 rows | A capability table with a representative spelling and provider, not a route inventory |

Paths beginning `llm/`, `ui/`, `core/`, etc. are relative to `src/fast_agent/`.
The quantities are **not additive**. The same object can appear in several lists;
a working custom deployment can appear in none.

The 24 codes are a compatibility interface, not a taxonomy of model makers:

| What a code can select | Codes |
|---|---|
| API or access method at one vendor | `openai`, `responses`, `codexresponses` |
| Direct vendor or inference service | `anthropic`, `google`, `deepseek`, `moonshot`, `zai`, `xai`, `metaai`, `tencent-eval`, `aliyun`, `groq` |
| Cloud platform, project or deployment | `anthropic-vertex`, `google-vertex`, `azure`, `bedrock` |
| Router, gateway, subscription or function | `hf`, `openrouter`, `copilot`, `tensorzero` |
| Compatible API contract or internal utility | `generic`, `openresponses`, `fast-agent` |

The categories overlap. Keep the codes for parsing and configuration; show
provider, API, account type and serving backend separately where they differ.
`vllm` and `llamacpp` are server kinds, not two more required provider codes.

### How much would grouping help?

I resolved every alias and every row's **`model`**, not its display token.
All 266 aliases matched their target and all 139 rows resolved to their
advertised provider with parameters. For this static comparison a route is
`(provider, resolved wire ID including HF suffix)`; a selection adds the
parsed non-default `ModelConfig` fields, excluding duplicated provider/name.
This counts distinct settings, not necessarily distinct final HTTP payloads.

| Input | Rows | Routes | Selections |
|---|---:|---:|---:|
| Built-in names | 266 | 159 | 177 |
| Curated, including non-current | 139 | 130 | 138 |
| Current | 117 | 108 | 116 |

For Current, normalizing the wire ID after separating HF backends produces
**78 candidate keys**. Nineteen span providers (51 rows). Twelve of those 19
already differ in at least one of input MIME list, context, long window,
output, JSON/tool policy, reasoning choices/default or programmatic tool
calling (PTC) default. This is before adapter-only differences.

The atlas makes just seven further joins: four Copilot Claude versions with
their hyphenated counterparts, and the native/HF pairs for Kimi K3.1 Pro,
GLM 5.3 and GLM 5.3 Flash. That yields **71 groups: 22 cross-provider,
two with multiple HF backends only, 47 single-route**. They are proposed
navigation links, not a canonical checkpoint count. No aliases, versions or
wire names were rewritten.

| Hypothetical enabled subset, Current only | Routes → headings |
|---|---:|
| All | 108 → 71 |
| Google + Google Vertex | 19 → 10 |
| Responses + Codex | 14 → 10 |
| HF + Moonshot + Z.ai | 24 → 19 |
| HF + Anthropic + Google + Responses | 46 → 44 |
| HF alone | 20 → 18 |

**The global reference benefits much more reliably than an individual's
Ready tab.** These are scenarios, not usage telemetry. Model-first search
is valuable even where collapsing rows buys almost nothing.

## What resolves today

| Stage | Existing owner and behavior | Implication |
|---|---|---|
| Choose intent | `core/model_resolution.py:71–136,161–193,258–272` chooses explicit agent model, CLI, config, then `FAST_AGENT_MODEL`; explicit `$system.default` yields to CLI. Exact `$namespace.key` references recurse with cycle detection and candidate fallback. Startup/last-used and resume have separate paths | A configured role such as `$system.fast` is not a speed flag or an alias. Retain the original intent and its source |
| Parse | `llm/model_factory.py:756–900,1194–1279` splits query and suffix, expands a preset, applies explicit options over preset defaults, resolves slash/dot provider or inference, validates options. 40 accepted query spellings do not mean 40 universal controls | Use the parser; don't split on dots, colons or slashes in a docs renderer |
| Hydrate | `llm/model_factory.py:1295–1415`, `llm/resolved_model.py:25–90,391–420` build `ResolvedModelSpec`: selected text, source, provider, wire name, overlay, `ModelConfig`, optional `ModelParameters` | Best starting point for previews. Already separates the sent name from borrowed capabilities; not the final wire contract |
| Apply policy | `llm/resolved_model.py:177–232,271–337`, `llm/fastagent_llm.py:431–455`, adapter code | Sampling, max, timeout, service tier and tool policy have field-specific precedence. A selection setting and a per-call request are different. Don't replace them with one blind dictionary merge |
| Run and remember | `commands/model_capabilities.py`, `commands/model_details.py`, `session/snapshot.py:1099–1120`, `session/hydrator.py:1044–1071`, `cli/runtime/resume_endpoint.py` | Prefer active LLM information. Resume uses overlay, saved spec, then provider/model fallback. A floating alias or changed endpoint can re-resolve differently; a display group cannot restore a session |

### Codes, aliases and identity

There isn't one independent “model code” registry. The grammar carries several
kinds of name:

- `astra`, `sol`, `codexplan` are **preset bindings**, not neutral product
  codes. `astra` and `codexplan` currently coincide; `persistent` chooses
  different tuning. `codex` itself selects `responses.gpt-5.3-codex`.
  `gpt-6.2-sol` and `gpt62sol` select metered Responses, not `sol`.
- `provider.model` and `provider/model` are routes, but `org/model` can also
  be a literal model ID. `openai/gpt-oss-120b` parses as provider `openai`,
  wire `gpt-oss-120b`; `hf.openai/gpt-oss-120b` preserves the organization.
  Twelve bare database keys failed resolution. A DB key is not a copyable command.
- `glm` pins HF GLM 5.4 on Prime Intellect; `glm:modal` replaces the backend.
  `zaiglm` selects native **5.3**. `opus` is native 5.6, `copilot.opus` is
  5.5. Never infer equivalence by removing prefixes or matching “latest”.
- `generic.lab-chat?profile=qwen/qwen3.8-27b` sends `lab-chat`. The profile
  selects **static metadata**, not HF routing, credentials, or a model download.
  `?profile=qwen38-27b` fails: the shortcut is not a static profile ID.
  `--model-profile` is CLI sugar. A qualified profile can borrow provider
  overrides; it still must not choose the endpoint.
- A saved or temporary overlay can carry a connection, auth source, headers,
  opaque served ID, defaults and profile. Keep its identity. Runtime presets
  include local overlays; ephemeral overlays supersede disk names. A friendly
  label is deliberately lossy (`llm/model_display_name.py:23–66`).
- Keep short aliases for typing, qualified specs for reproducibility, and
  explicit “follows latest”, “pinned”, “compatibility” and “retired” labels.
  Prefer a short, unambiguous no-space code for new presets. Keep older
  spellings working; never silently replace a retired backend or repoint a
  payment route to whichever credentials happen to work.

## The selector and reference disagree in actionable ways

### 1. The reference sometimes routes elsewhere

`docs/generate_reference_docs.py:1150–1211,1286–1339` groups presets by normalized
name, chooses an alias, infers a provider with hand-written exceptions, reads
metadata and sorts by provider. It already adds Astra's public API by hand.
The provider-specific alias includes follow another path. A global re-sort
would preserve the underlying mistakes.

I fed each displayed first-column string back through the factory:

| Displayed input | Labeled | Actual | If the label is intended, spell it as |
|---|---|---|---|
| `google/gemma-4-31b-it`, `google/gemma-4-26b-a4b-it` | HF | Google; no hydrated profile | `hf.google/gemma-4-31b-it`, `hf.google/gemma-4-26b-a4b-it` |
| `moonshotai/kimi-k2`, `moonshotai/kimi-k2-thinking`, `moonshotai/kimi-k2-instruct-0905` | Groq | HF | Prefix each full ID with `groq.`, **if still supported** |

The two Gemma reasoning examples inherit the discrepancy. All five qualified
forms resolve offline with metadata. Review the intended
routes rather than assuming the label is correct. Add a generator test:
every advertised command and example must resolve to its row's provider,
wire ID, pin and intended tuning. Validate in an isolated home. Only 66 of
the 108 current provider/wire pairs occur directly in this representative
table; the rest are not necessarily undocumented elsewhere.

### 2. The picker collapses presets before search

`ui/model_picker_common.py:267–351,393–429` builds options.
`ui/model_picker_state.py:832–913,1058–1134` deduplicates direct entries by
provider, parsed name (including backend) and profile, or by overlay alias.
Ordinary tuning is not in that key. The row's edit key and returned selection
are different again (`:144–155`). These distinctions matter.

With every listed provider marked active, xAI OAuth ready, no overlays or
recents, the real controller showed **108 Current / 241 All** non-manual rows.
Current dropped nine rows: one true synonym (`codexplan`) and **eight
distinct settings** (`persistent`, `kimi26instant`, `qwen35instruct`,
`qwen36instruct` and four X Search options). They can still be callable.

- In that fixture, filtering Ready by each exact alias returned other routes
  but not its target in **16** cases, and no row in **7**. `glm53` showed
  only Z.ai; `persistent` matched a metered Responses description. This is a
  filter, not an automatic dispatch. Exact entry (Ctrl+G) recovered all 243
  no-space names; the 23 containing spaces are rejected at the input boundary
  (`ui/model_picker_state.py:710–760,762–806`).
- Twenty of 139 `CatalogModelEntry.alias` values do **not** round-trip to
  `entry.model`: 19 Copilot labels and Codex's non-current `gpt-5.4-mini`.
  The picker normally returns a qualified spec, not that label. Keep this
  safeguard. Eight token strings recur in different provider buckets.
- `entry.fast` and `ModelSelectionCatalog.is_fast_model(entry.model)`
  disagree on 19 rows (16 current). One is curation, the other profile
  metadata. Neither is a paid fast service tier or `$system.fast`. Name
  the concepts separately before trying to reconcile the flags.

**Change:** index every alias and exact spec *before* grouping. Pin an
unambiguous exact match above fuzzy matches, with its real readiness, tuning,
account and cost boundary. If unavailable, offer setup or explicit alternatives,
not the same name on another account. Preserve a deliberate filter mode.
Group synonyms only when settings agree; show named variants under the route.

### 3. “All” and “ready” are scoped

`list_all_models(None)` returns DB names; the provider-specific form uses
defaults, special Vertex IDs, overlays and discovery. `static_model_ids`
yields **0 Copilot / 1 Codex** despite **19 / 4** current picker routes.
Picker All adds static options to curated entries; it isn't the live market.
`check models openai` uses a provider-family scope while `/model catalog`
uses a specific provider. `model presets` includes runtime aliases.
OpenRouter is the only `ProviderModelCatalogRegistry` discovery adapter;
model-URL discovery is a separate mechanism.

Retain **Ready / My Models / Not ready**, provider filters, recents and
plan-first order, pending activation, exact/manual entry, tuning, save and
model-reference setup. Azure, Bedrock and OpenRouter have manual paths.
Copilot sign-in, xAI Fast OAuth, Vertex ADC and independent overlay credentials
are not one `available` boolean. “Credentials present” isn't entitlement or a
successful request. Separate *listed*, *configured*, *access checked* and
*tested*. Don't query endpoints when drawing a static list.

Live `/models`, switching, insertion, mention completion, setup, startup,
ACP and the separate HF ACP wizard aren't one UI. Share data, not all actions:
preserve insertion and private-endpoint restrictions, setup dry-run, and
noninteractive ACP behavior. Recents retain only five safe selections per
home, deduped by base with a query allowlist (`ui/model_recents.py:24–32,117–155`).
Don't expand that storage to arbitrary URLs, sampling strings or secrets.

## How much profiling is actually abstracted?

**A lot of reuse, not automatic conformance.** Comparing each of 107 materialized
overrides to its source across the 43 fields gives a median of **three**
changed fields, **two** ignoring `default_provider`. Excluding that routing
field, **90/107 change at most four**. The comparison uses 94 exact DB keys,
eight Copilot Claude spelling mappings, one dated Vertex ID and four OpenRouter
Grok mappings. The latter 13 use explicit relationships in the code, not a
general name heuristic.

This is evidence for *showing differences*, not “84% of profiling is done”.
Vertex and Copilot generate 73 of the 107 entries. Defaults can already be
provider-shaped, nested fields can encode whole protocols, and a single change
to replay can break the next turn. `ModelParameters.tokenizes` lists MIME
types; it isn't a tokenizer implementation, an upload guarantee or a token
accounting method.

| Layer | Reusable today | What remains specific |
|---|---|---|
| Model/profile | Limits, input declarations, effort and verbosity specs, common tool policy, model guidance; typed validation and UI controls | Training vs serving limits, supported input encodings, persona/tool preferences, compaction and process policy are different kinds of facts |
| Provider/API | Class dispatch, shared Chat/Responses machinery and defaults | Auth, endpoint, billing, transport, native tools, headers, replay, streaming parser, service tiers and protocol-specific validation |
| Router backend | Ordered `RouterProfileRegistry` and reusable reasoning strategies | For HF, 62 rules set reasoning behavior, 31 preserve raw reasoning, 29 omit default max, 12 set JSON mode, 11 impose output ceilings. Counts overlap |
| Deployment | Catalog matching, URL interrogation, runtime overlays and explicit profile borrowing | Server version, adapter, template, context slot, flags, quantization, missing data and account-specific access |
| Evidence | Existing [onboarding harness](../../tests/e2e/onboarding/README.md), [integration reports](../docs/models/integration/index.md) | An exact route, API, server/config and date. A smoke test is not proof of maximum context, strict enforcement, billing or availability elsewhere |

### Exceptions that must survive

| Case | Why a model-level boolean would be wrong |
|---|---|
| Sol / Astra | Plan and metered routes differ in effort, base/extended windows and max-token support. Copilot has its own transports/limits. Astra Chat disables default PTC. Persistent is not interchangeable across APIs |
| Claude / Gemini | Anthropic direct, Vertex and Copilot differ in web tools, file handling and betas. Gemini on Copilot uses Chat, narrows media, clears catalog JSON mode, changes compaction and drops Google Search; Google Vertex tiers differ too |
| GLM / Inkling | Pinned HF resolution applies profile **limits**, not every adapter rule. `glm53` reports `object` in `ResolvedModelSpec`; DeepInfra requests `schema`, Together falls back to object. Inkling changes schema envelope, stream assembly and output cap by backend |
| DeepSeek / Kimi | A dated HF checkpoint isn't a native service alias. Responses can mean plaintext rather than encrypted reasoning replay. Kimi's two routes use different max-token fields and handling of sampling/parallel tools despite nearly identical limits |
| Custom endpoints | “OpenAI-compatible” doesn't establish Chat vs Responses, effort encoding, replay mode, native web tools or service tiers. A custom Responses base URL isn't necessarily `OpenResponsesLLM` |

HF routing is **explicit suffix → configured default → `HF_DEFAULT_PROVIDER`
→ router choice** on the normal router. A dedicated endpoint is distinct.
First-match rules distinguish wildcard, unpinned, named backend and custom
endpoint. An unspecified backend is not a known provider. Generic/custom Chat
also borrows some endpoint reasoning behavior from the HF profile machinery;
that reusable piece need not turn an endpoint into HF.

Key sources: `llm/model_database.py:1820–1943,2613–2735`,
`llm/router_profiles.py:17–65`, `llm/provider/openai/{huggingface_router_profiles,llm_huggingface,provider_profiles,openresponses}.py`,
[request tests for Kimi](../../tests/unit/fast_agent/llm/providers/test_kimi_k31.py)
and [HF profile tests](../../tests/unit/fast_agent/llm/providers/test_llm_huggingface_router_profiles.py).

## vLLM and llama.cpp: attach deployments, don't mint provider variants

`--model-url` selects a served ID from a listing, inspects optional metadata,
and creates an ephemeral overlay. Generic Chat is the ordinary default; HF
hosts have separate routing/auth rules, and explicit Responses uses
OpenResponses. `local` is a separate llama.cpp path using `/props` and
OpenResponses. A direct custom Chat URL can instead probe limits lazily,
taking the smaller known window. These paths do not negotiate equivalent APIs.

- vLLM can report `max_model_len`; a LoRA child can borrow missing limit and
  profile information from its parent. Keep the child's ID and identity.
- llama.cpp may expose configured vs training context, slot-specific props,
  prediction defaults, modalities and template capabilities. Query a ready
  router child without autoloading it. Missing effort support is not explicit
  `false`; advertised tool flags don't establish a working tool loop.
- For model-URL discovery, reported runtime/card limits take priority over
  profile estimates. Unknowns currently get 32,768 context, up to 16,384
  output, text and a schema default. These are **fallbacks**, not findings.
  Live modalities can override borrowed ones. An explicit profile doesn't
  necessarily win over metadata already populated from a fallback.

The following were synthetic listings passed through actual discovery and
overlay builders, with network disabled in the fixture:

| Presented ID | Evidence | Result, not an inference call |
|---|---|---|
| `lab-chat` | vLLM root `Qwen/Qwen3.8-27B`, text only, 65,536 | Same wire ID; Qwen profile, text, 65,536 context and clamped ceiling, not hosted 262,144 |
| `lab-adapter` | Parent `lab-chat`, no own modalities | Inherits profile and limit, but can regain the profile's wider MIME set. Don't treat those as observed |
| `Qwen3.8-27B-Q4_K_M.gguf` | llama.cpp card, text only, 8,192 | Same profile by filename; separate served ID and 8,192 ceiling |
| `tenant/GLM-5.3-Flash` | Exact root `zai-org/glm-5.3-flash` | Earlier leaf candidate selects native `glm-5.3-flash`, importing PDF/video metadata absent from the namespaced profile |

`llm/llamacpp_discovery.py:524–616` expands candidates in order, strips
quantization and considers leaves; `Qwen/Qwen4-35B-A3B-FP8` can even match
the unquantized profile. Six static leaf names collide across namespaces.
Treat matching as **evidence for a suggested profile**, not a join key.
Prefer explicit binding, then unmodified exact IDs/roots, then recorded
inferences. Show conflicting matches or leave an endpoint standalone.
Don't make a user's `local-chat` change identity because they borrowed a
different profile.

Sources: `llm/model_url_discovery.py:534–808`, `llm/llamacpp_discovery.py:652–807`,
`llm/model_overlays.py:91–139,565–645`, `llm/provider/openai/llm_openai.py:2286–2334`,
`ui/live/model_connection.py`, `cli/commands/go.py:544–596,660–692`.

### Separate correctness work, even if the UI stays as it is

These are reproducible offline divergences, not claims that live providers failed.

1. **Keep the endpoint when interpreting a name.** With a synthetic HF
   overlay `labhf` and custom base URL, `labhf:novita` expanded the model but
   resolved as `direct` with no overlay or custom URL. Reject unsupported
   suffix editing or preserve the connection explicitly. Never quietly leave
   the chosen origin (`llm/model_overlays.py:737–759`, `llm/model_factory.py:1217–1228,1295–1355`).
2. **Round-trip request behavior, not just YAML.** On an unknown vLLM
   OpenResponses card, `_build_response_args` initially omitted `include`
   and the output cap. After `_save_plan` → `_write_new_overlay` → reload,
   the *same ID* requested `reasoning.encrypted_content` and
   `max_output_tokens=16384`. With explicit Qwen4 on a card without limits,
   the synthesized 32,768 context persisted and the ceiling fell from 32,768
   to 16,384. Preserve the replay policy and distinguish inferred fallback
   from reported facts; test a second turn (`ui/live/model_overlay_save.py:139–200`,
   `llm/provider/openai/openresponses.py:117–142`).
3. **Scope dynamic facts.** Registering synthetic OpenRouter `demo/tiny`
   at 4,321 tokens also affected `hf.demo/tiny`. For `openai/gpt-5.4`, the
   fully qualified lookup returned 4,321 but factory hydration returned
   272,000 after reparsing the wire ID. The fetch cache is scoped; the
   normalized runtime metadata maps are not. Scope by provider, endpoint,
   non-secret access scope and raw ID, with refresh/invalidation. Never
   reparse an already separated wire ID as user input (`llm/openrouter_model_lookup.py:87–97,240–261`,
   `llm/model_database.py:1946–2012,2511–2599`).
4. **Use the resolved route for budgets and diagnostics.** For 16 Codex
   aliases, default-provider lookup says Responses. `get_model_params("sol")`
   returns 272,000 vs 500,000 through the factory. The different-request-model
   helper explicitly special-cases only HF. Check fallback usage/trace paths
   and doctor equivalence (`llm/usage_tracking.py`, `session/trace_export_codex.py`,
   `commands/handlers/models_manager.py:272–297`). This does not mean all
   ordinary requests use the wrong budget.

## Smallest architecture worth adding

Build a **read-only projection** over existing resolution, not a replacement
database. Use one isolated static input for docs, and augment it with a
local inventory snapshot for the UI. Don't load homes or credentials while
generating public pages. A future projection should make these identities explicit:

| Object | Owns | Must not decide |
|---|---|---|
| Browse group | Stable editorial ID, title, family/version, reviewed links; optional for unknowns | Dispatch or provider preference |
| Profile | Existing static key, shared defaults, provenance of match | Identity of weights, origin, availability |
| Route | Provider code, API, exact wire ID, pin or routing policy, access class | Which account to try next |
| Deployment | Opaque local connection identity, served ID, adapter/parent, scoped observations, freshness | Public catalog facts about other deployments |
| Selection | Original reference/alias or direct input, route/deployment, profile and typed settings with explicitness | Equality based on label or base ID alone |
| Capability evidence | Per-field value, scope and source: declared, inferred, reported, configured, adapter policy or tested | Turning missing evidence into “yes” |

Use existing `ResolvedModelSpec` for the selection. Add only the missing
**links** between differently spelled model versions and a route preview
that can explain policy. Resolve eligible variants first; factor out equal
facts for display **afterwards**. Derive the preview from the same pure
adapter decisions used by requests, starting with HF structured mode and
limit handling. If the backend, tools or access aren't known yet, expose
the condition. Don't reproduce request builders in the docs generator.

`ModelParameters` is not a neutral base today. Keep its compatibility surface.
Separate ownership gradually: model defaults; route and protocol constraints;
deployment facts; agent preferences such as edit tool, PTC and polling;
curation such as “featured”. In particular, **do not drop `default_provider`**
just because it looks redundant: lookup and even replay inference use it.
A field-by-field migration with equivalence tests is safer than a new YAML
hierarchy, a universal sparse merge or a provider × model cross-product.

## Rollout and stop conditions

1. **Correctness first, independent of the redesign.** Add failing behavioral
   cases for the five reference mismatches, `glm53`/`persistent` filtering,
   overlay origin, saved OpenResponses and dynamic isolation. Resolve the
   intended contracts explicitly. Baseline aliases, references, old sessions,
   handoff restrictions and retired-name errors. Don't silently migrate them.
2. **Docs pilot.** Generate a model-first alternative to `models_reference`
   from the static projection. Hand-author only identity links and concise
   exception explanations for Kimi, GLM, Sol/Astra, Qwen and one Gemini/Claude
   gateway pair. Keep the HF guide about identity, access, limits and routing;
   turn `huggingface-models` into a filtered index with stable anchors.
   Preserve existing provider pages, deep links, alias includes and a
   reverse provider index. Do not create 171 manually maintained pages.
3. **Search before layout.** Feed the same projection to catalog output and
   the shared picker controller. Give exact input, alias variants and account
   badges priority; trial grouping as an optional view. Keep the fast direct
   path for one route. Test keyboard, narrow screens, pending auth reordering,
   setup, insertion, ready/not-ready and resume, not just table contents.
4. **Deployment refinement.** Surface inferred matches and effective limits,
   allow correction, keep unknown endpoints usable. Test two hosts serving
   the same ID, LoRA/quant variants, missing vs negative metadata, saved and
   reconnected endpoints and explicit replacement without credential drift.
   Use opt-in route conformance for claims that genuinely require inference.

**Ship criteria:** no unexplained change to provider, wire name, endpoint,
auth boundary, backend or tuning for existing inputs; all generated examples
round-trip; no additional network activity on browse; no extra confirmation
for a single unchanged route. Compare task success for “Kimi with video”,
“Sol on my plan”, “GLM on this backend” and “my local Qwen” against the
existing picker. If grouping adds friction, keep the model-first docs,
exact-search correction and comparison panel, and leave Ready flat.

## Verification and reproducibility

- Used `uv run --locked --no-sync` in isolated environments. **2,551 unit
  tests passed** across 61 relevant files (93 warnings), covering resolution,
  aliases/catalog, profiles, request adapters, picker, CLI, ACP, overlays,
  resume and generated reference behavior. The divergences above are additional
  probes, not existing test failures.
- A local headless browser checked the atlas's 266 alias lookups, all 116
  qualified selections, switching views, synthetic deployments, variants
  and all 71 groups at 320, 390, 817 and 1,240 px. It is a static illustration;
  its provider view is not a simulation of login, ranking or entitlements.
- No live model, billing, latency or availability tests. The checked-out
  tables and tests describe fast-agent behavior, not a provider SLA. The
  [onboarding suite](../../tests/e2e/onboarding/README.md) tests one named
  route at a time; retain that scope and cost control.

To recheck the central counts with the installed project, run this in a fresh
process with an empty home and working directory, no provider configuration
and no registered ephemeral overlays. For the controller fixture, supply a
`ModelPickerSnapshot` with the standard picker provider order, built-in entries,
all `active=True`, `oauth_ready=True`, no recents, and compare `selection_spec`
rather than labels. For the reference check, resolve each first-column token
in the generated Markdown and compare `provider.config_name` to column two.

```python
from fast_agent.llm.model_aliases import BUILTIN_MODEL_ALIASES as aliases
from fast_agent.llm.model_database import ModelDatabase as db
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_selection import ModelSelectionCatalog as catalog


def selection(spec):
    r = ModelFactory.resolve_model_spec(spec)
    tuning = r.model_config.model_dump_json(
        exclude={"model_name", "provider"}, exclude_defaults=True
    )
    return r.provider.config_name, r.wire_model_name, tuning


entries = [e for rows in catalog.CATALOG_ENTRIES_BY_PROVIDER.values() for e in rows]
print(len(db.MODELS), len(db._PROVIDER_MODEL_OVERRIDES))  # 171, 107
for inputs in (list(aliases), [e.model for e in entries], [e.model for e in entries if e.current]):
    resolved = [selection(s) for s in inputs]
    print(len(inputs), len({r[:2] for r in resolved}), len(set(resolved)))
assert all(selection(a) == selection(t) for a, t in aliases.items())
```

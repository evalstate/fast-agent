# Model availability check · 31 December 2026

**Eight routes were moved from Current to legacy after this check.** The counts
below describe the pre-cleanup snapshot. The cleanup left 109 Current rows
covering 100 distinct provider/wire pairs. Adding `groq.openai/gpt-oss-120b` and
`aliyun.qwen3.8-flash` as the new provider defaults brought Current to 111 rows
and 102 pairs. No existing aliases were retargeted.

None of the eight are on the direct Claude or xAI APIs. Grok 4.6 illustrates
why the provider matters: xAI still lists it; GitHub retired it from Copilot.

This is a dated check of the [catalog](../../src/fast_agent/llm/model_selection.py)
(117 Current rows, 108 distinct provider/wire pairs including two local models),
plus older profiles and aliases. I checked provider notices and read-only model
listings, including selected ID lookups. No inference requests. **Listed** does
not establish account access, tool support or successful generation. **Unlisted**
is not proof of retirement. I used published shutdowns over conflicting metadata.

### Where the 108 distinct Current routes stand

Each route appears once. Query variants such as X Search count together;
different providers (including subscription vs API) and pinned HF backends do not.

| Evidence | Routes | Breakdown |
|---|---:|---|
| Listed, no shutdown found | 84 | HF 19, Copilot 17, OpenAI API 10, Claude 7, Claude Vertex 4, Gemini API 6, Gemini Vertex 9, xAI 4, Z.ai 3, DeepSeek 2, Meta 2, Moonshot 1 |
| Listed with a future shutdown | 4 | OpenAI API: 4o, 4.1, 4.1 mini and 5.4 nano |
| Listed in client manifest only | 4 | Codex subscription |
| Past shutdown date | 8 | See below |
| Redirected or tier-restricted | 3 | Gemini API Argon and 3.5 Flash; Groq Qwen 3.6 |
| Pinned backend not listed | 1 | HF Qwen 3.8 27B on DeepInfra |
| Exact ID not independently verified | 2 | Grok Build Fast; Vertex 3.1 Flash Lite Preview |
| Local | 2 | Playback and passthrough |

The metadata checks used the official model-list endpoints for Anthropic,
OpenAI, Google, Groq, DeepSeek, Alibaba International, HF and OpenRouter.
Other routes use the linked provider documentation or client manifest.

<details>
<summary>Exact IDs for the 84 listed Current routes without a shutdown notice</summary>

Provider and wire ID are separate below. The HF suffix, where present, is the selected backend.

| Provider | Listed Current IDs |
|---|---|
| `anthropic` | `claude-fable-5-2`, `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`, `claude-opus-4-8`, `claude-opus-4-6` |
| `anthropic` | `claude-haiku-4-5` |
| `anthropic-vertex` | `claude-sonnet-5-6`, `claude-opus-5-6`, `claude-haiku-5-5`, `claude-fable-5-2` |
| `copilot` | `claude-fable-5.2`, `claude-opus-5.6`, `claude-sonnet-5.6`, `claude-opus-5.5`, `claude-sonnet-5.5`, `claude-haiku-5.5` |
| `copilot` | `gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-astra`, `gpt-6.1-sol`, `gpt-6.1-terra` |
| `copilot` | `gpt-6-luna`, `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`, `grok-4.7` |
| `deepseek` | `deepseek-flash`, `deepseek-v4-pro` |
| `google` | `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`, `gemini-3-flash-preview` |
| `google-vertex` | `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-carbon`, `gemini-helium`, `gemini-4-argon`, `gemini-3.8-flash` |
| `google-vertex` | `gemini-3.5-flash`, `gemini-3.1-pro-preview`, `gemini-3-flash-preview` |
| `hf` | `deepseek-ai/DeepSeek-V4.1-Flash-1214:fireworks-ai`, `deepseek-ai/DeepSeek-V4.1-Flash-1214:coreweave`, `zai-org/GLM-5.4:primeintellect`, `zai-org/GLM-5.4:modal`, `Amazon-FMR/Ergo:amazon-bedrock`, `tencent/Hy4:deepinfra` |
| `hf` | `tencent/Hy4.1-flash:deepinfra`, `reflection/Beam-1.0-501B-A23B:reflection`, `meta-models/Muse-Glimmer-30B:deepinfra`, `thinkingmachines/Inkling-2-Small:deepinfra`, `moonshotai/Kimi-K3.1-Pro:fireworks-ai`, `zai-org/GLM-5.3:deepinfra` |
| `hf` | `zai-org/GLM-5.3-Flash:deepinfra`, `moonshotai/Kimi-K2.6:deepinfra`, `Qwen/Qwen3.8-2.4T-A95B:fireworks-ai`, `Qwen/Qwen3.5-397B-A17B:deepinfra`, `Qwen/Qwen3.6-35B-A3B:deepinfra`, `openai/gpt-oss-120b:cerebras` |
| `hf` | `openai/gpt-oss-20b` |
| `metaai` | `muse-spark-1.3`, `muse-spark-1.1` |
| `moonshot` | `kimi-k3.1-pro` |
| `openai` | `gpt-6.3-astra` |
| `responses` | `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra` |
| `responses` | `gpt-5.6-luna`, `chat-latest`, `gpt-5.4-mini` |
| `xai` | `grok-4.7`, `grok-4.6`, `grok-4.5`, `grok-4.3` |
| `zai` | `glm-5.3`, `glm-5.3-flash`, `glm-5.2` |

</details>

## Routes moved out of Current

| Route in fast-agent | Published shutdown | Evidence / migration candidate |
|---|---|---|
| `google.gemini-3.1-flash-lite-preview` | May 25 | [Google confirms shutdown](https://aistudio.google.com/docs/changelog#05-25-2026); `gemini-3.1-flash-lite` is listed. The preview still returns metadata. |
| `groq.qwen/qwen3-32b` | Jul 17 | [Groq](https://console.groq.com/docs/deprecations); GET by ID returned 404. `qwen/qwen3.8-27b` is listed, but would need its own profile check. |
| `aliyun.qwen3-max`, `aliyun.qwen-turbo` | Oct 10 | [Alibaba Cloud](https://www.alibabacloud.com/help/en/model-studio/model-depreciation); Turbo notice is for Beijing and Singapore. Neither appeared on the international endpoint. These are the only two Current Aliyun rows. |
| `openai.gpt-4.1-nano` | Oct 23 | [OpenAI](https://developers.openai.com/api/docs/deprecations); absent from list, although GET by ID still returned 200. |
| `copilot.grok-4.6`, `copilot.gemini-4-argon` | Dec 14 | [GitHub retirement history](https://docs.github.com/en/copilot/reference/ai-models/supported-models#model-retirement-history); Grok 4.7 and Gemini 4 Carbon are listed on Copilot. |
| `metaai.muse-spark-1.3-contributor` | Dec 16 | [Meta confirms requests fail](https://dev.meta.ai/docs/pricing-rate-limits#contributor-mode). Standard 1.3 is a different tier. The 1.2 Contributor profile was also removed. |

**Not the same as a shutdown:**

- [Groq](https://console.groq.com/docs/deprecations) ended `qwen/qwen3.6-27b`
  for Free and Developer on Sep 14, excepting committed-spend enterprise
  customers. The probed ID still reports `active: true`.
- [Gemini API](https://aistudio.google.com/docs/changelog) routes `gemini-4-argon`
  to Carbon **at Carbon rates** for existing projects since Dec 15; new projects
  cannot use Argon. `gemini-3.5-flash` routes to 3.6 Flash. These redirects
  happen at Google, not in fast-agent. Do not apply them to Vertex.
- [HF's router](https://router.huggingface.co/v1/models) listed a live backend
  matching **19/20** distinct Current IDs including their pins. `qwen38-27b`
  pins `Qwen/Qwen3.8-27B:deepinfra`; the [model mapping](https://huggingface.co/api/models/Qwen/Qwen3.8-27B?expand=inferenceProviderMapping)
  and router did not include DeepInfra. The router listed 16 other providers.
  Do not silently change the backend.

## Claude and Grok

[Anthropic's lifecycle table](https://platform.claude.com/docs/en/about-claude/model-deprecations)
and the direct `/v1/models` listing agree after resolving dated IDs. The 27
Anthropic profile keys include duplicate spellings: 16 active keys (15 distinct
snapshots), one deprecated and ten retired.

| Direct Claude API | Catalog models |
|---|---|
| Active, all seven Current | Fable 5.2; Opus 5.6, 4.8, 4.6; Sonnet 5.6; Haiku 5.5, 4.5 |
| Also active | Fable 5, 5.1; Opus 5, 5.5, 4.7; Sonnet 5, 5.5, 4.6 |
| Deprecated but listed | `claude-opus-4-5` → `claude-opus-4-5-20251101`; retirement **Jan 22, 2027** |
| Retired in 2026, including dated and `latest` variants | Haiku 3.5 (Feb 19); Sonnet 4 and Opus 4 (Jun 15); Opus 4.1 (Aug 5); Sonnet 4.5 (Nov 30) |

Haiku 4.5 still resolves to `claude-haiku-4-5-20251001`. A “not sooner than”
date is not a shutdown. [Claude on Google Cloud](https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed)
also lists all four Current Claude Vertex IDs.

[xAI's model list](https://docs.grok.com/developers/models) and
[pricing](https://docs.grok.com/developers/pricing) list **`grok-4.3`,
`grok-4.5`, `grok-4.6` and `grok-4.7`**. All four also appear on
[OpenRouter](https://openrouter.ai/api/v1/models). [Grok 4.7 Fast](https://docs.grok.com/developers/grok-4-7)
is a paid Grok Build option, not a public API model. I did not verify the
OAuth-only `grok-4.7-build-fast` wire ID.

[GitHub Copilot](https://docs.github.com/en/copilot/reference/ai-models/supported-models)
lists the other 17 Current Copilot models. Outside Current, GitHub also retired
Opus 5, Opus 4.8 and GPT-5.6 Terra on Nov 16, and Fable 5 and Haiku 4.5 on
Dec 14. Some annual individual plans retain Opus 4.8 and Haiku 4.5.

## Other routes and upcoming dates

- **[OpenAI API](https://developers.openai.com/api/docs/deprecations).** The other
  Current Chat Completions and Responses IDs were listed. GPT-4o, 4o mini,
  4.1 and 4.1 mini are due to shut down **Jan 14, 2027**; GPT-5.1,
  GPT-5.3 Codex (`codex`) and GPT-5.4 nano **Apr 1, 2027**. These dates
  include the corresponding catalog snapshots. Prior shutdowns: `o1-preview`
  and `o1-mini` (2025), `gpt-5.3-chat-latest` (Aug 10), `o1`, `o3-mini`,
  `o4-mini` and 4.1 nano (Oct 23), GPT-5 base/mini/nano, `o3` and `o3-pro`
  (Dec 11). Bare `gpt-5.6` was unlisted and returned 404; no shutdown
  confirmed. Its Sol, Terra and Luna IDs were listed.
- **Codex subscription.** All four distinct Current IDs appear in the
  [client manifest](https://github.com/openai/codex/blob/main/codex-rs/models-manager/models.json).
  Older 5.3 Codex, 5.3 Codex Spark and 5.4 are absent. API shutdowns do not
  establish subscription availability.
- **[Gemini API](https://aistudio.google.com/docs/deprecations).** Carbon,
  Neon, Helium, Hydrogen, 3.8 Flash, 3.1 Pro Preview and 3 Flash Preview
  are listed. 3 Pro Preview (Mar 9) and 2.0 Flash (Jun 1) shut down.
  3.7 Flash and 2.5 Pro redirect to 3.8 Flash; 2.5 Flash to 3.5 Flash Lite.
  [Vertex](https://docs.cloud.google.com/gemini/platform/models/model-versions)
  separately lists Argon and 3.5 Flash through at least Oct 13 and May 19,
  2027 respectively. Its 2.5 Pro and Flash retired Oct 20, 2026.
  The [3.1 Pro](https://docs.cloud.google.com/gemini/platform/models/gemini/3-1-pro)
  and [3 Flash](https://docs.cloud.google.com/gemini/platform/models/gemini/3-flash)
  pages list the exact preview IDs. The [3.1 Flash Lite](https://docs.cloud.google.com/gemini/platform/models/gemini/3-1-flash-lite)
  page lists only the GA ID, not `gemini-3.1-flash-lite-preview` on Vertex.
- **Hugging Face.** 26/28 distinct alias targets matched live router entries.
  In addition to the missing Qwen pin, `cascade3` wasn't listed. Both Gemma 4
  models are listed. The older `moonshotai/kimi-k2`, `-thinking` and
  `-instruct-0905` profiles were unlisted on HF and Groq. Groq explicitly
  shut down `-instruct-0905` on Apr 15. Profile metadata alone isn't an offer.
- **[Meta](https://dev.meta.ai/docs/muse-spark)** lists standard Muse Spark
  1.1, 1.2 and 1.3. **[Alibaba](https://www.alibabacloud.com/help/en/model-studio/model-depreciation)**
  schedules `qwen-plus`, `qwen-max` and `qwen-long` for **Mar 1, 2027**.
  Only Plus and Max were listed on the international endpoint.
- **[DeepSeek](https://api-docs.deepseek.com/quick_start/pricing/)** lists
  `deepseek-flash` and `deepseek-v4-pro`. The old `deepseek-v4-flash` and
  `deepseek-v4-flash-vision-exp` names are documented redirects to V4.1 Flash
  1214. **[Moonshot](https://platform.kimi.ai/docs/models.md)** lists K3 and
  K3.1 Pro. **[Z.ai](https://docs.z.ai/guides/overview/pricing)** lists GLM
  5.2, 5.3 and 5.3 Flash.

This is not an access test for private deployments, Tencent Eval, region or
plan entitlements, or arbitrary compatible endpoints. Local playback and
passthrough need no hosted model. No replacement routes were selected automatically.

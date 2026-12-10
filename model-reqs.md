# Model Profile & Generic Reasoning Replay Requirements

## 1. Background & Empirical Evidence

During Harbor / OpenEnv evaluation of `Qwen/Qwen4-35B-A3B` (`reasoning_effort=high`) on Terminal-Bench 2.1 (89 tasks), serving a local model directory via `generic./tmp/Qwen4-35B-A3B?ptc={on,off}` caused a **20–32 pp regression** compared to running the same model via `hf.Qwen/Qwen4-35B-A3B-FP8?reasoning=high&ptc={on,off}` under identical timeout/step caps (`1h`, `100` steps):

| Mode | `bench-run` (`hf.Qwen/Qwen4-35B-A3B-FP8`, capped `1h / 100 steps`) | HF Jobs (`generic./tmp/Qwen4-35B-A3B`) | Delta |
|---|---:|---:|---:|
| `fast-agent-ptc` (`ptc=on`) | `73.9%` (`avg@5`) | `53.4%` (`47/88`) | `−20.5 pp` |
| `fast-agent` (`ptc=off`) | `69.3%` (`avg@5`) | `36.8%` (`32/87`) | `−32.5 pp` |

Two mechanisms explained ~85% of the regression:
1. **Buffered proxy + 150s `StreamIdleTimeoutError`** (fixed operationally via `?streaming_timeout=900` and `llm_retries=2`).
2. **Silent `ModelDatabase` miss on `/tmp/Qwen4-35B-A3B`**, which caused `fast-agent` to drop `reasoning_content` from assistant history on every subsequent turn and disabled `attach_media` vision.

### Trace Evidence of Multi-Turn Thinking Collapse

Comparing per-turn prompt/reasoning token trajectories across all 89 TB 2.1 tasks (`generic./tmp/Qwen4-35B-A3B` vs. `hf.Qwen/Qwen4-35B-A3B-FP8`):

- **Proof of history drop:** On turns with `reasoning_tokens >= 300`, `(prompt_tokens[i+1] - prompt_tokens[i]) < reasoning_tokens[i]` occurred on:
  - **68.3%** of PTC turns and **70.8%** of non-PTC turns with `generic./tmp/Qwen4-35B-A3B`
  - **0.0%** (`0/548` PTC, `0/539` non-PTC) with `hf.Qwen/Qwen4-35B-A3B-FP8`
- **Resulting thinking collapse via in-context imitation** (Qwen4 sees prior assistant turns rendered with empty `<think></think>` and stops thinking):
  - **PTC (`% turns with reasoning_tokens > 0`):**
    - `generic./tmp/Qwen4-35B-A3B`: turns `1–5`: **62.3%** → `6–20`: **25.9%** → `21–50`: **9.1%** → `51+`: **3.7%** (overall `17.8%`, median `reas/comp = 27.3%`)
    - `bench-run` (`ModelDatabase` matched): turns `1–5`: **71.8%** → `6–20`: **81.4%** → `21–50`: **85.1%** → `51+`: **90.4%** (overall `83.6%`, median `reas/comp = 62.1%`)
  - **Non-PTC (`% turns with reasoning_tokens > 0`):**
    - `generic./tmp/Qwen4-35B-A3B`: turns `1–5`: **72.0%** → `6–20`: **43.3%** → `21–50`: **15.0%** → `51+`: **6.4%** (overall `23.5%`, median `reas/comp = 28.8%`)
    - `bench-run`: `72.7% → 70.5% → 70.3% → 75.0%` (median `reas/comp = 62.9%`)
- **Downstream impact:** 10 regressed PTC tasks and 12 regressed non-PTC tasks (that solved in `<100` steps in `bench-run`) looped without thinking until hitting the 100-step cap; `chess-best-move` (PTC) and `code-from-image` (non-PTC) also failed because `attach_media` was disabled.

---

## 2. Exact Code Trace (`src/fast_agent/`)

### Why `generic./tmp/Qwen4-35B-A3B` missed `ModelDatabase`
1. `ModelFactory.resolve_model_spec("generic./tmp/Qwen4-35B-A3B?ptc=on")` (`src/fast_agent/llm/model_factory.py:1170-1255`) finds no overlay and sets `provider=Provider.GENERIC`, `model_name="/tmp/Qwen4-35B-A3B"`.
2. `resolve_base_model_params()` (`model_factory.py:1240-1243`) calls `ModelDatabase.normalize_model_name("/tmp/Qwen4-35B-A3B")` (`src/fast_agent/llm/model_database.py:1854-1930`), which returns `"/tmp/qwen4-35b-a3b"` — missing `ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]` (`HF_PROVIDER_QWEN4_35B`, `model_database.py:1405-1415, 1676`).
3. `FastAgentLLM._get_model_params()` (`src/fast_agent/llm/fastagent_llm.py:366-374`) returns `None` → `FastAgentLLM._get_model_reasoning()` (`fastagent_llm.py:376-378`) returns `None`.

### Why `reasoning_content` was captured then silently dropped
1. **Receive path (`src/fast_agent/llm/provider/openai/llm_openai.py`):**
   - `_extract_reasoning_text()` (`llm_openai.py:788-792, 1949-1974`) and `_handle_reasoning_delta()` (`llm_openai.py:632-662`) **unconditionally** capture `delta.reasoning_content` (and `message.model_extra["reasoning_content"]` on non-streaming fallback at `1238-1245`) into `reasoning_segments` even when `reasoning_mode is None`.
   - `_finalize_openai_completion()` / `_openai_response_channels()` (`llm_openai.py:1634-1661, 1728-1731`) store that text in `PromptMessageExtended.channels[REASONING]`.
   - Note: `_handle_reasoning_delta()` (`llm_openai.py:651-662`) also suppresses emitting `StreamChunk(is_reasoning=True)` when `reasoning_mode is None`.
2. **Replay path (`llm_openai.py:1988-2041`):**
   - `_convert_extended_messages_to_provider()` (`llm_openai.py:2016-2041`) calls `OpenAIConverter.convert_to_openai(msg)` (which ignores `channels[REASONING]`), looks up `reasoning_mode = self._get_model_reasoning(model)` (`2033`), and calls `_apply_reasoning_replay(openai_msgs, msg, reasoning_mode)` (`1988-2015`).
   - `_apply_reasoning_replay()` only writes `oai_msg["reasoning_content"] = reasoning_text` when `reasoning_mode == "reasoning_content"` (`1998-2002`). When `reasoning_mode is None`, it returns early (`2007-2008`), **silently stripping `channels[REASONING]`** on every subsequent turn.

### Current workarounds and why they are insufficient
- **Model overlays** (`.fast-agent/model-overlays/<name>.yaml`) already support `profile:` (`ModelOverlayManifest.profile`, `src/fast_agent/llm/model_overlays.py:345`, resolved via `_profile_model_params()` at `72-120` and applied in `LoadedModelOverlay.build_model_parameters()` at `493-524`), keeping `wire_model_name` independent of the `ModelDatabase` profile. However, overlays require writing a YAML file on disk and cannot be passed inline on a CLI `--model` spec or in automated harnesses (Harbor, OpenEnv, CI).
- **`--model-url`** (`src/fast_agent/cli/commands/go.py:728`, `src/fast_agent/llm/model_url_discovery.py:497-583`) does basename matching via `match_llamacpp_model_database_entry()` (`src/fast_agent/llm/llamacpp_discovery.py:505-546`) and chat-template inspection (`564-574`), but does not run for standard `generic.<model>` specs and cannot handle arbitrary LoRA / checkpoint / custom `--served-model-name` strings.
- **Query params:** `SUPPORTED_MODEL_QUERY_KEYS` (`src/fast_agent/llm/model_factory.py:99-142`) has no `profile` key; unknown keys raise `ModelConfigError` (`model_factory.py:459`).

---

## 3. Requirements

### Req 1: Inline Model Profile Selection (`?profile=<model_id>`)
Allow decoupling the wire model name from the `ModelDatabase` profile directly on the model string:

```text
generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&ptc=on&reasoning=high
generic.my-lora-ckpt-100?profile=qwen/qwen4-35b-a3b&streaming_timeout=900
```

- Add `profile` to `SUPPORTED_MODEL_QUERY_KEYS` in `src/fast_agent/llm/model_factory.py`.
- Resolve `profile` through the existing `_profile_model_params()` helper (`src/fast_agent/llm/model_overlays.py:72-120`) inside `ModelFactory.resolve_model_spec()` (`model_factory.py:1170-1255`), so the resolved model inherits `ModelParameters` (`reasoning`, `reasoning_effort_spec`, `context_window`, `max_output_tokens`, `structured_tool_policy`, multimodal/vision capabilities) while preserving `wire_model_name` verbatim for API requests.
- Fail fast with `ModelConfigError` if `profile` does not match a known `ModelDatabase` entry (same validation as `ModelOverlayManifest.profile` at `model_overlays.py:368-374`).
- If an overlay already specifies `profile:` and the model string also passes `?profile=...`, the explicit query parameter overrides the overlay's profile.

### Req 2: Preserve `reasoning_content` by Default on Unknown `Provider.GENERIC` / OpenAI-Compatible Models
When `reasoning_mode is None` (unknown model not in `ModelDatabase`) and an assistant turn already has `channels[REASONING]` populated from upstream `reasoning_content`:

- **Replay path (`_apply_reasoning_replay()` in `llm_openai.py:1988-2015`):** On `Provider.GENERIC` (or whenever `channels[REASONING]` was captured from `reasoning_content` and `reasoning_mode is None`), replay `oai_msg["reasoning_content"] = reasoning_text` by default instead of silently dropping it.
  - Keep explicit `ModelParameters.reasoning` values authoritative (`"gpt_oss"`, `"off"`, `"reasoning_content"`, etc.) so known models with different wire formats are unaffected.
  - Keep strict non-generic OpenAI endpoints safe (official OpenAI Chat Completions models are in `ModelDatabase` or use Responses API).
- **Stream display path (`_handle_reasoning_delta()` in `llm_openai.py:651-662`):** Emit `StreamChunk(is_reasoning=True)` when `delta.reasoning_content` arrives even if `reasoning_mode is None`, rather than suppressing reasoning stream events for unknown models.

### Req 3 (Optional / Nice-to-Have): Basename Fallback for Local Paths
- For `Provider.GENERIC` when `model_name` looks like a filesystem path (e.g. `/tmp/Qwen4-35B-A3B`) and no explicit `?profile=` is provided, consider reusing `match_llamacpp_model_database_entry()` (`llamacpp_discovery.py:505-546`) as a fallback before returning `None`.

---

## 4. Acceptance Criteria

1. `ModelFactory.resolve_model_spec("generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&ptc=on&reasoning=high")` resolves with:
   - `wire_model_name == "/tmp/Qwen4-35B-A3B"`
   - `model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]` (`reasoning == "reasoning_content"`)
   - `reasoning_effort == ReasoningEffortSetting(kind="effort", value="high")`
2. Unknown `?profile=nonexistent/model` raises `ModelConfigError` with a clear message.
3. For an unknown `generic.custom-thinking-model` (no `ModelDatabase` match, no `?profile=`), if turn 1 returns `delta.reasoning_content = "step 1"`, turn 2's outbound OpenAI Chat Completions payload includes `assistant["reasoning_content"] == "step 1"` and turn 1 emits `StreamChunk(is_reasoning=True)`.
4. Existing known models (`reasoning="gpt_oss"`, `"reasoning_content"`, `None` on official OpenAI endpoints) preserve exact current behavior.

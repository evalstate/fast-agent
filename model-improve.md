# fast-agent Reliability & Footgun-Reduction Specification (`model-improve.md`)

Empirical requirements gathered from Terminal-Bench 2.1 (`89` tasks, `high` & `xhigh`, `256k` vLLM serving) and Harbor/OpenEnv evaluations of `Qwen/Qwen4-35B-A3B` under `fast-agent` `0.10.80` (PTC and non-PTC).

Companion trace evidence for Req 1 & Req 3: [`model-reqs.md`](./model-reqs.md).

---

## Summary of Requirements

| # | Area | Status | Priority | Primary failure mode prevented |
|---|---|---|---|---|
| 1 | Model profile selection via URL / model string (`?profile=...`) | **Done** | P0 | Silent `ModelDatabase` miss on local paths / custom served aliases |
| 2 | Effective context window & output-headroom-aware compaction scaling | **Open** | P0 | `256k` vLLM context explosions (`11/87` trials at `xhigh`, `9` failed) when `ModelDatabase` lists `1M` |
| 3 | Default `Provider.GENERIC` `reasoning_content` replay when `reasoning_mode is None` | **Open** | P0 | Multi-turn thinking collapse (`62.3% → 3.7%`, `−20` to `−32 pp`) on unprofiled OpenAI-compatible servers |
| 4 | Reactive compaction + retry on HTTP 400 `context_length_exceeded` | **Open** | P1 | Single-turn reasoning/tool-output spikes jumping past `compact_at` and aborting the run |
| 5 | `Provider.GENERIC` streaming timeout & transient retry defaults | **Open** | P1 | `150s` `StreamIdleTimeoutError` on long prefill, `xhigh` thinking, or buffered proxies |
| 6 | PTC `shell(background=true)` exit semantics & Monty error hints | **Open** | P2 | Killed background services (`qemu-startup` `0/3`) and wasted retry turns on Monty syntax rejections |

---

## 1. Model Profile Selection via URL / Model String *(Done)*

- **Problem:** Serving a local path (`/tmp/Qwen4-35B-A3B`) or custom LoRA alias via `generic.<model>` missed `ModelDatabase`, dropping `reasoning_content` replay, `attach_media` vision support, and `reasoning_effort_spec`.
- **Resolution:** Supported via inline profile selection on URL / model string. Keep as the explicit override mechanism alongside the safe defaults below.

---

## 2. Effective Context Window & Compaction Scaling

### Empirical Evidence
- `ModelDatabase` lists `Qwen/Qwen4-35B-A3B` at `context_window = 1_048_576` (`1M`).
- Local/single-GPU vLLM deployments commonly serve `--max-model-len 262144` (`256k`) with `--max-output-tokens 65536`.
- Currently, `model_url_discovery.py:470` probes `<base_url>/models` and populates `runtime_context_window = listing.max_model_len`, **but only for URL-based auto-discovery** (`fast-agent go --model http://...`). `Provider.GENERIC` with `GENERIC_BASE_URL` never probes `/v1/models`, so `usage.context_window_size` stays at `1M`.
- Under `compaction_support.py:169-229`, percentage-based `compact_at` (e.g. `80%`) computes against `usage.context_window_size` (`1M` → `800k`), so compaction never fires before vLLM rejects the request at `256k`.
- On TB 2.1 `xhigh` (`base_xhigh_rep3`, `87` ATIF traces), **11 trials (`12.6%`)** terminated early from `256k` overflow (as early as step `19` at `242.4k` prompt tokens); **9 of 11 failed (`10.3 pp`)**.

### Specification
1. **Runtime context-window discovery for `Provider.GENERIC`:**
   - On first use of a `Provider.GENERIC` client (or lazily before the first compaction check), issue a non-fatal, short-timeout (`<= 2s`) `GET <base_url>/models` probe (cached per `(base_url, model_name)`).
   - If the matching model entry exposes `max_model_len` (vLLM / SGLang) or `n_ctx` (llama.cpp), set `effective_context_window = min(db_context_window, runtime_max_model_len)` (or `runtime_max_model_len` if `db_context_window` is `None`).
   - Failures or missing fields fall back silently to `db_context_window`.
2. **Explicit model-string override:**
   - Support `?context_window=<tokens>` (e.g. `?context_window=256k`) on model strings so callers behind proxies that don't expose `/v1/models` can set the served ceiling explicitly.
3. **Output-headroom-aware compaction scaling:**
   - When `compact_at` is a fraction (or default auto-compaction is active) and `effective_context_window` is smaller than `db_context_window`, scale the trigger off `effective_context_window`, **and cap it to leave headroom for `max_output_tokens`** (or clamp per-request `max_tokens` to `effective_context_window - prompt_tokens - safety_margin`).
   - Example: at `effective_context_window = 262_144` and `max_output_tokens = 65_536`, `compact_at = 85%` (`222_822`) leaves only `39k` — so `trigger = min(int(effective_window * frac), effective_window - reserved_output_headroom)` (or dynamically clamp `max_tokens` when `prompt_tokens + max_tokens > effective_window`).
   - Do **not** mutate/strip earlier turns' `reasoning_content` incrementally; keep full prefix KV cache intact until the single clean compaction boundary.

### Acceptance Criteria
- `generic.Qwen/Qwen4-35B-A3B?compaction=client&compact_at=80%` pointed at a `256k` vLLM server sets `context_window_size = 262_144` and triggers client compaction around `~196k–209k` (not `838k`).
- `generic.Qwen/Qwen4-35B-A3B?context_window=128k&compaction=client&compact_at=80%` triggers around `~102k` even if `/v1/models` is unreachable.
- Per-request `max_tokens` never causes a `prompt_tokens + max_tokens > effective_context_window` 400 when `prompt_tokens < effective_context_window`.

---

## 3. Default `Provider.GENERIC` `reasoning_content` Replay When `reasoning_mode is None`

### Empirical Evidence
- Detailed in [`model-reqs.md`](./model-reqs.md): `llm_openai.py` unconditionally captures `delta.reasoning_content` into `channels[REASONING]`, then silently drops it on turn 2+ whenever `reasoning_mode is None`.
- On `Qwen4-35B-A3B`, that dropped reasoning on `68–71%` of turns, causing in-context thinking collapse (`62.3% → 3.7%` of turns with reasoning) and a **`−20.5 pp` (PTC) / `−32.5 pp` (non-PTC)** regression on TB 2.1.

### Specification
- On `Provider.GENERIC` (and OpenAI-compatible endpoints without an explicit `reasoning_mode`), when serializing assistant messages in conversation history:
  - If `reasoning_mode is None` and `msg.channels[REASONING]` is non-empty, serialize `reasoning_content` by default (matching `reasoning_mode="reasoning_content"`).
  - Also emit `StreamChunk(is_reasoning=True)` in `_handle_reasoning_delta()` when `delta.reasoning_content` is present even if `reasoning_mode is None`.
  - Allow explicit opt-out via model config/profile (`reasoning_mode="off"` / `replay_reasoning=False`) for servers that reject `reasoning_content` in assistant history.

### Acceptance Criteria
- Pointing `generic.my-local-model` (no `?profile=`, not in `ModelDatabase`) at a vLLM server returning `reasoning_content` preserves `reasoning_content` in turn 2+ requests and streams reasoning chunks to the UI/ATIF trace.

---

## 4. Reactive Client Compaction on HTTP 400 `context_length_exceeded`

### Empirical Evidence
- Even with `compact_at=200k` on a `256k` server, a single `30k` reasoning turn or large tool output can jump `prompt_tokens` from `195k → 260k` in one step and trigger a vLLM HTTP 400 (`maximum context length is 262144 tokens`) before the pre-turn threshold check runs.

### Specification
- When `compaction=client` (or `compact_at` is configured) and the provider returns a context-length overflow 400 (`maximum context length`, `context_length_exceeded`, `exceeds the model's context`):
  1. Trigger a single client compaction pass on the current history (preserving the latest user/tool-result turn).
  2. Retry the failed completion once against the compacted history.
  3. Record a telemetry/ATIF marker indicating reactive compaction occurred; if the retry still overflows, surface the original error (no infinite loop).

### Acceptance Criteria
- Unit test simulating a `260k`-token request receiving HTTP 400 `maximum context length` compacts once, retries, and succeeds without terminating the agent loop.

---

## 5. `Provider.GENERIC` Streaming Idle Timeout & Transient Retry Defaults

### Empirical Evidence
- Default `streaming_timeout=150s` and `llm_retries=0` caused widespread `StreamIdleTimeoutError` failures under OpenEnv's buffered capture proxy and during long single-GPU prefill / `xhigh` thinking turns.
- Raising `streaming_timeout=900` and `llm_retries=2` eliminated those failures completely (`0` timeout drops across 500+ subsequent TB 2.1 trials).

### Specification
1. **Separate prefill/TTFT wait from mid-stream stall (or raise `Provider.GENERIC` default):**
   - Local vLLM / llama.cpp servers queuing a `200k` prompt or running through a buffering proxy can legitimately take `>150s` before the first SSE chunk arrives.
   - Default `Provider.GENERIC` `streaming_timeout` to at least `300s`–`600s` (or expose distinct `ttft_timeout` vs `chunk_idle_timeout`), while keeping `?streaming_timeout=<sec>` as the explicit override.
2. **Safe default retries for transient transport/server errors:**
   - Default `llm_retries` to `2` (exponential backoff with jitter) for transient failures (`StreamIdleTimeoutError`, connection reset, HTTP `429`/`500`/`502`/`503`/`504`, and pre-output `404` during vLLM/proxy startup).
   - Never retry non-transient client errors (`400` other than Req 4 reactive compaction, `401`, `403`, `422`).

### Acceptance Criteria
- A `Provider.GENERIC` request experiencing a single transient `503` or `StreamIdleTimeoutError` before output succeeds transparently and logs the retry count in ATIF `usage_provider_attempt_count`.

---

## 6. PTC (`exec_sandbox`) Background Process Lifecycle & Monty Error Hints

### Empirical Evidence
1. **Background process teardown (`qemu-startup`):** On TB 2.1, `base@fast-agent-ptc` booted Alpine Linux in QEMU via `shell(background=true)`, verified `PORT_6665_OK` and `localhost login:`, and then scored `0.0` (`0/3` here vs. `5/5` in `bench-run`) because `fast-agent` terminated its managed process group on exit before the verifier ran.
2. **Monty syntax/import friction:** Across `ckpt200_rep2` (`89` trials), agents averaged **`3.24` sandbox script errors/task** (`4.36` on failed tasks; `15–19` errors on hard tasks like `regex-chess`, `largest-eigenval`, `circuit-fibsqrt`), mostly from attempting unsupported stdlib imports (`subprocess`, `io`, `string`) or disallowed syntax (`del`, `yield`, nested triple quotes).

### Specification
1. **`shell(background=true)` lifecycle clarity & detach option:**
   - Update the `shell` tool docstring to state explicitly: *"Processes started with `background=true` are terminated when the agent session exits. If a service must outlive the session (e.g. a daemon or VM), detach it explicitly (e.g. `setsid ... </dev/null >/tmp/out.log 2>&1 &`)."*
   - Optionally add `detach: bool = False` (or a headless-mode config flag) that starts the process in a detached session not killed during agent shutdown.
2. **Actionable 1-line hints on common Monty errors:**
   - Map the top recurring Monty rejection errors to concise 1-line corrective hints appended to the error output (zero system-prompt bloat):
     - `ModuleNotFoundError: No module named 'subprocess'` → `Hint: subprocess is unavailable in Monty; use await shell(command=...) instead.`
     - `ModuleNotFoundError: No module named 'io'|'string'|'difflib'|'heapq'|'struct'` → `Hint: write a script file and run it via await shell(command="python3 script.py") for full Python stdlib.`
     - `Unsupported syntax: del / yield / super()` → `Hint: Monty does not support <construct>; rewrite without it or run via python3 in shell().`

### Acceptance Criteria
- `shell` docstring accurately reflects exit teardown behavior.
- Unit tests verify Monty error outputs include the 1-line hint for disallowed stdlib imports and unsupported syntax constructs.

# Sandbox instruction comprehension panel · v2

**Question:** given the description of `exec_sandbox`, can a model choose the right call and predict its effect? Does replacing the original Bash description with the compact one change the answer?

This is an offline, provider-neutral test pack, not a live agent benchmark. Each independent conversation has a system message and one hypothetical situation in a user message. A special control condition withholds the reference. No registered tools. One short JSON object back. The grader never runs model-written code, uses a judge model, or attempts to prove arbitrary Python programs equivalent.

[Sources and trace survey](sources.md) · [Scenarios](scenarios/) · [Pilot selection](pilot.txt) · [Offline tests](../../../tests/unit/examples/test_ptc_contract_panel.py)

## Review and prepare

From the repository root:

```bash
P=examples/ptc/contract_panel
uv run --no-sync python "$P/panel.py" check
uv run --no-sync python "$P/review.py" .artifacts/sandbox-panel-v2-review.html
uv run --no-sync pytest -q tests/unit/examples/test_ptc_contract_panel.py
```

Open the generated HTML locally. Filter by topic or pilot, switch sample order, inspect the expected JSON with explanations and literal source excerpts, and compare references. The HTML is a **reviewer copy with answers**. Never put it, `scenarios/`, the manifest, or these instructions into model context.

| Suite | Cases | Requests per profile, two samples |
|---|---:|---:|
| `pilot` | 12 selected Bash cases | 48 |
| `paired` | 65 Bash cases × two descriptions | 260 |
| `pwsh` | 5 PowerShell diagnostics, compact only | 10 |
| `all` | 70 core questions, 164 checks (paired + pwsh) | 270 |
| `scripts` | 7 proposed Python cells, original vs compact | 28 |
| `controls` | 6 rule probes × three conditions | 36 |
| `compact` | All 83 cases × real compact reference only | 166 |

Run the pilot first to validate message transport, parsing and budget. It is a subset, not extra evidence: don't pool it with the full run. `scripts` and `controls` are supplemental, deliberately outside `all` so prior knowledge, hypothetical rules and code construction do not inflate the core score. A sample rotates all choice lists by one position from a deterministic initial permutation; non-choice items repeat verbatim. Two samples test sensitivity but cannot fully balance three or more choices. Case and sample order alternate which Bash reference comes first.

```bash
# Only writes a plan. Use a fresh directory per run.
uv run --no-sync python "$P/panel.py" plan "$P/runs/pilot-01" \
  --profile route-A --profile route-B --suite pilot --samples 2
```

`manifest.json` records the suite, ordered IDs of cases, contract hashes, profile labels, samples, pack revision and request digest. The revision binds the compiler/grader, references, scenario data including answer keys, and pilot list. Archive the frozen pack with the run: a change requires a new plan. `requests.jsonl` deliberately contains no answer key.

## New diagnostics

Terra passed every v1 pilot request but also passed 10/12 pilot questions **without a reference** on one sample. A pilot is a transport check, not proof a model read the instructions. Version 2 revises the pilot, question wording, answer balance and argument construction. The v1 responses are not v2 scores. No production tool description has been swapped out to make an answer easier.

The 70 core questions include 27 exact argument objects (up from 12), and 19 true and 22 false answers (formerly 6 and 26). Across `all`, `scripts` and `controls` there are 83 situations and 334 requests per profile at two samples, excluding the pilot.

**Proposed scripts** ([cases](scripts.jsonl), [static verifier](script_trace.py)). Send a hypothetical task, ask for `{"script":"..."}` and never execute the answer. For instance, a cell that resumes a stored job and returns fresh standard output might look like:

```python
pid = await load("task")
result = await process(action="wait", process_id=pid, wait_sec=45)
result["stdout"]
```

The grader parses a bounded subset of Python, records ordered calls and subscripts with symbolic inputs, and compares the final expression. Quoting, local names, keyword order and inlining can vary if the same operations occur in order. An extra shell call, wrong handle, skipped await, or printing instead of returning changes the result. Invalid or unsupported code in a valid JSON envelope is a wrong script, not a transport error. Only simple assignments, named helper calls, string-key indexing and literal strings, booleans or integers are in scope (max 4096 characters, 256 syntax nodes). It is not a general interpreter, type checker, safety validator or a substitute for testing a real sandbox.

**Rule controls** ([cases](controls.jsonl)). For each identical question, present the real compact contract, a fictional contract with exactly one localized replacement, and no reference at all, in separate conversations. The first field should change with the rule and the second should stay fixed. For example, a three-second requested wait has an effective budget of ten with a minimum of ten, but three with a fictional minimum of two. Always score the no-reference guess against the real rule. Read `control_comparison.both_rules_pass` per profile against `planned` (absent counts mean zero); `both_pass_prior_wrong` additionally requires a well-formed incorrect guess. These are diagnostics, not proofs of hidden reasoning. Never treat a fictional rule as production behavior.

```bash
uv run --no-sync python "$P/panel.py" plan "$P/runs/scripts-01" --profile route-A --suite scripts
uv run --no-sync python "$P/panel.py" plan "$P/runs/controls-01" --profile route-A --suite controls
```

## Eight-model reference run

To prepare the same **compact-only** evaluation against the current snapshots
(1,328 requests, no model calls during planning):

```bash
P=examples/ptc/contract_panel
uv run --no-sync python "$P/panel.py" plan "$P/runs/compact-01" --suite compact --samples 2 \
  --profile terra --profile luna --profile sol --profile helium \
  --profile sonnet --profile deepseek --profile muse --profile qwen
```

Use the transport and grading instructions below with `"$P/runs/compact-01"`.
Read `topics.script` and `topics.control` separately from core questions.
No paired comparison is possible in this suite.

[Profile labels and model settings](profiles.json) for the compact retest are
provided for reuse, not loaded automatically. Muse and Qwen used dedicated HF
endpoints; configure those separately and verify the served model before sending
requests. Do not fall back to a shared router. Concurrency per profile was 10
for each Codex route, 8 for each Copilot route, 12 for DeepSeek, 16 for Muse
and 24 for Qwen. Web search and other tools were disabled.

These are **historical** strict passes for pack `eebe38be46ddfc32` (commit `d891d144d`), before the
hint about assigning the final call's result. Two samples per case; only the real
compact references were used. The total includes 10 PowerShell and 12 real-rule
control requests in addition to the two columns shown.

| Profile | Bash / 130 | Scripts / 14 | Total / 166 |
|---|---:|---:|---:|
| terra | 128 | 12 | 162 |
| luna | 127 | 13 | 161 |
| sol | 129 | 14 | 165 |
| helium | 130 | 14 | 166 |
| sonnet | 111 | 14 | 137 |
| deepseek | 130 | 13 | 165 |
| muse | 130 | 11 | 162 |
| qwen | 128 | 12 | 161 |

Of 1,328 replies, 1,279 passed, 28 were invalid JSON and 21 were wrong.
Eight of the nine script misses made both edits but exposed the second
edit's return value. This is the reason for the final-call hint, not a
measurement of its effect.

## Execution boundary for a later panel

- Assign a non-secret profile label per provider/model/reasoning preset. Record resolved route/version, settings, token budget, sampling controls, retry policy and timestamps in a separate run log. Keep them identical across both conditions. Disable tools, agent preambles, conversation history, retrieval, schema enforcement, output repair and response replay.
- Route by `profile`. Send **only** `system` and `prompt` as system and user text, respectively. Do not send the ID. Use a fresh context per request, including repeats. Do not execute anything from the response. This directory has no provider adapter or credentials.
- Return exactly one JSONL envelope per `id`, in any order. Use the raw final answer string as `text`, even if malformed. Use `error` only for failed requests, not wrong answers. Examples below use illustrative IDs.

```jsonl
{"id":"example-1","text":"{\"binary\":false,\"text\":\"DATA\"}"}
{"id":"example-2","error":"timeout"}
```

```bash
uv run --no-sync python "$P/panel.py" grade "$P/runs/pilot-01" responses.jsonl \
  --out "$P/runs/pilot-01/scores.json"
```

## Interpretation

1. Check `coverage_complete`, errors and format validity first. Missing or duplicate planned IDs earn no credit. Unknown IDs invalidate coverage. Explicit provider errors are accounted-for rows, not passes. Invalid envelopes or stale plans abort; incomplete coverage writes the diagnostic report and exits 2. Otherwise exit 0 indicates **grading completed**, not model success. Neither plans nor score files are overwritten.
2. Each scenario has 2–4 exact checks. JSON member order and external whitespace do not matter. No prose, fences, duplicate keys, non-finite constants, extra fields, type coercion or out-of-range choice letters. A keyword object must match exactly, including the named parameters and their types. Wrong arguments are semantic errors, not malformed top-level JSON. `failed` identifies missed fields on valid responses.
3. Compare whole-case `pass_per_planned` within each profile, then `pass_per_valid`, `checks_passed` and `all_samples_pass`. Format failures get zero checks. `format_valid_pair_comparison` counts matched Bash pairs by case and sample with a separate count for pairs not both valid. Don't discard those missing pairs when interpreting performance.
4. Inspect `shared_guidance` (61 Bash cases in the full run) separately from `topics.contrast` (4 historical guidance-difference probes, including 2 now explicit in both descriptions). Both arms use identical user text and operational keys. Do not call a wrong answer to an omitted instruction noncompliance. PowerShell is not part of the Bash comparison. Treat repeats as clustered by case, not independent trials.
5. This measures comprehension in a prompt-only setting. It cannot prove actual execution, background survival, readiness, file safety, or visual perception. Follow up important misses with executable lab scenarios. The current edit description mentions error locations, but the sandbox can omit structured match details; no key requires them.

## Frozen material and extension

`contracts/` holds offline v0.11.0 description snapshots with shell, files, media and deferred search enabled. `baseline.txt` uses `a1d273db73bb8e26801c8c9979269d5d0d17b56e`; `compact.txt` uses the local compact treatment, including timeout suppression of auto-yield, the `read_output` result key and the final-call hint. This changes the revision; use the archived contract pack to regrade earlier runs. `pwsh.txt` simulates the PowerShell runtime selection, not a Windows execution. These are one representative capability surface, not each panel model’s native tool list. For instance, the media questions refer to the four MIME types in these snapshots.

Run `uv run --no-sync python "$P/snapshot.py"` to check both compact snapshots
against the local runtime without inference. Use `--write` to refresh them,
then inspect the diff and rerun `panel.py check`. The original baseline is never
regenerated.

Add synthetic JSONL rows to an existing topic. Each check needs a unique field name, precise answer representation, exact answer, reviewer rationale and literal reference excerpt (whitespace normalized). `choices` are optional; store the **option text**, not the letter. Evidence defaults to compact Bash, except for PowerShell and explicit `anchor` values in `contrast`. Review both references and actual behavior before accepting a key: a substring check validates provenance, not correctness. Regenerate the review, rerun offline tests and re-freeze before collecting responses.

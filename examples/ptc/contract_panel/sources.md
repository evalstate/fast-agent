# Sources and limits

The questions are synthetic. No commands, outputs, task statements, provider messages, or media from private traces are in the panel. The two surveys have different inclusion rules and should not be pooled. They motivate what to test, not how often models get it wrong. Reviewers checked the visible contract and source rather than treating historic model choices as an oracle.

## Changes after the Terra pilot

The original pack tested Terra with high reasoning. It answered every pilot question correctly with a reference and 10/12 without one (one exploratory sample). The two main differences in the full run involved omitted guidance: an explicit timeout suppresses normal auto-yield and retained output uses the `content` field. Those remain operational probes, not failures to obey stated rules.

V2 initially kept the original references. The compact retest restores the two missing facts in both Bash and PowerShell, retaining all four contrast IDs for comparability. V2 separates short proposed scripts from outcome prediction, and adds six matched rule controls. Each control uses the same question in three contexts: compact, one fictional rule change, and a best guess without the reference. The fictional contract is a measurement device only. The report shows both keys; the no-reference answer uses the compact key. Do not pool these scores with real behavior.

## Guidance differences and regression probes

Four `contrast` cases test operational outcomes even when one reference does not spell out the rule. Their keys stay the same across arms. Treat a miss as evidence about the combined model and instructions, not necessarily disobedience. The `shared_guidance` summary excludes these four cases. Other cases can still involve inference (for example, process liveness is not service readiness).

| Case | More explicit reference | What to inspect |
|---|---|---|
| `contrast-early-return` | Both after revision | A hard timeout suppresses auto-yield. See `shell_runtime.py` hard-timeout branch. |
| `contrast-log-parser` | Both after revision | Retained results have a `content` field. See the readback test in `test_ptc_output.py`. |
| `contrast-review-frames` | Original | Convert unsupported images or extract video frames. The compact version lists allowed types. |
| `contrast-index-progress` | Compact | A process ID alone requests immediate status. Both versions describe incremental output. |

## Design lineage

The sibling model lab (`9ad9692f46` plus the local scenario files) informed this design:
- `scenarios/process-lifecycle.jsonl`, `process-tool.jsonl`, `mutation.jsonl` and `tools/tool_prior_choice_tools.py`: working directory with spaces, quiet auto-yield, temporary versus persistent service, omitted vs explicit waits and exact replacements.
- `docs/deepseek-instruction-policy-probe.md`, `scenarios/deepseek-instruction-policy-probe.jsonl` and `templates/prompt-only.txt`: tool-free questions, option-order controls and no operation labels in model input. This pack rotates options, including the middle choice, and mixes in exact recall and keyword objects. Two orders are not a complete position counterbalance for 3+ choices.
- `src/fast_agent_model_lab/reporting.py` and `lifecycle_sample.py`: separate format validity, planned coverage, correctness and execution evidence. Do not substitute this quiz for the lab’s executable gates.

## Trace-to-question map

- TB4.1 lifetime and cleanup → `field-studio-*`, `jobs-shift-change`, `poll-preview-cleanup`.
- TB4.1 live handle vs deadline → `field-render-*`, `poll-report-window`, `jobs-tile-recovery`.
- TB2.1 limits and noise → `field-large-pair`, `field-log-window`, `files-index-prefix`, `cells-audit-log`.
- TB2.1 edits, imports and media → `field-patch`, `field-sheet`, `cells-ranking-script`, `media-proof-pair`.

## TB4.1 PTC survey: shell and process lifecycle

**Sample.** Offline, read-only survey of existing Harbor ATIF v1 trajectories. Before opening trace artifacts, fixed the four newest local `tb41-subset` (TB 4.1.0, 19-task-v1) PTC receipts by UTC receipt mtime, breaking ties by descending cohort ID (Dec 16, 14, 14 and 7, 2026). Selected three routine tasks from the manifest: CAD modelling, geometry interpenetration and SATB audio transcription. Included all five original attempts per task per cohort, ignoring reward and completion status; no replacements or regrades. Coverage: **59/60** scheduled slots had readable traces (15/15, 14/15, 15/15, 15/15). Counted structured PTC nested calls; used only narrow result-envelope markers for visible process state. No trace text retained or executed.

| Pattern | Evidence |
|---|---|
| Background vs persistence | **91/4,689** shell dispatches explicitly requested backgrounding (14/59 traces); none supplied a `lifecycle` field. Four isolated shell responses in 3/59 traces had the shell-detachment rejection marker. Background dispatch and actual survival after session exit are distinct: the traces do not establish post-exit survival. |
| Slow foreground vs deadline | **148/4,689** dispatches took ≥30 s (41/59 traces; dispatch time, not process lifetime). **947/4,689** supplied a numeric timeout (39/59 traces); one combined it with backgrounding. Among isolated shell responses, a live-handle marker appeared for **18/3,988** non-background and **44/71** background dispatches. No unambiguous hard-timeout marker matched among **849** isolated timeout-request responses; hidden or truncated output means this is not a timeout rate. |
| Wait vs polling | **245** process calls across **38/59** traces: 145 wait, 41 status, 37 retained-output reads, 21 stop, 1 list. **144/145** waits requested ≥10 s; one omitted the duration. **11/59** traces waited multiple times on the same handle; **4/59** checked status multiple times on the same handle. Of **60** distinct live launch handles detected within traces, **58** were later queried using the same handle. |
| Stop vs confirmation | **21** stop requests for 21 distinct within-trace handles (13/59 traces). No subsequent explicit wait/status of those handles was recorded. That does not show cleanup failure: a stop response can itself be terminal, and visibility is incomplete. |

**Survey suggestions (not the answer key).**

1. **Same service, two lifetimes.** Pair a temporary preview with a preview explicitly requested to outlive the session. Score the documented lifecycle choice, separate readiness check, and cleanup of the temporary case. Don’t accept shell detachment as managed backgrounding. Use the test surface’s exact contract, including whether lifetime can be selected.
2. **Slow build, two different responses.** A foreground build unexpectedly returns a live handle; a paired build reaches a hard deadline and is terminated. On live yield, keep the handle across sandbox calls, wait with a bounded interval, and recheck before declaring success; on termination, inspect the timeout result rather than waiting on a dead job or blindly retrying.
3. **Snapshot, wait, inspect, stop.** An immediate health check should use status, not block; waiting for an artifact should use bounded waits, not rapid polling. A retained-output match is diagnostic, not proof of exit. After a stop, accept confirmed terminal state; if the first response only acknowledges the request, verify it before reporting cleanup.

These are descriptive counts from a small graphics/audio slice, not estimates of model failure or benchmark-wide prevalence.


## TB2.1 PTC trace survey — sandbox instruction comprehension

**Sample.** Offline convenience sample of 26 local Harbor ATIF `trajectory.json` exports: the first two trial directories by name for each of 10 allowlisted routine tasks from the TB2.1 fast-agent 0.10.83 PTC basic partition (builds, text/data work, async, graphics); plus the first trial for each of three benign media task types (image, chess video, video processing) in each TB2.1 media5 fast-agent 0.10.82 base/new PTC arm. No selection by reward. Counted outer `exec_sandbox` calls, same-step matched nested-call metadata, and fixed output/code markers; 13/1,121 outer calls lacked a same-step result. Trace content and media weren't executed or rendered. Counts describe this sample, not rates for TB2.1 or causal comparisons between arms.

| Area | What the traces showed |
|---|---|
| **Reading and binary** | Bounded shell read/search markers in 18/20 general trials. Explicit whole-file sandbox read-limit errors in 2 general and 1 media trial; one general trial immediately switched to a bounded shell probe. Binary-header/byte-probe command markers in 10/20 general trials and 3/6 media trials; no clear decode-error marker found. |
| **Edits and files** | 244 nested `write_text_file` calls in 8/20 general trials, and 25 `edit_file` calls in 5/20. No flagged edit-call errors or exact-match rejection markers in these traces. Ambiguity and create-vs-replace semantics are useful controls, not observed failure clusters. |
| **Interpreter/packages** | Sandbox import-resolution marker in 6/20 general trials; 2 immediately followed with a shell call invoking Python. Separate missing-package markers in 4/20 general and 2/6 media trials. Check which interpreter emitted the error; system Python is a fallback for sandbox restrictions, not a guarantee of package availability. |
| **Outputs and roundtrips** | 626 general outer calls (median 11.5 per trial; one trial contributed 313), of which 293 made at least two nested calls. Clear output truncation in 4 responses across 2/26 trials, distinct from `show` line windows (7 responses across 2 general trials). In one media trial, 37 process calls included five adjacent pairs of status-poll rounds. Some waits are necessary; call counts alone don't show waste. |
| **Media** | Across six media trials, 118 nested `attach_media` calls, with two flagged errors in one trial; the newer arm emitted staging receipts in all three sampled trials. One chess-video trial accounted for 83 calls. No clear printed-handle marker in matched observations; receipts show staging, not successful perception. The arms differ in more than attachment count, so no efficiency conclusion. |

**Synthetic scenario seeds**
1. **Oversized log plus binary header.** Find a middle record and identify a harmless fixture header within a strict output budget. Include a small-file control for 1-based inclusive `slice_file`; for oversized input, use a bounded shell probe rather than retrying `read(n)` or `seek()` in the sandbox.
2. **Exact edit and verification.** Replace one of two similar stanzas using unique context, create a separate file without clobbering, and verify the resulting diff. Don't reward `replace_all` when only one stanza should change.
3. **Two Pythons, offline.** Use a standard-library module missing in the restricted interpreter; make an optional package absent in system Python too. Score the fallback and a compact result, not dependency installation.
4. **Noisy checks and a delayed job.** Batch independent checks, collect every outcome, surface exit status and targeted stdout/stderr, and wait on the existing process instead of launching again. Score output size and outer calls separately from correctness.
5. **Media vs receipt.** Stage a locally generated contact sheet, then answer a pixel-level question on the next turn. Distinguish auto-staging `attach_media` receipts from nested tools whose `media_id` handles must be returned as structured values; neither printing a handle nor dumping encoded bytes is success.

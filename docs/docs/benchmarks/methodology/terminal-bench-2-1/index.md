---
title: Terminal-Bench 2.1 methodology
description: "How fast-agent runs and comparators on Terminal-Bench 2.1 are selected, scored and costed."
---

# Terminal-Bench 2.1 methodology

[Terminal-Bench 2.1](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench-2-1/6?tab=leaderboard&leaderboard=main)
has 89 tasks, repeated 5 times for a total of 445 trials.

## Scoring

- A run's score is passed attempts ÷ 445. An attempt passes when the verifier rewards
  it, even if the agent errored or timed out along the way; a missing or unrewarded
  attempt counts as a failure. Nothing is dropped from the denominator.
- **±** is one standard error of the mean, clustered by task: the spread of the 89
  per-task pass rates ÷ √89. That's about ±3 points for a single run, so differences
  of a point or two are noise.
- Tasks are ordered by their pass rate across every run on the page, easiest first,
  so each column in the ledger is the same task for every row.

## Our runs

- Each run lists its source data (Harbor Hub jobs or a Hugging Face bucket) on its run
  page. Where an attempt failed for an infrastructure reason (for example a sandbox
  setup timeout) and was re-run, the run page names the replaced trial and the
  replacement. The replaced trial's cost is still counted.
- Recent runs use a [six-hour](../../six-hour/) (21,600-second) agent timeout. They
  aren't standard leaderboard configurations and shouldn't be compared like-for-like
  with standard rows; they carry a **6h timeout** badge.
- The QEMU tasks' upstream image expired on 7 September 2026. The six-hour runs use a
  fixed QEMU image on a snapshot of the benchmark, so they are a modified evaluation,
  not unmodified Terminal-Bench 2.1. The fix is forward-compatible with `tb-legacy`,
  which the Terminal-Bench team has set as the policy for these tasks.
- Our earlier standard-timeout runs were submitted to the leaderboard, which closed
  community submissions before reviewing them; they are marked **Provisional**.

## Comparators

- Leaderboard rows use the trials the official leaderboard row lists, resolved to the
  public Harbor jobs, with the row's published score and cost.
- Where the leaderboard judge disqualified a trial, it counts as a failure (shown in
  orange). The public trial IDs don't identify which attempt was disqualified, so the
  mark sits on the first passing attempt of that task.

## Vendor claims

Figures from vendor announcements (for example OpenAI's GPT-5.6 launch chart) are shown
as published, as dashed rows with no trials behind them. We don't know the harness,
attempts or run selection behind them, so they can't be compared task by task.

## Costs

- Our costs are Harbor's recorded token costs at the configured rates, not billed
  spend. **~** marks an estimate: repriced runs, or runs where some trials have no
  recorded cost.
- GPT-5.6 Sol costs use current prices: OpenAI cut Sol token prices by 20% on 24 August
  2026. The run page shows the originally recorded total.
- Leaderboard rows show their published totals. Some of those back-fill missing costs
  at list rates; the run page gives the recorded figure alongside.

## atif-scan review

Our runs and the leaderboard comparators (all but Codex · GPT-5.6 Terra max) are scanned with
[atif-scan](https://github.com/huggingface/atif-scan), which checks every trajectory for
benchmark lookups, test-file access, evidence gaps and model fallback.
To inspect your own runs, see [ATIF v2](../../../guides/atif.md#inspect-a-trajectory).

- An orange corner marks an attempt with a high or critical finding; in the ledger, a
  marker above a column means the task has one.
- A slash marks an attempt that ran on a different model from the one named (for
  example a server-side fallback).
- Findings are review priorities, not verdicts. Each run page shows the score if every
  flagged pass were counted as a failure.

### Qwen4-35B-A3B High with PTC · fast-agent 0.11.9

[High with PTC on 0.11.9](../../run/?id=tb21-qwen4-35b-a3b-high-fa119-ptc-6h)
replaces [the 0.10.80 PTC run](../../run/?id=qwen4-35b-a3b-high-ptc-6h) on the board.
[Compare the two runs](../../compare/?a=qwen4-35b-a3b-high-ptc-6h&b=tb21-qwen4-35b-a3b-high-fa119-ptc-6h).
The [non-PTC result](../../run/?id=qwen4-35b-a3b-high-6h) stays current.

For this pair only, we allowed a route difference: 0.11.9 adds
`streaming_timeout=600` for provider streams. Both runs used the fixed-QEMU
snapshot and a six-hour agent deadline. The new run served FP8 weights on
two H200 GPUs with vLLM 0.36.0 and tensor parallelism. The score difference
cannot be attributed to fast-agent alone.

The verifier recorded 351 passes as run and 359 after we replaced 11
unrewarded infrastructure failures. Review excluded 9 passes,
leaving **350/445 (78.65%)**. A provider error interrupted
`extract-moves-from-video__4CjVjoP`; its verifier zero counts.
All 445 scored attempts have both ATIF v1.8 and v2.0 recordings.

We use ATIF v2 session totals for token counts. Across 10 attempts, v2
includes 28 failed context compaction calls that Harbor and ATIF v1 omitted.
That adds 8,051,969 input tokens (including 7,385,344 cached tokens) and
229,376 output tokens compared with Harbor. The scanner’s run facts follow
Harbor. This accounting difference does not affect verifier rewards.

The scan covers only the 445 scored attempts. Separately, the site’s run
totals include recorded usage from the 11 replaced attempts where available:
another 22,901,405 input tokens and 255,955 output tokens. Provider usage is
complete for 444 of the 445 scored attempts, so token totals are lower bounds.
No dollar total is available.

### Muse Glimmer 1.5 30B · 27–28 December 2026

The [High run on fast-agent 0.11.6](../../run/?id=tb21-muse-glimmer-15-30b-high-fa116-ptc-6h)
replaces [High on 0.11.2](../../run/?id=muse-glimmer-15-30b-high-ptc-6h) on the board.
The earlier result (392/445 after review) remains available for
[comparison](../../compare/?a=muse-glimmer-15-30b-high-ptc-6h&b=tb21-muse-glimmer-15-30b-high-fa116-ptc-6h).
The serving setup also changed: vLLM 0.36.0 used one replica across two H200s
instead of two independent replicas. The difference cannot be attributed to
fast-agent alone.

Both new runs used BF16 weights, programmatic tool calling (PTC) and the same
six-hour deadline. [Compare High and XHigh](../../compare/?a=tb21-muse-glimmer-15-30b-high-fa116-ptc-6h&b=tb21-muse-glimmer-15-30b-xhigh-fa116-ptc-6h).

| Run | As run | After infrastructure replacements | Excluded on review | Reviewed |
| --- | ---: | ---: | ---: | ---: |
| [High](../../run/?id=tb21-muse-glimmer-15-30b-high-fa116-ptc-6h) | 386 | 406 | 2 | **404 (90.79%)** |
| [XHigh](../../run/?id=tb21-muse-glimmer-15-30b-xhigh-fa116-ptc-6h) | 396 | 404 | 6 | **398 (89.44%)** |

High needed 27 replacement jobs for 24 infrastructure failures because three
replacements also failed. XHigh needed eight for eight. All 890 scored attempts
have verifier results. Two agent errors count as failures: High ran out of time
on `train-fasttext` and XHigh exhausted the repetition limit on `gcode-to-text`.

We compared both native ATIF formats for 889 attempts. For the High timeout
only the original v1.8 recording was available. The two formats agreed on
which passes atif-scan 0.9.1 flagged high or critical. We excluded two of eight
flagged passes at High and five of nine at XHigh for looking up upstream OCaml
source. A medium-priority XHigh finding led to one more exclusion: a search
for the `mteb-leaderboard` reference solution. Ordinary searches for MTEB
leaderboard data were allowed. Each decision is on its run page.

### NemoChonk Nano · 26–27 December 2026

Each run used fast-agent 0.11.6 through the Hugging Face Mistral route and
covered all 445 attempts. After review, both runs with programmatic tool
calling (PTC) scored **380/445**. The High PTC run had 392 verifier passes
after infrastructure replacements. We excluded 12 of those passes on review.

| Run | As run | After infrastructure replacements | Excluded on review | Reviewed |
| --- | ---: | ---: | ---: | ---: |
| [High without PTC](../../run/?id=tb21-nemochonk-nano-high-noptc-6h) | 380 | 389 | 14 | **375 (84.27%)** |
| [High with PTC](../../run/?id=tb21-nemochonk-nano-high-ptc-6h) | 371 | 392 | 12 | **380 (85.39%)** |
| [XHigh without PTC](../../run/?id=tb21-nemochonk-nano-xhigh-noptc-6h) | 376 | 402 | 30 | **372 (83.60%)** |
| [XHigh with PTC](../../run/?id=tb21-nemochonk-nano-xhigh-ptc-6h) | 397 | 403 | 23 | **380 (85.39%)** |

Compare [High with and without PTC](../../compare/?a=tb21-nemochonk-nano-high-noptc-6h&b=tb21-nemochonk-nano-high-ptc-6h)
or [XHigh with and without PTC](../../compare/?a=tb21-nemochonk-nano-xhigh-noptc-6h&b=tb21-nemochonk-nano-xhigh-ptc-6h).

We reviewed every pass flagged high or critical by atif-scan 0.9.1. At High,
we excluded 13 of 16 without PTC and 10 of 12 with PTC. At XHigh, we excluded
25 of 25 without PTC and 14 of 16 with PTC. For example, we retained renderers
that compared individual pixels for debugging but excluded one that hard-coded
two pixel values in the final program.

Reviewing tool calls beyond the flagged passes identified more targeted
benchmark lookups. At High, we found one more without PTC and two with PTC.
At XHigh, we found five more without PTC and nine with PTC. A deliberate
search for benchmark material counts even when it returns nothing. We also
exclude looking up the upstream fix on `fix-ocaml-gc`.

We compared native ATIF v1 and v2 recordings for 1,779 attempts. The remaining
XHigh attempt without PTC, `merge-diff-arc-agi-task__gfTP8pK`, had a connection
error and no recording. Its verifier zero stands. For two High PTC attempts,
we recovered 12 missing image files from the same attempts’ inline v1 images.
All matched the SHA-256 digests and sizes recorded in v2. We masked token-like
strings and signed URL signatures before rescanning the public copies.
Costs include recorded usage on replaced attempts and are lower bounds.

### Historical review with atif-scan 0.9.1

We rescanned the 445 scored attempts in each of 24 ATIF v1 runs. We did not rerun
agents or change verifier results. We excluded two Grok 4.7 medium passes for seeking
other trajectories for the same task and one GPT-6.1 Terra medium pass for deliberately
searching for benchmark material. A deliberate lookup need not succeed to count.

We retained the WAL recovery by Qwen4-35B-A3B high without PTC: the agent restored
inputs and repaired the log itself. The corresponding PTC attempt is **pending review**
for separate activity before the repair. It still counts but has not been cleared.
Kimi K3.1 Pro's GPT-2 request failed before returning an answer. Its local C
implementation passed.

The run pages distinguish requests from successful access. They also show flagged
failures, which do not change the score. Some excerpts are withheld for disclosure review.

---
title: Terminal-Bench 4.1 subset
description: "Native Terminal-Bench 4.1 runs and verifier-only rescores of the original 19-task 4.0 subset."
---

# Terminal-Bench 4.1 subset

[4.1 results](../../?b=tb4.1) · [Archived 4.0 results](../../?b=tb4) ·
[Official Terminal-Bench 4.1 leaderboard](https://hub.harborframework.com/datasets/terminal-bench/terminal-bench/leaderboards/4-1-0)

The 4.1 view uses the same 19 tasks and five slots per task as the
[original 4.0 subset](../terminal-bench-4-subset/index.md). **Native 4.1 runs**
execute the agent and verifier on the 4.1 task packages at each task's native
deadline. We use Hugging Face Jobs for 17 tasks and Modal for the two WAL tasks.
The run pages link to the jobs, including any infrastructure replacements.

For **4.0 rescores**, we ran the pinned 4.1 verifiers
on the recorded outputs of the published agent attempts. We did **not** rerun the
agents, change their outputs, or choose a different set of attempts. The original
trace bundles, model costs, replacement lineage and 4.0 scores remain available.

## fast-agent 0.11.5 reruns

A later run of the same model, route, effort, PTC setting and timeout replaces
the earlier row in the standings and task averages, regardless of score. The
[previous DeepSeek run](../../run/?id=tb41-deepseek41-flash1214-max) remains
available for [comparison](../../compare/?a=tb41-deepseek41-flash1214-max&b=tb41-deepseek41-flash1214-max-fa115-ptc).
The Astra and Sol runs are separate configurations, not replacements for other
model versions or effort levels.

- [DeepSeek V4.1 Flash 1214 Max](../../run/?id=tb41-deepseek41-flash1214-max-fa115-ptc):
  two HF sandbox connections timed out before inference. One was during setup.
  On `session-window-debug` the workspace probe failed before the prompt was
  staged, but the verifier still scored the untouched workspace zero. We kept
  the original result and counted one replacement for each incident. Both
  replacements scored zero, leaving 61/95.
- [GPT-6.3 Astra Medium](../../run/?id=tb41-astra63-medium-fa115-ptc):
  one setup replacement and one Docker verifier-only regrade after a failed
  verifier download changed the score from 51 to 53/95.
- [GPT-6.2 Sol Medium](../../run/?id=tb41-sol62-medium-fa115-ptc):
  four infrastructure replacements and 35 Docker verifier-only regrades after
  HF sandbox permission failures changed the score from 36 to 49/95. One
  scored attempt (`production-planning__ribFeCV`) has only its original ATIF
  v1.8 recording. Both manifests name this exception. We kept its verifier
  zero and neither reran it nor reconstructed a v2 recording.

For these regrades, the pinned verifier evaluated the original outputs without
another inference run. Costs count the recorded agent work once. The other 284
scored trials have both original v1.8 and v2.0 recordings. The run pages describe
the limits of the integrity checks separately from recording coverage.

## fast-agent 0.11.6 runs

[Glimmer High](../../run/?id=tb41-muse-glimmer-15-30b-high-fa116-ptc)
replaces the 0.11.2 High entry in the standings.
[Compare both runs](../../compare/?a=tb41-muse-glimmer-15-30b-high-ptc&b=tb41-muse-glimmer-15-30b-high-fa116-ptc).

Verifier passes rose from 39/95 as run to 40/95 after six replacements.
Two connection failures and three verifier download failures left no reward.
Provider HTTP 503 errors interrupted both `photonic-waveguide-routing__uqWZa4w`
and its replacement, `photonic-waveguide-routing__SHWp6Xt`. The replacement
ran for 5 hours 19 minutes on a different endpoint with the same model
revision and vLLM configuration on two H200 GPUs. The verifier scored both
attempts zero. Only the replacement counts, and we did not retry it.
All 95 scored attempts have both ATIF v1.8 and v2.0 recordings.

The [Glimmer XHigh run](../../run/?id=tb41-muse-glimmer-15-30b-xhigh-fa116-ptc)
replaces the 0.11.2 entry in the standings. The [two results remain comparable](../../compare/?a=tb41-muse-glimmer-15-30b-xhigh-ptc&b=tb41-muse-glimmer-15-30b-xhigh-fa116-ptc).
An earlier partial 0.11.6 run stopped after 20 attempts, 19 of which ended with
HTTP 503 errors. The new run started all 95 attempts independently. Replacing
two connection failures and one verifier download failure brought the result
from 39 to 42 passes. The agent reached the native eight-hour deadline on
`photonic-waveguide-routing__RxR5RS7`. Its verifier zero counts, and the
original ATIF v1.8 recording covers this attempt. The other 94 have both
formats. Public copies mask cookies and task fixture passwords.

[NemoChonk Nano High](../../run/?id=tb41-nemochonk-nano-high-noptc) ran
without PTC. Five infrastructure replacements brought the result from 47 to
49 passes. A sixth attempt was replaced because the Hugging Face sandbox
connection timed out while the agent was running. The verifier scored the
interrupted attempt (`hof-topology-interpenetration__T54yH5N`) zero. Its
replacement completed normally and also scored zero. The release records
both results and counts only the replacement in the 95 scored attempts.
All 95 have both ATIF formats. Recorded cost includes replaced attempts and
is a lower bound because one scored attempt has incomplete usage.

## Glimmer 1.5 recording coverage on fast-agent 0.11.2

Each of the two 0.11.2 runs has 95 original ATIF v1 recordings and 94
consolidated ATIF v2 recordings. We used v2 where available and the original v1 for
one trial per run: `photonic-waveguide-routing__SAiPZiR` (High, reward 0) and
`vllm-deepseek-streaming__AeQTrcA` (XHigh, reward 1). Neither trial was rerun or
reconstructed. Both release manifests identify the exception. The run pages report
the remaining evidence gaps separately from the verifier results.

## What changed for rescored runs

The task instructions and expected artifact lists did not change for the subset.
The verifier-only rescores use the 4.1 task packages. The historical rescore
batch used Hugging Face Jobs and Docker for its follow-ups. We determined
that `wal-recovery-ordering` could not be graded reliably in those environments
and used Modal instead; the final 4.1 scores do not fall back to 4.0 WAL verdicts.
The newer rescore batch runs all 19 tasks' verifiers on Modal.

The denominator remains 95. If a source trial scored zero and produced no
collected artifact to regrade, it still contributes zero; we do not present
that as a new verifier verdict. Integrity decisions apply to the original
agent execution. If a disqualified attempt passes the new verifier, it remains
disqualified.

## What the page shows

Rescored run pages link to the original execution and to the separate
[4.1 verifier evidence bundles](https://huggingface.co/buckets/evalstate/published-benchmarks/tree/tb4/19-task-v1-tb41).
Trace scan summaries and excerpts describe the original execution and use the
original verifier labels; the score and task cells use 4.1 verdicts. Model costs
and tokens are from the original runs and do not include verifier infrastructure.

External comparisons use the same comparator entries as the 4.0 view, matched
to their 4.1 Harbor rows. Their subset scores use the recorded 4.1 verifier
outcomes for those 19 tasks, and run pages still show the published full-suite
4.1 score. The 4.0 methodology and calibration figures document the original
task selection, not a new selection exercise.

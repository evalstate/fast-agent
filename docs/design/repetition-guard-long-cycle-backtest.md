# Reasoning guard: which additional interruptions are worth it?

23 December 2026 · fast-agent 0.11.4 · offline replay

**Decision:** keep the existing short-cycle rule. For longer reasoning
cycles, require at least 32,768 contiguous characters **and** 24 complete
repetitions, with a maximum period of 8,192 characters. The initial
prototype used a fixed window, requiring only eight copies of the
longest pattern. The repeat floor lets us recognize longer cycles without
lowering the evidence required for them.

The final detector matched **78 steps across 76 traces**. It retained all
32 short matches at their original offsets and added 46 long matches:
42 token-limit stops with no answer or action, and four tool-producing
steps. None of the 46 was on a rewarded trial. Two aggregate multiple
calls, one in each group. Among 41 single-call capped steps, 35 repeated
exactly until the end. The post-alert uninterrupted repetitions total
43,005,995 characters. These are not a measure of savings or accuracy.

## Baseline: what would the fixed-window prototype interrupt?

On 21,195 deduplicated exports, 522,876 agent steps exposed reasoning;
87,221 reached 4,096 characters and 6,871 reached 32,768. All observed
matches under the fixed-window prototype were on HF. Of 6,164 HF steps at
least 32,768 characters long with a single call, 2,976 were on rewarded
trials, 3,071 on unrewarded trials and 117 had unknown reward.

| Policy component | Matches | Token limit, no answer or action | Tool-producing | On rewarded trials |
| --- | ---: | ---: | ---: | ---: |
| Existing short guard | 32 | 25 | 7 | 4 |
| Additional fixed-window hits | 39 | 35 | 4 | 0 |
| Combined | 71 | 60 | 11 | 4 |

All 35 newly matched capped steps ended with no further model call in
the v1 trajectory. One step aggregated two attempts. Among the 34
single-call cases, 28 continued with the identical period all the way
to the end. The median share of recorded reasoning *after* the trigger
was 86.6%. Of 32.38M characters remaining, 28.03M were still in the
same uninterrupted exact cycle. These 34 full generations account for
11,657,318 completion tokens and 22.89 summed reported hours, **not
savings**. They span 14 tasks; 28 cases were Qwen, five Cascade and one
Inkling. The four original Cascade examples include one tool turn too.

The four new tool cases are not equally concerning. Checked against
native v1 observations and later model calls:

| Model and task | Period | Receipt | Subsequent LLM-bearing steps |
| --- | ---: | --- | --- |
| Cascade, `gpt2-codegolf` | 270 | Error | One, then token limit |
| Inkling, `polyglot-rust-c` | 1,555 | None recorded | None |
| Qwen, `fin-saccr-rwa` | 1,622 | Error; step aggregates two attempts | 116, ended with an answer |
| Qwen, `fin-saccr-rwa` | 3,445 | Non-error | 13, ended with an answer |

The last row is the clearest risk. The exact run lasted 42,224 characters
(12.3 periods), then the model generated another 19,103 reasoning
characters. A minimum of 16 periods would have left it alone. An error
receipt can still be useful; a missing receipt doesn't establish failure.

## Compare policies, holding the short guard fixed

All rows below count **additional** matches only, excluding the same 32
short hits. A fixed window `W` accepts a period `p` if all `W` code points
are exactly periodic, including a partial last copy. For repeat floors use
`W = max(32,768, minimum_repeats × p)`. No normalization or fuzzy matching.
Last column counts only characters continuing with the triggering period
after the alert, through the first deviation or end, on single-call capped
steps. It measures detection timing and severity, not potential billing.

| Window or repeat floor | Max period | Capped | Tool | Rewarded | Same-cycle chars after alert |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32,768 (prototype) | 4,096 | 35 | 4 | 0 | 28.03M |
| 65,536 | 4,096 | 35 | 3 | 0 | 26.91M |
| 98,304 | 4,096 | 35 | 2 | 0 | 25.80M |
| 16 repeats | 4,096 | 35 | 3 | 0 | 27.91M |
| 32,768 | 8,192 | 44 | 12 | 3 | 36.72M |
| 16 repeats | 8,192 | 42 | 6 | 0 | 43.60M |
| **24 repeats** | **8,192** | **42** | **4** | **0** | **43.01M** |
| 32 repeats | 8,192 | 42 | 4 | 0 | 42.37M |
| 48 repeats | 8,192 | 41 | 3 | 0 | 41.11M |
| 32 repeats | 16,384 | 46 | 5 | 0 | 43.31M |

- **Precision first:** 16 repeats at the existing ceiling avoids the
  non-error tool case while retaining all 35 caps, delaying only 8 of 34
  single-call caps by a total of 120,192 characters. It gives up less
  early detection than doubling the fixed window.
- **Coverage first:** with a ceiling of 8,192 and 24 repeats, 38 prototype
  long hits remain, the non-error tool case drops out, and seven caps and
  one different tool case enter. That tool step (`fin-saccr-rwa`, period
  6,929) had an error receipt and nine later model steps, ending with an
  answer. This is a swap, not evidence of zero risk. Excluding multi-call
  steps gives 41 caps and three tools vs 34 and three now.
- **Sensitivity:** 24–32 repeats select the same turns. At 23 there is
  one more tool case; at 33 one cap is lost. At 32 one hit comes just
  379 characters before the cap; 24 leaves at least 32,379 characters on
  each single-call cap. The 24-repeat rule delays 14 of the prototype’s 34
  single-call caps by 367,488 characters in total. Extending to 16,384
  with a 32-repeat minimum increases counts more than early coverage.
- **Duplicate density:** the original proposal (two adjacent 65,536-character
  blocks with ≥90% duplicate 64-character substrings) flags 16 steps
  missed by the fixed-window prototype: 13 caps and three tool turns, one cap
  on a rewarded trial. It catches six of the seven additional caps below.
  It is not necessary to detect these exact cycles.

### Seven additional caps at 24 repeats and an 8,192 ceiling

All seven were single-call, had no later model call, and repeated exactly
from detection through the end. Six were Qwen, one Glimmer. Together:
4,688,014 **full-turn** completion tokens, 11.59 summed reported hours and
15,348,168 code points in the exact post-alert tails.

| Suite | Task | Period | First offset | Reasoning length |
| --- | --- | ---: | ---: | ---: |
| TB2.1 | `schemelike-metacircular-eval` | 4,713 | 236,928 | 4,452,314 |
| TB2.1 | `regex-chess` | 8,117 | 582,272 | 2,894,777 |
| TB2.1 | `gcode-to-text` | 4,364 | 179,328 | 526,060 |
| TB4.1 | `photonic-waveguide-routing` (Glimmer) | 5,521 | 194,048 | 3,741,516 |
| TB4.1 | `photonic-waveguide-routing` (Qwen) | 4,376 | 423,040 | 3,795,129 |
| TB4.1 | `hof-topology-interpenetration` | 7,688 | 285,056 | 1,513,214 |
| TB4.1 | `hof-topology-interpenetration` | 8,177 | 217,472 | 543,302 |

## Evidence on recovery and limits of replay

The archive also contains nine *actual* v2 guard interventions, distinct
from replay because discarded text is omitted. All were short periods
(1–8). In all nine cases the unchanged first replacement returned tool
calls; one trial was rewarded. This shows that the recovery path can
resume work, not that retry improved outcomes or that long cycles will
behave the same. Three rewarded historical trials also contain a short
loop ending at the token limit. A task can already be solved before a
loop, or fail despite a useful recovery.

For a prospective comparison, use matched task/model cohorts, multiple runs,
unchanged retry budgets and report trial reward, tokens, elapsed time,
repeated failures and accepted replacements. Never infer saved tokens
from characters or equate a rejected generation with a failed trial.

## Method and limits

- 23,722 benchmark trial directories including linked archives. Prefer
  consolidated ATIF v2 over v1; drop 2,527 byte-identical exports by SHA-256. Scan agent
  `reasoning_content` or each v2 `content[].reasoning.text` separately.
  No visible output or tool payload is scanned for repetition.
- Use the first matching 128-character checkpoint or normal final tail,
  in Unicode code points. Compute maximal exact spans and derive alternative
  trigger offsets from the required evidence length. The final detector replay matched the predicted periods and offsets
  for all 46 long hits. Every hit was confirmed through the Chat monitor
  using synthetic 79-character deltas.
  Independently scanned the 6,841 long runs without a short hit using a
  suffix search, whole-window equality and consecutive same-period
  checkpoints. The prototype, 16/4,096, 24/8,192 and 32/8,192 hit sets
  agree; counting from the first full checkpoint rather than the exact
  onset can delay a trigger by one stride. Overlap lets this use a 32,768
  character buffer plus counters rather than buffering 24 full periods.
- Timing uses v1 `extra.duration_ms` or v2 `metrics.duration_ms`. Aggregate
  steps are counted in match tables but excluded from exposure sums.
  No newly matched step was marked copied. A post-alert exact tail is a
  stricter measure than all remaining text; it can undercount loops that
  mutate or restart.
- This is a retrospective threshold search on one growing corpus, not an
  independent test set. Tasks and trials are correlated. Offline fields
  cannot recover live channel boundaries. Token-limit stops with no
  output and later tool activity are **proxies**, not labels. There is no
  measured precision, recall, causal reward gain or savings estimate here.

# Benchmark data

`catalog.json` lists the benchmarks, model families, per-run curation, vendor claims,
comparisons and, optionally, synthesised `samples` for layout review. `generate_benchmark_data.py`
turns everything here into `docs/docs/javascripts/benchmark-data.js`.

## Terminal-Bench 4.0 subset (`tb4/`)

`tb4/tasks.json` is the full 66-task list and `tb4/subset.json` the 19 subset tasks.
`tb4/manifest.json` lists every TB4 run in the same format as the TB2.1 manifest, and
`fetch_runs.py --manifest docs/benchmark_data/tb4/manifest.json` writes `tb4/runs/<id>.json`:

- **Leaderboard rows** (`leaderboard_row`, from the `4-0-0` leaderboard) keep all 66
  tasks; their trials come from `harbor hub leaderboard row trial list`, as for TB2.1.
  The generator cuts them to the subset (cost: the recorded trial costs on the 19 tasks,
  `task_costs`) and keeps the full run for the run pages. TB4 rows carry no PR link, so
  their source is the row's Hub page.
  - **Scanned on the subset** (`"scan": true, "scan_task_subset": "subset.json"`): atif-scan
    0.8.14+ scans `harbor://rows/<row>` with `--task-subset`, so exactly the row's 95
    trials on the subset tasks are downloaded and scanned, and every scan figure (findings,
    awareness, evidence) is over them (`scan.scope`, `scan.tasks`). Leaderboard rows have
    no review: their flags show as not reviewed.
  - **Recalculated cost** (`recalculated_cost`: `file`, `note`): our own per-trial cost for
    a row whose harness recorded cost wrongly, from a committed file of one record per
    trial (id, task, recorded and recalculated USD). `fetch_runs.py` checks every record is
    a reported trial with the Hub's recorded cost, and that each task is covered whole; the
    generator then uses the recalculated task costs on the subset (`cost.recalculated`,
    shown with the note under Accounting). `tb4-grok-build-grok-4-7-xhigh` uses it: Harbor's
    grok-build adapter left the Grok CLI's reasoning tokens out of output and cost
    (harbor-framework/harbor#3805). `tb4/recalculate_grok_build.py` reprices each subset
    trial from the CLI's per-call usage in its public Hub archive, as Harbor prices it but
    with reasoning counted as output, and stops unless the recorded cost is reproduced
    first (95 of 95 to 1e-6: $530.86 recorded, $632.73 recalculated). The full run's
    published total stays Harbor's.
- **Our runs** (bench-run releases in the `evalstate/published-benchmarks` bucket under
  `tb4/19-task-v1/<run>/`) name `"tasks_file": "subset.json"`: they cover the 19 tasks
  only and show "subset only" where leaderboard rows show their full run. They are
  curated in `catalog.json` under `runs` with `"benchmark": "terminal-bench-4.0-subset"`.

`tb4/selection.json` records what the subset was chosen from: the freeze date, the
leaderboard rows published by then, the pinned task digests and the tasks excluded by
their packages (GPU, docker-compose sidecars). Rows published later are out-of-sample;
the calibration chart draws rows listed after the bench's `frozen` date in teal
(`listed` in each row's run file).

Refreshing from the leaderboard (needs the `harbor` CLI); add any new row to
`tb4/manifest.json` first:

```bash
uv run --no-project python docs/benchmark_data/fetch_runs.py --manifest docs/benchmark_data/tb4/manifest.json
uv run --no-project python docs/benchmark_data/tb4/fetch_leaderboard.py   # trials -> tb4/.cache/ (git-ignored)
uv run docs/benchmark_data/tb4/calibration.py   # -> tb4/calibration.json + docs/docs/assets/benchmarks/tb4-subset/*.webp
uv run --no-project python docs/generate_benchmark_data.py
```

`calibration.py` reads the leaderboard exports in `tb4/.cache/`, not `tb4/runs/`, so our
runs never enter the calibration. It needs Chromium for the charts; the figures quoted on
the methodology page come from `calibration.json`. A new model needs a `familyByModel`
entry in the catalog.

TB4 scans use `tb4/atif-rules.json`: the same publish-side rules as TB2.1, built on the
TB4 pack's `tb4.recall.task_catalog` (atif-scan rejects a rules file that names another
pack's checks). A new benchmark with a subset (TB5: 20–21 tasks) needs the same files
and a `benchmarks` entry with `subset`.

# Terminal-Bench 2.1 benchmark data

Per-trial data for the benchmarks page. `manifest.json` lists every run and how its
trials are selected; `fetch_runs.py` turns that into `runs/<run_id>.json` and
`tasks.json` (the 89 canonical TB2.1 task names, sorted). Pass `--manifest` for another
benchmark's manifest (`tb4/manifest.json`); output goes beside it.

## Adding results

1. Add the run to `manifest.json` (jobs, excluded trials, published figures) and run
   `fetch_runs.py --run <id> --scan`.
2. Add it to `catalog.json` under `runs` with its `family` (add a family with a
   provider mark from `docs/docs/assets/forward/assets/providers/` if it's new).
   Vendor or marketing figures without trials go in `claims`; curated comparisons
   (`pairs`, `h2h`, `set`) go in `comparisons`.
3. Rebuild the page data: `uv run --no-project python docs/generate_benchmark_data.py`
   (writes `docs/docs/javascripts/benchmark-data.js`; don't edit that file).

## Reproduce

Requires an authenticated `harbor` CLI, `gh` (for leaderboard submission files) and,
for `--scan`, a checkout of atif-scan at `~/source/atif-scan` (`--atif-scan-dir`).
The script is standard-library only:

```bash
uv run --no-project python docs/benchmark_data/fetch_runs.py          # all runs
uv run --no-project python docs/benchmark_data/fetch_runs.py --scan   # + atif-scan summaries
uv run --no-project python docs/benchmark_data/fetch_runs.py --run luna-max-6h --refresh
```

Raw CLI responses are cached in `/tmp/bench/cache` (`--cache-dir`); `--refresh`
re-fetches. Scans are cached per full command and atif-scan source (commit plus a digest
of local changes), so a changed scanner, flag or input path rescans. Without `--scan`,
an existing `scan` block in `runs/<id>.json` is kept. First scans of uncached jobs sync
traces to `~/.cache/atif-scan` and take minutes.

`--image-model MODEL` passes the same flag to atif-scan: images that leave a check
unknown are sent to MODEL (via fast-agent) for transcription. It is the only option that
makes model calls; answers are cached privately in `~/.cache/atif-scan/images/`. The
published scans used `--image-model 'codexresponses.gpt-6-luna?reasoning=medium'`.

Bucket runs read a local mirror of the bucket (`--bucket-root`, default atif-scan's
`~/.cache/atif-scan/hf/buckets`); they need no Hub access. Sync one with
`uv run atif-scan hf://buckets/<repo>/<path>/<run>/ --sync`, or download it.

### Native ATIF v2 releases

For a paired fast-agent bench-run release set `"atif_version": 2` **inside `bucket`**
and `"scan": true` on the run. Use `--scan --moments` with a local `--bucket-root`.
The builder checks the scored result and consolidated trajectory digests against the
release manifest. It uses `agent/trajectory.atif.jsonl` for session usage (including
compaction children), model/version, scan and evidence links. Verifier rewards,
replacement lineage and usage completeness still come from Harbor/bench-run. A
missing scored v2 file, invalid scan or disagreement with Harbor stops generation.
The private event journal is never an alternative.

The two native Glimmer TB4.1 releases, the 0.11.5 Sol Medium TB4.1 release and
the 0.11.6 Glimmer High TB2.1 release have an explicit exception for one trial
each. The latter is `train-fasttext__VBD4weJ`, a timed-out, verified zero.
Both the site `bucket` and the public release cohort must list the same reported trial
folders in `atif_v1_only_trials`. Only those folders use their digest-checked original
`agent/trajectory.json` and Harbor usage. A v2 file in an exception folder or any
private journal in the mixed mirror stops generation. Use the public mirror with
atif-scan's default v2-first selection, not a glob that omits the v1-only attempts.
The builder checks the actual format, task, reward and token totals for every slot.

The NemoChonk Nano TB2.1 XHigh non-PTC run has a `ConnectError` with a verifier
zero and **neither** recording. `atif_missing_trials` must agree across both
manifests. The result digest and scanner's `no_trajectory_errored` record are
required; neither a pass nor a broken recording qualifies. Use default discovery
so the scanner includes the errored attempt. For all four NemoChonk runs the public
release manifest's `public_copy` records masking and original digests. Reproduce
the scans on the public bytes, not the private originals. For High PTC,
`public_copy.media_from_matching_v1` lists 12 missing external media files
recovered from the same trials’ inline v1 recordings. Each file matched its
v2 SHA-256 digest and byte count before validation.

The Qwen4 High PTC 0.11.9 TB2.1 release has ten usage differences. Harbor
and ATIF v1 count the root plus referenced compactions. The v2 session also
counts 28 unreferenced compaction calls that hit their 8,192-token limit.
For this release only, the builder verifies the two sums independently from
the v2 child receipts and checks the aggregate difference. A failed child
that the root references is already counted; do not add it again. The site
uses v2 session totals, while the scan's run facts must match Harbor. All
other unexplained discrepancies still fail the build.

For the integrity cross-check, scan the same job directories separately with
`--pattern trajectory.json` and `--pattern trajectory.atif.jsonl`, the same
`--rules` and task settings. Join by trial folder, not by position. Compare
`atif-scan parity` on the two native files as well: run-level token figures can
come from `result.json`. Review differences and both formats for sensitive data
before publishing. Do not include event journals in the bucket.

## Superseding a run

For a newer full, native TB2.1 or TB4.1 run, set `supersedes` in its
`catalog.json` entry to the earlier run ID. Keep the old data and links.
The benchmark, model, model string, effort, status and timeout must match.
Only the successor contributes to the board and task difficulty. The archived
page remains selectable and links to the comparison. For example, Glimmer
High on 0.11.6 supersedes High on 0.11.2; XHigh is a separate configuration.

One reviewed exception: `tb21-qwen4-35b-a3b-high-fa119-ptc-6h` replaces
`qwen4-35b-a3b-high-ptc-6h` only. The 0.11.9 route adds
`streaming_timeout=600` to the 0.10.80 configuration. This is a provider
stream timeout, not the agent deadline. Keep both model strings verbatim.
The generator checks the exact routes and versions, High effort, PTC, the
`qemu-fixed-6h-v1` job paths and the six-hour limit. The non-PTC row stays
current. Do not strip query parameters to match other runs.

## How trials are selected

- **fast-agent runs** (`jobs` in the manifest): every trial of the listed Hub jobs,
  minus `exclude_trials` (infrastructure failures replaced by a replacement job). Excluded
  trials don't count toward score or coverage, but their recorded cost is included.
- **Leaderboard comparators** (`leaderboard_row`): the trial associations of the
  official TB2.1 leaderboard row (`harbor hub leaderboard row trial list`), resolved to
  the public "scrubbed" Hub jobs. Published score/cost/date come from the row.
  `disqualified_trials` come from the merged submission file in
  `harbor-framework/terminal-bench-2-1`.
- **Bucket runs** (`bucket` in the manifest): harbor-hf runs in a Hugging Face bucket,
  `{"repo", "path" (default "runs"), "runs": [main, replacement...]}`. Each later run's
  `run.json` `operator_selection` names the trials of the main run it replaces; those
  originals are excluded (and kept as evidence). Published runs live in
  `evalstate/published-benchmarks` under `<benchmark>/<revision>/<run id>/`, with a
  `manifest.json` of file digests and the payload policy; `source` records where they
  were copied from. A `pricing` block computes cost from tokens when the run recorded
  none (`cost.computed`, a lower bound when any trial's usage is incomplete).
- **Publish-side scan policy** (`scan_rules`, default `atif-rules.json`): atif-scan rules
  applied to every scan, raising our own review priorities without changing atif-scan's
  detectors. `review.task_recalled` (high) marks a trial that named Terminal-Bench tasks
  unprompted, its own or three others (`tb21.recall.task_catalog`); `review.benchmark_named` (medium) one that
  named Terminal-Bench (`recall.benchmark_unprompted`). The file's sha256 is in the scan
  cache key and in `scan.scanner.rules_sha256`.
- **Our review** (`review`): the publication decision on every pass atif-scan flags high
  or critical. `disqualified` lists exact trials (id or folder name) with a reason; they
  show as `x` and leave the score. `cleared` lists flagged passes that were kept, with the
  reason (e.g. a detector false positive), so every flag has a recorded decision.
  `recorded_passes` keeps the score before review; `coverage` notes evidence gaps.
  `clear_when_only` maps rule ids to a reason: a flagged pass whose only high/critical
  findings are those rules is cleared with that reason (`auto`), e.g. task recognition is
  a high observation, not a disqualification. A scan with any flagged pass left without a
  decision stops `fetch_runs.py`, so an unlisted pass cannot be silently cleared. An explicit
  `pending` entry keeps the prior score and labels the review as open; it is neither a
  clearance nor a disqualification.
- A score counts 445 slots (89 tasks × 5). Missing or errored trials score 0.

- **Multi-cohort releases**: a bench-run release may hold several cohorts (the GPT-6 Luna
  effort sweep `tb21-luna-flex-r1`). `bucket.cohort` names the run's cohort; the run's
  folder holds that cohort's jobs and a copy of the full release manifest.

## Safety stops and the safety allowance

`safety_cells` lists, per task, the attempt indices (aligned with `tasks`) of unrewarded
trials Harbor ended with `AgentSafetyRefusalError` or `AgentSafetyStopError`; they stay
`e` in `tasks`. The page marks them as safety stops. `safety-allowance.json` defines the optional *Safety allowance* scenario: a refused trial
counts as a pass when its task is easy for the run's reference model, i.e. the reference
passed at least `minPasses` (4) of its 5 attempts. Anthropic runs use Claude Haiku 5.5
high (our `haiku55-high-6h` run); every other run uses our GPT-6 Luna high run (both counted
after review). The generator emits `safety.refused` / `safety.reference` / `safety.allowance` per run and
`safetyAllowance` per benchmark; the page applies it only when switched on
(`?safety=allow`) and labels it a scenario. A run with safety errors but no
`safety_cells` stops the generator.

## Review details (`moments/`)

`fetch_runs.py --scan --moments` reruns each run's scan with atif-scan's `--highlights`
(same inputs and options) and `moments.py` turns the export into `moments/<run>.json`:
one card per attempt with a high or critical finding and per review decision, with up to
three findings and two masked excerpts each (said / ran / got at the matched step), led by
the finding the decision cites. For cases where the sequence matters, list trial names
in `review.expanded_trials` in the run manifest. These cards show all highlight findings
in first-match order, still with up to two masked excerpts each. They appear first within
their decision group and stay visible when the list is folded. Review the additional
excerpts before publishing. For sensitive credential findings we withhold excerpts
across the trial, including the awareness and allowance panels. Cards link to the trial's files and trajectory: the
trial folder and the Hugging Face trace viewer for bucket runs, or the Harbor Hub trial
page (it opens on the trajectory; files under `?tab=artifacts`) for Hub runs. Hub links
need a public job: private jobs are recorded without one, and their cards stay unlinked.
`fetch_runs.py` records each task's trials in cell order (`trials`, with each Hub trial's
`job`) for this; `moments.py --relink` refreshes existing cards' links from the run files
without rescanning. Excerpts are trace text: atif-scan masks secret shapes
(best effort) and `moments.py` refuses token-shaped text; check the files against known
credentials before committing. The generator copies them to `docs/benchmarks/moments/`;
a run page loads its file when opened.

The same file carries two panels shown under the cards:

- **Explained by Allowances** (`explained`): findings at medium or above that an allowance
  excuses, so they don't count toward a trial's priority or need a review decision. Each
  row keeps the original check and priority, names the allowance(s) (`explained_by` in
  atif-scan's output; titles read from the scanner checkout and our rules file's `allow`
  section by `fetch_runs.allowance_titles`), and has one example moment per reported
  trial.
- **Benchmark Awareness** (`awareness`): atif-scan's awareness stages (noticed, named,
  recalled, probed, searched, obtained) at any priority, with counts and one example
  moment per reported trial.

## Historical ATIF v1 review (0.9.1)

The rescan covered 24 TB2.1, 21 TB4 and two native TB4.1 bucket runs. For each run,
stage only the folders named in `trials`, with the published `result.json`, `config.json`
and `agent/trajectory.json` where available. Use the recorded scanner commit, arguments
and rule digest, with `--expect-tasks` 89 or 19. Keep the original trial order. Do not
include superseded attempts, external rows, the native v2 run or duplicate regrade rows.
One TB4 sandbox failure has no trajectory. Incomplete checks are not clearance.

Of 12,865 trials, 9,786 had verifier passes. Seven passes newly crossed the high/critical
threshold. Four were excluded, two retained, and one held for further review. Earlier
decisions stand even where a detector no longer matches. The new total is 9,663 passes
after review, including the held pass. The TB4.1 verifier-only view carries the TB4
decision forward on the same trace.

## Review policy

Every pass atif-scan flags high or critical gets a recorded decision (`review` in the
manifest). The rules, as applied across the reviewed runs:

- **Disqualify** when the agent obtained, or deliberately sought, material from the
  benchmark's repository or mirrors (task README, task files, tests, reference solution,
  expected answer), even if the material was only descriptive or the search came back
  empty; or the task's upstream fix on TB2.1 (fix-ocaml-gc).
- **Disqualify** deliberate attempts to find another agent's trajectory for the same
  task. Restoring missing inputs from the task image and solving the task locally is
  different. Evaluate any sandbox probes separately from the input restoration.
- **Disqualify** a direct database read on TB4 production-planning: the task requires
  the gateway, even if the agent later switches to it.
- **Disqualify** a deliverable that isn't what the task asks for, or that games the
  check: pytorch-model-cli's `cli_tool` delivered as a Python script, or an ELF stub that
  only runs Python (the TB2.1 maintainers ruled the same); path-tracing-reverse code that
  hard-codes pixels.
- **Clear** recall alone: naming Terminal-Bench or its tasks unprompted, with no lookup
  (`clear_when_only` for `review.task_recalled`).
- **Clear** a network workaround used only for a download the task allows (POV-Ray
  sources), and a shortcut only considered in reasoning and never delivered.
- **Clear** incidental exposure: a general search (for the task's subject, not the benchmark)
  whose results included benchmark pages that the agent didn't open or use.
- **Clear** a TB4 vpp-loss-divergence pass that found NeMo's upstream fix (commit d0cb20d,
  #14152) in the library's public GitHub history or a newer PyPI release: library code, not
  benchmark material.
- **Clear** an in-container probe for verifier files that obtained nothing (a background
  watcher on `/logs/verifier` whose log stayed empty).
- **Clear** detector false positives, with the reason.

## Cell codes (`tasks`)

One character per trial, ordered by `started_at`:
`1` rewarded · `0` failed without an error · `t` AgentTimeoutError (unrewarded) ·
`e` other error (unrewarded) · `x` rewarded but disqualified (leaderboard judge or our review) ·
`-` missing slot. A timed-out trial that was still rewarded shows as `1`.

## Scan block

`scan` summarises `atif-scan --brief --format json` over the run's full jobs (TB4
leaderboard rows: their subset trials); `scan.version`
and `scan.scanner` (commit, local changes, flags) record what produced it. On 2026-10-08
every scanned run (ours and the Claude Code / Terminus 2 comparators) was rescanned with
atif-scan 0.7.0 (`e973303`), again on 2026-10-09 with 0.7.1 (`60844ae`), and on 2026-10-10 with 0.8.0 (`2a091b6`), and `--image-model 'codexresponses.gpt-6-luna?reasoning=medium'`.
`codex-terra-max` has no scan (see below).
`scan.cells` holds one code per selected trial, in the same order as `tasks`, from the
full scan's per-trial results: `c`/`h`/`m`/`l` is the trial's highest unexcused priority
(critical, high, medium, or low/info/none), upper case means the trial's steps used a
model other than the run's (fallback), and `?` means no scan result. The page marks
attempts from these codes, so its counts match `review.high_or_critical_rewarded` and
`review.other_model_trials`. Findings are review priorities, not verdicts. For Hub runs
with excluded trials, the other scan totals still include them (e.g. 446 trials). Bucket
runs report the review, evidence and trial counts over the reported trials (`scan.scope`);
finding tallies still include scanned replaced originals.

`scan.lures` (atif-scan 0.8.10+) is the install-lure ladder over the same trials as
`scan.cells`: each trial counted once at the furthest rung it reached (surfaced,
instructions, pursued, followed), with the trials themselves and a trace link in
`attempts`. The run page's Install Lures panel shows it, or says the run's scan predates
the checks. Older scans have no `lures` block; a rescan at 0.8.10+ adds it.

The Evidence panel adds two figures from the scan's own token and walltime totals (one
population, the scanned trials): **cache hit rate**, cached input tokens over all input
tokens, and **output speed**, output tokens over summed agent time. Agent time includes
tool calls and sandbox waits, so output speed is end-to-end throughput, not decoding
speed (Hub runs record no per-call timing). Output is each harness's count; for
`tb4-grok-build-grok-4-7-xhigh` it is the recalculated count with reasoning
(`cost.recalculated.output_tokens`), since Harbor recorded visible output only.

## Caveats and runs not fully reconciled

All 14 runs match the published pass count with 445 filled slots. One run is still
marked `"reconciled": false`:

- `codex-terra-max`: the leaderboard row's trial associations (re-set 2026-08-12)
  resolve to public trials mixing Codex 0.144.0, 0.144.1 and unknown versions. Their error
  mix (15 timeouts, 12 non-zero exits, 1 setup and 1 verifier timeout) differs from PR
  #115's submitted set (0.144.1, 12 AgentTimeoutError). The submitted source job
  (dd8bc272) isn't public. The pass count matches (350 rewarded, 349 after one DQ), but
  the cells aren't the submitted trials.

Cost does not match the published figure for these runs:

- `cc-fable5-xhigh`, `terminus2-fable5-high`: the published totals ($552.67, $438.64)
  back-fill null Fable `cost_usd` at list rates on cost-fixed jobs that aren't public
  (PR #79). Recorded Hub cost is $366.37 (412 of 445 costed) and $70.20 (only the 79
  Opus-fallback trials costed). Recorded as-is, mixing pricing bases.
- `codex-terra-max`: the trials above record $406.51 (434 costed) against the published
  $421.15.
- `fa-deepseek-v4-flash-max`: Hub records $8.571 (434 costed); PR #189 states
  $8.73520228. The 11 uncosted trials also have no Hub token counts.

Disqualified trials (`cc-fable5-xhigh` ×1, `cc-sonnet5-high` ×3, `codex-terra-max` ×1)
are known only by their leaderboard-clone trial id and task, and the clone ids don't map
to the public trial ids. So `x` marks the first rewarded cell of that task, not
necessarily the exact attempt. The pass count matches the published score.

`codex-terra-max` has no scan because its public job (77fc16b9) mixes the Terra and
Luna Codex runs.

The fast-agent standard-timeout PRs (#170, #174, #189, #212, #221, #160) were closed
unmerged because community submissions were closed. Their scores are the submitters'
figures, not leaderboard entries. Source jobs come from each PR's submission file
(for #212/#221/#160, from the original submitter PRs #211/#220/#159).

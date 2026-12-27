# Terminal-Bench 4.1 subset

The 19-task selection is unchanged. `tb4/` and its published runs are the original
4.0 evidence; `tb41/` is a separate benchmark in `catalog.json`.

## Native 4.1 runs

Use `tb41-subset` (19-task-v1, 95 scored trials), not the 43-task subset or
the verifier-only workflow below. In `../bench-run`, check the completed cohort
and replacement lineage before marking it `candidate` and running
`bin/bench release prepare <release-id> <cohort>`. Preparation is local only.

Stage the release under `<mirror>/evalstate/published-benchmarks/tb41/19-task-v1/<site-id>/`:
`release/manifest.json` and the allowlisted files under `jobs/<job>/<trial>/`.
Verify the manifest digests and retain replaced originals separately in their
original jobs. Check **all** staged files for credentials, including originals.

Add the bucket entry in `manifest.json` with `tasks_file: subset.json` and the
`terminal-bench-4.1-subset` entry in `../catalog.json`. From the fast-agent root:

```sh
uv run --no-project python docs/benchmark_data/fetch_runs.py \
  --manifest docs/benchmark_data/tb41/manifest.json --run <site-id> \
  --bucket-root <absolute-mirror-path> --scan --moments
uv run --no-project python docs/generate_benchmark_data.py
```

Follow the [review policy](../README.md#review-policy), record decisions in
`review` and rerun the commands. Check scan coverage, as-run and scored passes,
usage gaps, provider costs and the masked excerpts. Upload and publication need
explicit approval. Verify the public bundle before shipping its links.

## Publishing a rerun

Give each release its own site ID and bucket path. Keep the old evidence, manifest
entry, review, run JSON and catalog entry. Only when the new run is ready to publish,
add `"supersedes": "<previous-site-id>"` to **the new entry** in `../catalog.json`.
Link to the most recent run, not the first run in a chain. Never choose by score.

Both runs must be native fast-agent TB4.1 subset results. The new date must be later
and the model, routed model string, effort, PTC status and timeout must match. A
different configuration is a separate row. Do not use this link for trial replacements,
verifier regrades or 4.0 rescores.

Regenerate the data as above. Only the latest run appears in the leaderboard, ledger
and task averages. Check both run URLs and their comparison: each run retains its
original ID, source links and review.

## Verifier-only rescores and comparators

- `rescores/<source-site-run-id>.json` is the validated verifier evidence index.
  It binds the original release and pinned 4.1 definition by SHA-256. Its `trials`
  map keys are the original UUIDs; each outcome names the winning verifier
  execution, native evidence paths and digests. A missing collected artifact on
  an original zero stays zero but is not represented as a verifier verdict.
- `manifest.json` and `runs/` also contain the matched external comparator entries from
  the official 4.1 Harbor leaderboard. To refresh a previously selected row, use
  `uv run --no-project python docs/benchmark_data/fetch_runs.py --manifest
  docs/benchmark_data/tb41/manifest.json --run <4.1-site-run-id>`.
- The generator keeps costs, usage, original jobs and scan evidence from `tb4/`
  for the rescored trials. It recomputes the 4.1 chart and score from the
  verifier outcomes, carrying integrity decisions forward on the same traces
  and rejecting newly passing flagged trials without a decision.

Validate native results before staging the public overlay:

```sh
uv run --no-project python docs/benchmark_data/tb4/rescore_handoff.py \
  --bench-run ../bench-run --out /tmp/tb41-index \
  ../bench-run/state/rescore-handoff/*.summary.json
```

The public bundle under `tb4/19-task-v1-tb41/<source-site-run-id>/` includes the
versioned index, native selected verifier results and logs, receipts and task
pins. Audit staged files for credentials; sync and validate every public digest
before including the evidence URL in `rescores/`. Never overwrite the original
4.0 prefix or copy private output artifacts into the public overlay. Generate
the updated assets with `uv run --no-project python docs/generate_benchmark_data.py`.

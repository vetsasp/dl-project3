# Reproducing the source-selection study

Use a full clone with tags. Start from the [root setup](../../README.md)
and run all commands from the repository root. The analysis uses saved
responses. Costly model runs require a configured compute workspace, the
pinned weights, and persistent storage for adapters. Use one GPU at a time.

From the analysis checkout with the archived results, regenerate the
training manifest, verify the pilots, rebuild both sets of tables and
draw the summary plot locally:

```sh
make verify-sources
uv run scripts/plot_sources.py
```

## Development and fitting

For a new set of training runs, first reproduce the [counting](../milestone-4/protocol.md#reproduction)
and [caption-training](../milestone-9/README.md#reproduction) adapters and their
manifests (`runs/adapters.json` and `runs/interventions.json`). For this
study the needed weights from those stages are clean SFT 41–43 and hard
SFT 41. The recorded runs use the archived manifests in `results/milestone-4`
and `results/milestone-9`. Use the printed paths in place of `...`.

```sh
make source-smoke
uv run python scripts/audit_source_training.py runs/source-pilot-... --smoke
make source-train SEED=41,42,43
uv run python scripts/source_manifest.py --development --training runs/source-train-... --clean runs/adapters.json --hard runs/interventions.json
make source-eval-smoke
make photo-smoke
make source-dev
uv run python scripts/audit_source_panel.py runs/source-dev-... --manifest runs/sources.json
```

`make source-train SEED=42 ONLY=select` reruns one failed arm. The assembled
training directory should contain `agree41`, `select41`, `agree42`,
`select42`, `agree43`, `select43` with `steps.jsonl` and `summary.json`.
The development panel uses seed 41 only. Photo smoke uses eight rows from
the earlier public benchmark; the confirmation set excludes that benchmark.

## Confirmation

Use a separate checkout of `milestone-11-freeze` for the paid evaluation.
Use the same workspace and copy the scratch logs/manifests there under
`runs/` if needed. The freeze guard checks the exact commit and tracked files.
Train two additional replicas of the hard SFT reference and combine the
resulting `sft_hard` subdirectories as follows:

```sh
make hard-replicas
mkdir -p runs/replicas
cp -R runs/intervention-training-.../sft_hard runs/replicas/hard42
cp -R runs/intervention-training-.../sft_hard runs/replicas/hard43
uv run python scripts/source_manifest.py --training runs/source-train-... --replicas runs/replicas --clean runs/adapters.json --hard runs/interventions.json
make confirm SPLIT=test REPLICA_MANIFEST=runs/sources.json
make confirm SPLIT=style REPLICA_MANIFEST=runs/sources.json
make confirm SPLIT=count REPLICA_MANIFEST=runs/sources.json
make confirm SPLIT=public REPLICA_MANIFEST=runs/sources.json
```

The recorded evaluation uses the default manifest
`results/milestone-11/adapters.json`. Each invocation produces a timestamped
directory with a subdirectory per seed. `SEEDS=42,43` resumes a run missing
those two seeds. Keep raw replies and configuration files for every seed.
If the client disconnects, use the printed recovery ID to fetch the
existing call, e.g. `make confirm SPLIT=test SEEDS=41 RECOVER=fc-...`
with the same manifest. The runner checks the returned configuration.
Use the same trained weights on all splits. Never choose a checkpoint or
adjust the prompts based on this evaluation.

## Optional independent public-label check

The offline audit checks record IDs, excluded hashes, question order, assigned
claims and scoring against the saved public metadata. To additionally verify
that metadata against the original CountBenchQA file, use the Parquet file
specified in `configs/comparison.toml`, substituting its local path below.
The script checks the digest before loading data. Run from the analysis
checkout containing the archived results:

```sh
uv run --with pyarrow==21.0.0 python scripts/audit_photos.py results/milestone-11/public/41 --freeze "$(git rev-parse 'milestone-11-freeze^{commit}')" --parquet /path/to/benchmark.parquet
```

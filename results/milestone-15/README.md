# Milestone 15 — Practice versus wording

**Runs:** Dec 20–21, 2026, NYU Torch cluster (A100 80 GB). **Additional metered cloud cost:** $0.00.
Owner: Rahim Askarov. [Protocol and amendments](protocol.md) · [Tables](tables.md) · [Adapters](adapters.json)

Select did well on the original questions but poorly on rephrasings. We asked whether it needed
more varied wordings or more examples of reading a false caption.

**Exploratory follow-up.** Mean joint success on Swap and Fresh, 720 images, seeds 41–43:

| | 3 wordings | 12 wordings |
|---|---:|---:|
| 108 read-back examples | 16.2% (Select) | 23.1% (Select-12) |
| 324 read-back examples | 52.0% (post-hoc control) | **64.8%** (Select-12, 3x) |

- **Primary test, passed:** Select-12 minus Select, +6.9 points [+5.6, +8.1], positive in every seed.
- **Secondary, no success claim:** Select-12 with triple practice, +48.5 [+45.4, +51.5]. It missed the
  85% true-caption guard on development data (84.4%), so it was not the confirmatory arm.
- **Post-hoc control:** triple practice with the original wordings, +35.7 [+33.3, +38.2]. Varied
  wording added 12.8 [+10.1, +15.5].
- **Cost:** Select-12 with triple practice leans toward the caption. Under "Use the image, not the
  caption" it counted correctly on 55.2% of conflicts, against 84.6% for Select.
- **GRPO (one development seed):** 6.7% on new wordings against 16.9% for matched SFT. Its mean reward
  on caption requests fell from 0.82 to 0.62 to 0.40 over steps 1–42, 43–84 and 85–125, while
  the reward on image requests rose from 0.66 to 0.87.

## Limits

The 720 images are those of the milestone 11 test, whose result motivated this study. Swap helped
choose the arm; Fresh did not. Intervals condition on three fits. We did not test the new arms on
larger counts, new shapes or CountBenchQA.
Increasing read-back requests from 108 to 324 reduced conflict-counting requests from 392 to
176. The three- and twelve-wording sets share just one pair of frames.

## Archive

`test/` holds the frozen comparison (commit `418b82b`), `control/` the post-hoc arm (`ef08d1b`),
`dev/` the two selection panels and `training/` the log of every fit used. The
[freeze](https://github.com/vetsasp/dl-project3/tree/milestone-13-freeze) (`913d362`) preceded all test
results; the memory fix after it is described in amendment 3.

```sh
make verify-wordings   # rebuild every request, check replies and logs, compare the tables
```

## Evidence by page

- **Pages 1–5:** [Original evidence map](../milestone-14/README.md#evidence-by-page)
  for Figures 1–3, Tables 1–5 and the [benchmark image review](../milestone-14/README.md#countbenchqa-image-review).
- **Abstract and pages 5–6:** [Selection rule and amendments](protocol.md),
  [development and test scores](tables.md), [Table 6 and Figure 4](../../report/scaling.py),
  [compute ledger](../README.md). The planned primary interval used 4,000 draws within
  seeds (seed 13); the paired analysis used 5,000 draws within transitions (seed 823).
- **Page 6, post hoc Route:** For each image in `test/{41,42,43}/clean.jsonl`, require
  both `normal` and `read` correct. These are the inputs after [routing](../../src/seeing/scaffolds/prompts.py).
  Route passed on 622, 622 and 634 of 720 images (86.9%). Using `near` and `read` instead,
  `control/*/select3x3.jsonl` passed on 667, 636 and 674 (91.5%), and
  `test/*/select12x3.jsonl` on 657, 641 and 668 (91.0%).
- **Page 7:** [Team statements and acknowledgments](../../report/conclusion.tex)
  and [14 references](../../report/references.tex).

**Dec 21 report check:** `make setup`, `make verify`, `make report` (CPU, $0).
We independently checked 41 fits, all six tables, 25 intervals including both primary
bootstrap methods, and the images and plotted coordinates in the four PDF figures.
On Fresh the separate request accuracies pool to 2,494/4,320 (57.7%) for Clean and
2,517/4,320 (58.3%) for Verify. These are not joint success rates.

**Seven-page PDF SHA-256** (pdfTeX 1.40.29):

- At `milestone-15`: `5a53e406c3ff5f7a3c7cd0d55a276ddc430e3bf0133be4720e7b4756e66e91f0`
- After the conclusion and acknowledgment edits: `043722f631e95638d39046081eaa4a2e95ca51b2250104144f9517a04a5bd9f1`
- After clarifying team contributions on page 7: `d5a071bc54c6c80406fef6a5b13a821ba388272d9faaf73657fb47d73208a0ca`
- After shortening each contribution to one sentence: `28f74ba189b44f6f27385f7961c0e379a5f98b64eedf476c04cc58699656169c`
- After the contribution update in `acc3f48`: `e1b43e2a6a485c9cb0dbb75d73f4f032c14f43c751bc174cd1e5f422fb5a4237`

## GPU reproduction

Run from a clean checkout on Slurm. [The launcher](../../slurm/run.sbatch) assumes the NYU
account and partition shown there, a Python 3.12 GPU environment at `$SCRATCH/dlp3env`
with PyTorch, torchvision, Transformers, Accelerate, PEFT and Pillow, and the
[pinned model and processor](../../configs/pilot.toml) cached under `HF_HOME=$SCRATCH/hf_cache`
before offline jobs start. The exact cluster package versions were not archived.

Use a fresh adapter directory: [the runner](../../torch_run.py) picks the latest completed
fit per key. The shared evaluator requires Clean, Hard, Agree and Select IDs for each seed,
even though Hard and Agree are not scored here. Wait for the fits before building the manifest.

```sh
set -e
mkdir -p logs runs
export SEEING_ADAPTERS="$(mktemp -d "$SCRATCH/wording.XXXXXXXX")"
run() { sbatch --wait --time=04:00:00 --mem=64G slurm/run.sbatch "$@"; }
run clean-train --seeds 41,42,43
run hard-train --seeds 41,42,43
run source-train --arms agree,select --seeds 41,42,43
run wording-train --arms select12,select12x3,select3x3 --seeds 41,42,43
run wording-train --arms select48,gselect48,select48x3 --seeds 41
source "$SCRATCH/dlp3env/bin/activate"
python torch_run.py manifest --out runs/torch-sources.json
panel() { run wording-panel --manifest runs/torch-sources.json "$@"; }
panel --split dev --seed 41 --policies clean,verify,select,select_verify,select12,select48,gselect48
panel --split dev --seed 41 --policies select,select12,select48x3,select12x3
for seed in 41 42 43; do
  panel --split test --seed "$seed" --policies clean,verify,select,select12,select12x3
  panel --split test --seed "$seed" --policies select3x3
done
```

Check each job's printed policies against the command. The runner skips missing wording
adapters. For a fresh `runs/` directory, `python scripts/wording_test.py runs/wording-test-*`
reports the originally planned image bootstrap. `make verify-wordings` uses the archived
replies and resamples edit pairs as in the report.

Anthropic's Claude supported the design, code, analysis and drafting of this study.

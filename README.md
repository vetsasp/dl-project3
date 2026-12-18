# Seeing or guessing?

**V1 · Research in progress.** This first iteration covers counting with one model.
The research scope, experiments and write-up are still evolving. The milestones
below record work on V1, not progress toward project completion.

**Does training or inference-time scaffolding help a small vision-language model use visual evidence when counting?** We compare answers on the same scenes with and without images, and with accurate or misleading captions. NYU Deep Learning, Fall 2026, Project 3.

**[Read the V1 draft (PDF)](report/seeing-or-guessing.pdf)** · [LaTeX source](report/main.tex) · [Figures and tables](report/figures.py)

**V1 held-out results:** On 500 scenes, supervised fine-tuning (SFT) reached 91.4%,
versus 59.2% for the base model. Group relative policy optimization (GRPO)
reached 81.1% at the original learning rate and 90.6% at SFT's rate (GRPO-H).
Trained full-image scores average three seeds. Summing four crops reduced base
accuracy to 46.6%. On 11–15 objects, every full-image model tested matched the
misleading caption on every scene.

[V1 results](results/milestone-4/README.md) · [Paired tables](results/milestone-4/tables.md)
· [Post-hoc analyses](results/milestone-7/README.md) · [Run ledger](results/README.md)

## Reproduce the analysis on CPU

Use a full Git clone with tags, [uv](https://docs.astral.sh/uv/) and GNU Make.
From the repository root:

```sh
make setup       # Python 3.12, uv.lock
make verify      # tests, training logs, predictions, image labels and both sets of tables
make smoke       # optional: write 20 PNGs and data/smoke/metadata.jsonl
make report      # optional: rebuild the PDF with TeX Live (packages below)
```

The first run downloads Python dependencies. These commands use saved predictions,
without model weights, cloud credentials or GPU charges. `make verify` compares the
experiment files and manifest to `milestone-4-freeze`, checks 87,760 evaluation
records including 64,400 held-out rows, and reproduces both sets of Markdown tables
under `runs/`. Each record is a decision: methods, conditions and seeds reuse scenes.
The independent pixel check uses NumPy and SciPy pinned in [review.py](scripts/review.py).
See [the review](results/milestone-7/README.md) for the optional check against
the original CountBenchQA file.

## Run the models on GPUs

The following Makefile targets use paid resources. Configure the GPU launcher and
credentials for your environment, then run one job at a time. For the full training
and evaluation sequence, follow the [V1 protocol](results/milestone-4/protocol.md)
with a fresh set of adapter IDs. For a small pilot:

```sh
make pilot     # one cloud GPU, 20 smoke scenes only
```

The pilot uses the pinned Qwen2.5-VL-3B-Instruct revision in `configs/pilot.toml`. It downloads
the weights into the `dl-project3-hf` persistent cache on CPU before requesting a GPU. The
GPU image contains the dependencies. Commit code and configuration changes before a run.
`runs/pilot-*/` receives `summary.json` and `predictions.jsonl`; these local scratch runs are
ignored. The pilot uses Transformers directly. For the recorded experiments,
training and dev ran on H100s; the three held-out jobs requested H100 and
reported H200 at runtime. See the [experiment ledger](results/README.md).

## Data contract

`uv run python -m seeing.data train` exports a split. `metadata.jsonl` contains `id`, `split`,
`file_name` (relative to the manifest), `seed`, `question`, integer `answer`, incompatible
integer `claim`, and `shapes` with inclusive pixel bounding boxes. Model inputs are the RGB
image and question only, except for explicit caption treatments. All conditions share scene IDs.

| Split | Scenes | Counts | Purpose |
|---|---:|---|---|
| smoke | 20 | 1–10 | Integration only |
| train | 2,000 | 1–10 | Supervised fine-tuning (SFT) and GRPO |
| dev | 200 | 1–10 | Tuning |
| test | 500 | 1–10 | Frozen main comparison |
| ood_count | 150 | 11–15 | Extrapolation |
| ood_style | 150 | 1–10 | Novel shapes and colors |

We focus on counting: a constant question makes the image-free baseline measurable
and lets us check labels independently. An in-range constant guess scores 10% on the
main task and 20% on the five-count shift. Drawings are 504×504 with nonoverlapping
shapes of varying sizes. All splits balance targets and contradictory claims. In
conflict trials a known false claim excludes one count. The question alone is constant.

## Evaluation contract

One JSON line per `(split, id, condition)` records `source_id`, `target`, optional caption
`claim`, `raw` strings, parsed `prediction`, and `correct`. Malformed outputs are incorrect.
Tiling sums row-major crop counts; a single invalid crop invalidates the total. The smoke
pilot compares full images against 2×2 and 3×3 grids using the same question. Each grid
is tested at both 168 and 252 pixels per crop (bicubic resizing), so grid size and input
resolution can be compared separately. `empty` flags identify all-white crops for analysis
only; empty crops still go through the model. The pilot also runs
full-image controls: aligned/contradictory captions, blank, missing, and shuffled images.
With identical questions and greedy decoding, blank and missing need one completion each;
shuffled reuses normal completions under a seeded permutation without fixed points.

`summary.json` includes normal accuracy minus each blind accuracy, answer histograms
and timing. [Conflict outcomes](results/milestone-7/tables.md) distinguish image
matches, caption matches and neither. For tiled conditions the score and caption
agreement refer to the **sum**. A crop may contain no objects even though the
training scenes have at least one.

## Milestone 2: training and validation

See [report notes, run IDs and analysis](results/milestone-2/README.md). To rebuild the
comparison **without GPU charges**, use `make compare-dev` and `uv run scripts/plot_dev.py`.
To reproduce the runs from scratch in a configured workspace, run sequentially:

```sh
make task-check      # CPU: six YAML tasks × 20 smoke scenes
make grpo-smoke      # H100: feasibility only; separate from SFT
make sft             # H100: one epoch, prints the adapter ID
make dev ADAPTER=sft-...   # substitute your adapter ID; H100: base and SFT, paired
```

Training starts independently from the pinned base model for each method. We save LoRA
weights in the persistent `dl-project3-adapters` store; the local `runs/` directories contain logs
and predictions. To evaluate a new run use `uv run python scripts/compare_dev.py
runs/<dev-run>/base.jsonl runs/<dev-run>/sft.jsonl`. The runner uses the lmms-eval 0.7.4
`ConfigurableTask` API with [YAML tasks](src/seeing/tasks), a generated local JSON manifest,
and a shared Transformers/PEFT backend.

## Milestone 3: GRPO, tiling and public transfer

The [five-way comparison](results/milestone-3/README.md) uses identical training IDs for
SFT and GRPO, a 2×2 tile harness and a fixed sample of [CountBenchQA](https://huggingface.co/datasets/vikhyatk/CountBenchQA).
Run `make grpo`, then `make comparison SFT=sft-... GRPO=grpo-...` with your run IDs.
`uv run python scripts/diagnose.py` rebuilds the training and failure diagnostics offline.

## Milestone 4: controlled experiments and held-out evaluation

See the [results and interpretation](results/milestone-4/README.md) and
[evaluation protocol](results/milestone-4/protocol.md). We compare exact and
partial rewards, GRPO learning rates, size-matched SFT count ranges and two tile
grids. The main full-image methods use three training seeds on the same scenes.
The `milestone-4-freeze` tag fixes the evaluation code and settings before test
and distribution-shift scoring. To verify the archived runs without GPU charges:

```sh
make check
make audit-panel                # check schedules, rewards, raw answers and paired IDs
make report-panel               # regenerate Markdown including paired intervals
uv run scripts/plot_panel.py    # regenerate the held-out figure
```

## Rebuild the V1 draft

`make report` regenerates example scenes, plots and result tables from the archive,
then compiles `report/seeing-or-guessing.pdf`. Run from the repo root with uv, Make
and a TeX Live installation containing `latexmk`, pdfLaTeX, TeX Gyre, Palatino,
`microtype`, `booktabs`, `fancyhdr` and `hyperref`. The script declares its Pillow
and Matplotlib versions inline. `make -s review` regenerates the
[exploratory tables](results/milestone-7/tables.md). See the
[review notes](results/milestone-7/README.md) for the latest figure sources.

## Original December 2026 schedule

- **17:** Validate the generator, scoring and GPU pilot; share the data contract.
- **18:** Wire the same scoring into lmms-eval tasks. Run zero-shot dev and LoRA SFT;
  test GRPO on 20 training images for ~10 steps. Check reward variation, throughput and
  cost before committing to GRPO. If infeasible, retain zero-shot, tiling and SFT.
- **19:** Compare zero-shot, zero-shot + tiles, SFT, GRPO and GRPO + tiles where feasible.
  Use a fixed public benchmark subset to check for regressions before and after GRPO.
- **20:** Compare grid sizes and the effect of restricting training to counts 1–5 on
  6–10 evaluation. Compare exact vs partial-credit rewards if affordable. Repeat key
  runs across seeds where feasible. Freeze settings, then evaluate held-out splits.
- **21–22:** Review failures, plot results, draft the report and check reproducibility.

The [ledger](results/README.md) separates these targets from actual run dates.
Milestone 7 records a review of V1. The evaluation freeze applies to the archived
counting comparison. See `AGENTS.md` for experiment and course requirements.

## Acknowledgments

Jeet proposed the image/text conflict test and record-keeping rules. The team’s Project 2 code informed the compute setup. OpenAI coding
assistance was used for scaffolding, training code, evaluation, analysis, checks and report drafting. The
experiments use [PEFT](https://github.com/huggingface/peft),
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and
[Transformers](https://github.com/huggingface/transformers). Model:
[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

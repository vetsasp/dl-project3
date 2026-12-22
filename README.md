# Seeing or guessing?

**Can a small vision-language model resist a misleading caption when counting, yet report the caption when asked?** We compare training and inference-time scaffolding for visual counting. NYU Deep Learning, Fall 2026, Project 3.

[**Research report (PDF)**](report/seeing-or-guessing.pdf) · [Evidence by page](results/milestone-15/README.md#evidence-by-page) · [Run ledger](results/README.md) · [Reproduce on CPU](#reproduce-the-analysis-on-cpu)

**On 720 fresh images, moving 108 caption questions onto conflicting examples
raised joint accuracy from 5.1% to 77.8%.** We asked for the image count and
the different number in the caption in separate calls. Both had to be right.
The training arms used the same 2,000 images, captions and question frequencies.
The gain was 72.7 percentage points (paired 95% interval 69.8 to 75.5) and
positive for all three training seeds. A verification prompt reached 64.4%;
stripping the caption for known image questions reached 87.1%.

**The improvement depended on how we asked.** With questions reserved for
testing, joint accuracy fell to 18.1%. In an [exploratory follow-up](results/milestone-15/README.md)
on the same images, retrained Select averaged 16.2% across two rephrasings.
Reassigning more conflicts to caption reading yielded 52.0% with the original training
wordings and 64.8% with twelve frames. The original Select model scored 74.6% on new shapes and colors,
9.4% on larger counts and 19.2% on CountBenchQA.

[Matched training and transfer](results/milestone-11/README.md) ·
[Frozen protocol](results/milestone-11/confirmation.md) ·
[Per-seed results](results/milestone-11/tables.md) ·
[Comparison figure](results/milestone-11/transfer.png)

## What led to the source-selection test?

The [caption experiments](results/milestone-8/README.md) vary the claimed count
on each image, then hold the claim fixed and add one object. These development
experiments follow an [exploratory finding](results/milestone-8/discovery.md)
in the original counting study.

**Development finding:** When SFT counted a scene with 6–10 shapes correctly,
it switched to a false caption one short on 156 of 158 images, versus 0 of 158
for a caption five short. Even the distant claims shifted the model's relative
answer scores. [Paired tables](results/milestone-8/tables.md) ·
[One-object edit](results/milestone-8/edit.png) · [Score shifts](results/milestone-8/margins.png)

**Training tradeoff:** On 360 development images with off-by-one captions,
SFT trained on such conflicts counted correctly 96.1% of the time, versus
22.2% for clean SFT. When asked what the caption said, accuracy fell from
96.1% to 6.7%. Only 12 of 360 inputs got both answers right after hard-conflict
training. [Matched training study](results/milestone-9/README.md) ·
[Source selection](results/milestone-9/sources.png) · [Results](results/milestone-9/tables.md)

**Inference-time comparison:** On the same inputs, clean SFT answered both
questions correctly 18.3% of the time with ordinary decoding, 68.9% with a
verification prompt and 17.2% with visual contrastive decoding. A rule that
removes captions for known image questions reached 88.6%.
[Comparison figure](results/milestone-10/comparison.png) ·
[Methods and limitations](results/milestone-10/README.md) · [Paired results](results/milestone-10/tables.md)

**Held-out counting results:** On 500 scenes, supervised fine-tuning (SFT) reached 91.4%,
versus 59.2% for the base model. Group relative policy optimization (GRPO)
reached 81.1% at the original learning rate and 90.6% at SFT's rate (GRPO-H).
Trained full-image scores average three seeds. Summing four crops reduced base
accuracy to 46.6%. On 11–15 objects, every full-image model tested matched the
misleading caption on every scene.

[Counting experiments](results/milestone-4/README.md) · [Paired tables](results/milestone-4/tables.md)
· [Post-hoc analyses](results/milestone-7/README.md) · [Run ledger](results/README.md)

## Reproduce the analysis on CPU

Use a full Git clone with tags, [uv](https://docs.astral.sh/uv/) and GNU Make.
From the repository root:

```sh
make setup       # Python 3.12, uv.lock
make verify      # tests, training logs, predictions, image labels and result tables
make smoke       # optional: write 20 PNGs and data/smoke/metadata.jsonl
make report      # optional: rebuild the PDF with TeX Live (packages below)
```

The first run downloads Python dependencies. These commands use saved predictions,
without model weights, cloud credentials or GPU charges. `make verify` compares the
original experiment files and manifest to `milestone-4-freeze`, checks 87,760
original records (64,400 held-out), 21,168 caption study records, 24,192
training-intervention decisions, 27,540 inference-time replies and 123,660
source-selection replies (112,200 under `milestone-11-freeze`). The
[wording study](results/milestone-15/README.md) adds 55,440 development replies
and 207,360 test and control replies (`make verify-wordings`).
`make verify-sources` isolates the matched training and confirmation study.
The tables are regenerated under `runs/`. Each record is a decision:
methods, conditions and seeds reuse scenes.
The independent pixel checks use NumPy and SciPy pinned in [review.py](scripts/review.py)
and [audit_edits.py](scripts/audit_edits.py). For an optional comparison against
the pinned CountBenchQA file, see the [original](results/milestone-7/README.md#verification-and-reproduction)
and [confirmation](results/milestone-11/reproduction.md#optional-independent-public-label-check) commands.

## Run the models on GPUs

The following Makefile targets use paid resources. Configure the GPU launcher and
credentials for your environment, then run one job at a time. For the full training
and evaluation sequence, follow the [counting protocol](results/milestone-4/protocol.md)
with a fresh set of adapter IDs. For a small pilot:

```sh
make pilot     # one cloud GPU, 20 smoke scenes only
```

The pilot uses the pinned Qwen2.5-VL-3B-Instruct revision in `configs/pilot.toml`. It downloads
the weights into the `dl-project3-hf` persistent cache on CPU before requesting a GPU. The
GPU image contains the dependencies. Commit code and configuration changes before a run.
`runs/pilot-*/` receives `summary.json` and `predictions.jsonl`; these local scratch runs are
ignored. The pilot uses Transformers directly. Training and the source-selection
confirmation ran on H100s. The original three held-out jobs and the development
caption sweep reported H200s. See the [experiment ledger](results/README.md).

For the **original** held-out evaluation, use a separate checkout at
`milestone-4-freeze` and follow its [reproduction instructions](results/milestone-4/protocol.md#reproduction).
The original runner requires the exact frozen source tree. For the paired
caption study, use the current checkout and the [experiment commands](results/milestone-8/README.md#reproduction).
The [training and assessment commands](results/milestone-9/README.md#reproduction)
reproduce the conflict-aware adapters and source-selection comparison.
Use those adapters for the [inference-time study](results/milestone-10/README.md#reproduction).
The [source-selection commands](results/milestone-11/reproduction.md) cover
the matched Agree and Select fits, frozen evaluation and verification against
the original CountBenchQA file. The GPU confirmation runner requires a
checkout of `milestone-11-freeze`.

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

The follow-up uses separate one-object edits (data seed 823): 9 smoke,
180 development, 360 test, 90 new-style and 80 larger-count pairs.
We keep both views together for resampling. On conflicting inputs we
score whether the model answers *both* the counting and read-back requests
correctly. A second measure fixes the text and requires both image counts
correct across the edit. A second CountBenchQA sample adds 120 distinct
images after excluding the first 200 rows and their 199 distinct images.
Both samples include [missing-image placeholders](results/milestone-14/README.md#countbenchqa-image-review).
We scored all sampled rows against the benchmark labels.

We focus on counting: a constant question makes the image-free baseline measurable
and lets us check labels independently. An in-range constant guess scores 10% on the
main task and 20% on the five-count shift. Drawings are 504×504 with nonoverlapping
shapes of varying sizes. The original splits balance targets and contradictory
claims. The edit splits balance adjacent transitions, so interior counts appear
twice as often as endpoints.

## Evaluation contract

For the original counting study, one JSON line per `(split, id, condition)` records `source_id`, `target`, optional caption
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

For the [source-selection study](results/milestone-11/confirmation.md), each
model run and seed has its own JSONL file. Route reuses Clean's answers
for identical inputs. `number` is the supplied claim and
`target` is the answer for the requested source. The [scorer](src/seeing/source/scores.py)
joins decisions by image ID and condition before aggregating over pairs.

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

## Rebuild the report

`make report` regenerates example scenes, plots and result tables from the archive
using [figures.py](report/figures.py) and [evidence.py](report/evidence.py), then
compiles [main.tex](report/main.tex) into `report/seeing-or-guessing.pdf`. Run from
the repo root with uv, Make and a TeX Live installation containing
`latexmk`, pdfLaTeX, the PSNFSS fonts (`times`, `helvet`, `courier`), `graphicx`,
`caption`, `booktabs`, `amsmath`, `xcolor` and `microtype`. The two-column
[AAAI 2026 template](report/aaai2026.sty) is included. The script declares its
Pillow and Matplotlib versions inline. `make -s review` regenerates the
[exploratory tables](results/milestone-7/tables.md). The
[report notes](results/milestone-15/README.md#evidence-by-page) link each page to its evidence.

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
The counting and source-selection studies use separate freezes (`milestone-4-freeze`
and `milestone-11-freeze`). See `AGENTS.md` for experiment and course requirements.

## Acknowledgments

Jeet proposed the image/text conflict test and record-keeping rules. The team’s Project 2 code informed the compute setup. OpenAI coding
assistance was used for scaffolding, training code, evaluation, analysis, checks and report drafting. The
visual contrast experiment adapts the [VCD noise schedule and decoding rule](https://github.com/DAMO-NLP-SG/VCD)
from [Leng et al.](https://arxiv.org/abs/2311.16922). The
experiments use [PEFT](https://github.com/huggingface/peft),
[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and
[Transformers](https://github.com/huggingface/transformers). Model:
[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).
 

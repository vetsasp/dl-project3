# Seeing or guessing?

**Does training or inference-time scaffolding help a small vision-language model use visual evidence when counting?** We compare answers on the same scenes with and without images, and with accurate or misleading captions. NYU Deep Learning, Fall 2026, Project 3.

## First run

From the repository root, with [uv](https://docs.astral.sh/uv/) and Make:

```sh
make setup
make check
make smoke                     # 20 PNGs and data/smoke/metadata.jsonl, no GPU
uv run modal profile current   # first-time users: uv run modal setup
make pilot                     # paid Modal run, one L4, 20 smoke scenes only
```

The pilot uses the pinned Qwen2.5-VL-3B-Instruct revision in `configs/pilot.toml`. It downloads
the weights into the `dl-project3-hf` Modal Volume on CPU before requesting a GPU. The Modal
image contains the GPU dependencies. Commit code and configuration changes before a run.
`runs/pilot-*/` receives `summary.json` and `predictions.jsonl`; these local scratch runs are
ignored. See the [experiment ledger and pilot results](results/README.md). The pilot uses Transformers directly.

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

We balance counts within each split. An image-free constant guess scores 10% on the main
task. Drawings are 504×504 with nonoverlapping shapes of varying sizes. Higher blind-test
gaps can indicate image dependence, but visual shortcuts such as foreground area remain possible.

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

Report normal accuracy minus each blind accuracy separately. For contradictory captions,
report image matches, caption matches and neither. Track answer histograms and runtime.
Inspect errors around grid boundaries and empty tiles; the 1–10 training range omits empty scenes.

## Milestones (December 2026)

- **17:** Validate the generator, scoring and Modal pilot; share the data contract.
- **18:** Wire the same scoring into lmms-eval tasks. Run zero-shot dev and LoRA SFT;
  test GRPO on 20 training images for ~10 steps. Check reward variation, throughput and
  cost before committing to GRPO. If infeasible, retain zero-shot, tiling and SFT.
- **19:** Compare zero-shot, zero-shot + tiles, SFT, GRPO and GRPO + tiles where feasible.
  Use a fixed public benchmark subset to check for regressions before and after GRPO.
- **20:** Compare grid sizes and the effect of restricting training to counts 1–5 on
  6–10 evaluation. Compare exact vs partial-credit rewards if affordable. Repeat key
  runs across seeds where feasible. Freeze settings, then evaluate held-out splits.
- **21–22:** Freeze results, review failures, plot, verify reproduction and submit.

The training and benchmark integrations are planned work. The pilot does not access held-out data.
See `AGENTS.md` for experiment and submission constraints.

## Acknowledgments

The study follows Rahim Askarov's *Seeing or guessing?* proposal, including Jeet's
image/text conflict test. The team’s Project 2 code informed the Modal setup. OpenAI coding
assistance was used for scaffolding, implementation and checks. Model:
[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

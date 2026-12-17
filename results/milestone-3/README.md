# Milestone 3 — Matched training, tiling and public transfer

**Target:** Dec 19, 2026. **Run date:** Dec 17. [Ledger](../README.md).

## Protocol

We ask whether group-relative policy optimization (GRPO) beats supervised fine-tuning
(SFT) when both see exactly the same training images. Each starts independently from
the [pinned Qwen checkpoint](../../configs/pilot.toml). Each sees 2,000 scenes once in
the same order (data seed 317, training seed 41), batch 16, 125 batches. Both tune
the same 1,843,200 language attention parameters (rank 8 LoRA). SFT sees the answer;
GRPO samples eight responses per image and gets a binary exact-match reward for each.
The learning rates differ (SFT 5e-5, GRPO 5e-6), as do token budgets and compute.
This compares training recipes, not an isolated effect of objective choice.

**Prior-work anchor.** The proposal's prediction that GRPO wins is a hypothesis.
[Reason-RFT, Table 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/08d70284b013c03ba89cd2b642bc864b-Paper-Conference.pdf)
reports 98.4% vs 96.2% in-domain visual counting for Reason-RFT-Zero vs ANS-SFT
with Qwen2-VL-2B, on CLEVR-Math arithmetic. Conversely,
[CrowdVLM-R1, Tables II–III](https://arxiv.org/html/2504.03724v2) reports weaker
binary-reward GRPO than SFT on several counting domains, motivating graded rewards.
Our study tests whether these trends carry over to exact small-set counting; the
tasks, training budgets and rewards differ, so this is a conceptual replication.

The [single-update GRPO objective](../milestone-2/README.md#methods) uses no KL penalty.
To fit a matched batch on one H100, the [training loop](../../src/seeing/training.py)
computes the image and prompt once, then repeats the differentiable key/value cache for
eight independently sampled branches. We compare one branch per prompt in batch one
against teacher forcing. The smoke run used a separate forward pass per completion.

The five policies use the same 200 development images and six lmms-eval tasks.
Normal tiling sums four non-overlapping 252 px crops, including empty and partial
objects. An invalid crop invalidates the sum. Captioned crops get the global caption
and the prefix “The caption refers to the whole scene. Count only this crop.”
This avoids inventing local labels. Caption agreement for tiled rows is **aggregate**
agreement: a sum matching the caption need not mean that a crop followed it.
Blank and missing controls sum four blank or text-only replies; shuffled images use
the same ID permutation as full-image evaluation. We use 32 inputs per batch for
these comparisons; Milestone 2 used eight. Greedy outputs may differ near ties.

**Public regression check.** From [CountBenchQA](https://huggingface.co/datasets/vikhyatk/CountBenchQA)
we sample 200 of 491 test rows without replacement (`random.Random(317).sample`).
The [configuration](../../configs/comparison.toml) pins the revision and SHA-256.
Use the image (long side capped at 672 px), original question and instruction
“Reply with a single integer.” Only the scorer sees the reference number. We
use the project parser, no tiles, and batch size eight. This measures transfer to
another counting task, not general visual-language capability or a leaderboard score.
The 200 questions cover 199 byte-distinct images: indices 162 and 370 ask different
questions of the same image. We retain both and bootstrap paired question differences.

## Training evidence

All [125 GRPO batches](grpo/steps.jsonl) matched the SFT ID sequence and produced
updates. Of 2,000 groups, 1,309 mixed correct and incorrect samples, 594 were all
correct and 97 all wrong. All 16,000 rewards were checked against regenerated labels.
Mean reward was 64.05% (61.63% over the first 25 batches, 69.16% over the last 25).
The examples differ between windows, so this is a training diagnostic. The maximum
first-batch deviation from teacher-forced log probabilities was 0.000014 or less.
[GRPO](grpo/summary.json) used 172.2 training seconds and 43.48 GiB peak allocated,
versus [SFT](../milestone-2/sft/summary.json) at 135.1 seconds and 30.16 GiB.

## Reproduction

From the repo root at tag `milestone-3`, the following are paid Modal runs:

```sh
make sft                       # or reuse the Milestone 2 adapter
make grpo
make comparison SFT=sft-... GRPO=grpo-...   # substitute the printed IDs
```

For offline verification, run `uv run python scripts/audit.py results/milestone-3/dev`
and `uv run python scripts/diagnose.py`. The latter checks training targets and rewards,
computes paired public differences, and separates tile errors by boundary crossings.
Regenerate the figure with `uv run scripts/plot_comparison.py`.

## Handoff for the next controlled experiments

- Compare 2×2 and 3×3 normal tiling at 252 px per crop, holding model and scene IDs
  fixed. A grid boundary intersects a bounding box in 122/200 scenes at 2×2 and
  165/200 at 3×3; the latter has no intact examples above count six. Report this
  imbalance alongside any border analysis.
- Compare exact reward with half credit for an error of one, using the same initial
  weights, scene order, sampling settings and learning rate. Always score exact answers.
- For count-range extrapolation compare SFT on 1–5 against a **size-matched** 1–10
  training subset, 1,000 unique examples each. Score both the lower and upper ranges.
- Repeat main training with seeds 42 and 43, preserving scene seed 317. Use seed 41 for
  the full five-way comparison and repeat the primary full-image methods across seeds.
  Freeze all settings before scoring `test`, `ood_count` and `ood_style`.

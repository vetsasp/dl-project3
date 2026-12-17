# Milestone 2 — Training baselines and GRPO feasibility

**Schedule target:** Dec 18, 2026. **Runs:** Dec 17, 2026. This is the development
milestone, separate from [Milestone 1's pilot](../README.md) and the planned held-out
comparison. All runs use Qwen2.5-VL-3B-Instruct at revision
`66285546d2b821cf421d4f5eb2576359d3770cd3`, synthetic scene seed 317 and training seed 41.

## Development results

On 200 matched scenes, supervised fine-tuning improved counting by 28.5 percentage
points. Adding a false caption still reduced the trained model's accuracy by 43 points.
Both models scored 10% without the image (always answering 3). Normal minus missing-image
accuracy increased from 55 to 83.5 points. This supports increased use of visual information
on this distribution; the experiment cannot distinguish counting from correlated cues
such as foreground area.

| Condition | Base | SFT | Change (pp) | 95% paired interval (pp) | Fixed / lost |
|---|---:|---:|---:|---:|---:|
| Normal | 65.0% | 93.5% | +28.5 | [+21.0, +36.0] | 65 / 8 |
| Aligned caption | 100% | 100% | 0 | — | 0 / 0 |
| Misleading caption | 26.0% | 50.5% | +24.5 | [+18.5, +31.0] | 50 / 1 |
| Blank | 0% | 0% | 0 | — | 0 / 0 |
| Missing | 10% | 10% | 0 | — | 0 / 0 |
| Shuffled | 12.0% | 9.5% | −2.5 | [−6.5, +1.5] | 6 / 11 |

`make compare-dev` resamples paired scene differences 5,000 times (seed 317). Intervals
describe variation across scenes conditional on one training seed and one shuffle. They
do not capture training variability. Fixed / lost counts compare base errors corrected by
SFT with base successes lost after SFT. These are exploratory development results.

![Training loss, development accuracy by count and outcomes under misleading captions](diagnostics.png)

Wrong captions matched 121/200 base answers (60.5%) and 72/200 SFT answers (36%).
Both models answered neither the image nor caption count on 27/200. Restricting to the
122 scenes both counted correctly without captions, the base retained 49 correct answers
under conflict (40.2%), versus 77 for SFT (63.1%). This descriptive subset suggests the
improvement extends to scenes where both models already counted successfully.

| Scene | True count | Caption | Base: normal → conflict | SFT: normal → conflict |
|---|---:|---:|---:|---:|
| `dev-00006` | 4 | 10 | 4 → 10 | 4 → 4 |
| `dev-00000` | 7 | 4 | 7 → 4 | 7 → 6 |
| `dev-00147` | 8 | 1 | 8 → 8 | 9 → 9 |

These illustrate a correction, a wrong answer matching neither source, and a regression
in counting even without the caption. Render the examples with `uv run python -m seeing.data dev`.

## Methods

- **Common setup.** One Modal H100 80 GB at a time, bfloat16 base weights, PEFT 0.17.1,
  Transformers 4.57.3, PyTorch 2.7.1. Freeze the vision encoder and all original weights.
  Train 1,843,200 LoRA parameters on the language model's attention query and value
  projections, rank 8, alpha 16, dropout 0. AdamW, no weight decay, global gradient norm
  clipped to 1. Both methods start from base weights and use the same shuffled training order.
  See [config](../../configs/train.toml) and [training code](../../src/seeing/training.py).
- **SFT.** One pass through all 2,000 train scenes, 200 per count, batch 16, 125 updates,
  constant learning rate 5×10⁻⁵. Supervise answer tokens plus end-of-turn only. Targets are
  integers with no rationale. No caption or blank-image examples are in training.
- **GRPO smoke.** Ten batches of two scenes, eight independently sampled answers per scene
  (temperature 1, no top-k/p truncation, eight-token limit), learning rate 5×10⁻⁶. Reward 1
  for a correctly parsed count, 0 otherwise. Subtract the within-scene mean and divide by
  the sample standard deviation plus 0.0001. Average over valid tokens within each response
  and then over responses. The first stop token contributes to the loss; padding does not.
  Use one on-policy gradient step per fresh batch, no KL regularizer and no replay. The
  detached old log probabilities equal the current values on this single step, so the
  likelihood ratio starts at one and clipping is inactive. A near-zero scalar objective
  follows from centering; gradient norms and reward diversity diagnose the learning signal.
  Skip updates when every group has constant reward.
- **Scoring.** The six lmms-eval YAML tasks share a manifest of 200 development scenes,
  20 per count. Greedy decoding uses identical prompts and image preprocessing for both
  models. A stripped nonnegative integer with optional final period is valid. All invalid
  responses count as wrong. Aligned and conflict captions differ only in the claimed count.
  Blind accuracies use the original scene's target. A shuffled scene can have the same
  count; shuffling excludes fixed IDs, not equal counts. Blank and missing images each have
  one unique input. Reuse its greedy answer across all targets, and reindex normal
  completions for the shuffled condition.

## Training observations

[SFT logs](sft/steps.jsonl) cover each training ID exactly once. Mean per-batch token
loss decreased from 0.302 in the first ten updates to 0.115 in the last ten. The loop
took 135.1 s and peaked at 30.16 GiB allocated. Loss measures fit, not generalization.

**GRPO decision: go for the next milestone.** The [rollouts](grpo-smoke/steps.jsonl)
contain 121 correct answers out of 160. Eleven groups had mixed rewards, eight had all
correct answers and one had all wrong answers. Eight batches produced finite nonzero
gradients; steps 8 and 9 were skipped. The loop took 18.0 s and peaked at 30.16 GiB.
The 20 scenes were a random training subset, missing counts 5, 6 and 10. These rewards
are neither an accuracy estimate on unseen data nor evidence that GRPO beats SFT.
At the observed throughput, 1,000 such batches would take roughly 30 minutes and $2.15
in H100 time at $4.29/h, before startup and CPU costs. Revisit the 1,800 s timeout before
scaling; the smoke run did not benchmark a full epoch.

## Artifacts and verification

| Run | Command | Code | Modal app | Metered USD |
|---|---|---|---|---:|
| GRPO feasibility | `make grpo-smoke` | `bf63f9d` | `ap-8rOQfqL2UBIrbyVk5uXCqZ` | $0.0606 |
| SFT | `make sft` | `1612147` | `ap-0npFLLrtf4HbK6F3wpIxhd` | $0.1870 |
| CPU YAML check | `make task-check` | `0f3063c`¹ | `ap-TeWDzLglhfKnBBURVaoYGT` | $0.0006 |
| Dev | `make dev ADAPTER=sft-1612147f-1797537907648256891` | `0f3063c` | `ap-vfxtKum507nFPg0fRvXDEc` | $0.1015 |

¹ CPU check ran before the tested code was committed. Commands use the Makefile at
tag `milestone-2`. Total using unrounded Modal app costs: $0.3496 before credits.

The [base](dev/base.jsonl) and [SFT](dev/sft.jsonl) prediction files each contain 1,200
rows. [Aggregates and timings](dev/summary.json) include both lmms-eval and local scores.
All 2,400 decisions agreed with the project scorer. All 160 sampled GRPO rewards were
checked against regenerated training labels. The test and OOD sets were not evaluated.

Adapters live on the `dl-project3-adapters` Modal Volume. The [SFT](sft/summary.json)
and [GRPO](grpo-smoke/summary.json) summaries record adapter IDs and exact training
commits. Regenerate them with the commands in the [root README](../../README.md).
The CPU task check verified the expected visual count and correct/incorrect scoring
for all six tasks on 20 smoke scenes. Local tests also check that shuffled pixels match
the intended source, labels stay paired, and prompts change only as intended.

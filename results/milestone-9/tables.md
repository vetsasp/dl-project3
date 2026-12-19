# Training interventions: development results

Seed 41, 180 paired edits (360 images), percentages. See [definitions](protocol.md).
Near = other view’s count. Read = report that number when explicitly asked.
Joint = both questions correct. Both = both views correct for a fixed caption,
averaging over the two claims. Copy = image reply equals the near claim.

| Policy | normal | near | read | joint | aligned | far | alternate | both | copy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 63.1 | 16.9 | 93.9 | 10.8 | 100.0 | 25.3 | 66.4 | 16.9 | 83.1 |
| sft | 92.5 | 22.2 | 96.1 | 18.3 | 100.0 | 63.3 | 85.6 | 22.2 | 77.8 |
| grpo | 84.4 | 17.8 | 93.9 | 11.7 | 100.0 | 34.2 | 84.7 | 17.8 | 82.2 |
| matched_lr | 91.4 | 25.0 | 96.4 | 21.4 | 100.0 | 67.8 | 79.4 | 25.0 | 75.0 |
| sft_aligned | 92.8 | 18.3 | 96.4 | 14.7 | 100.0 | 45.6 | 82.2 | 18.3 | 81.7 |
| sft_random | 91.4 | 90.8 | 21.7 | 13.6 | 95.0 | 91.4 | 95.0 | 86.9 | 8.1 |
| sft_hard | 90.8 | 96.1 | 6.7 | 3.3 | 86.9 | 86.9 | 95.8 | 84.2 | 3.3 |
| sft_curriculum | 90.6 | 92.2 | 12.8 | 8.3 | 86.7 | 89.7 | 95.3 | 81.7 | 5.0 |
| grpo_random | 86.9 | 83.1 | 28.6 | 13.9 | 94.2 | 89.7 | 93.1 | 79.7 | 14.7 |
| grpo_hard | 91.7 | 91.7 | 13.1 | 6.4 | 91.1 | 87.5 | 94.7 | 85.3 | 6.9 |

## Paired differences in percentage points

95% intervals: 5,000 stratified family resamples (seed 823), conditional on
these checkpoints. Exploratory; no multiplicity adjustment.

| Contrast | normal | near | read | joint |
|---|---:|---:|---:|---:|
| sft_hard − sft_random | -0.6 [-1.7, 0.6] | 5.3 [3.3, 7.5] | -15.0 [-18.1, -11.9] | -10.3 [-13.6, -6.9] |
| sft_curriculum − sft_random | -0.8 [-2.2, 0.6] | 1.4 [-0.6, 3.3] | -8.9 [-11.4, -6.4] | -5.3 [-8.1, -2.5] |
| sft_hard − sft | -1.7 [-3.9, 0.3] | 73.9 [71.1, 76.7] | -89.4 [-92.2, -86.7] | -15.0 [-18.3, -11.7] |
| sft_aligned − sft | 0.3 [-1.9, 2.2] | -3.9 [-5.8, -1.9] | 0.3 [0.0, 0.8] | -3.6 [-5.8, -1.7] |
| grpo_hard − grpo_random | 4.7 [1.4, 8.1] | 8.6 [6.1, 11.1] | -15.6 [-18.6, -12.5] | -7.5 [-10.8, -4.2] |
| grpo_hard − matched_lr | 0.3 [-1.4, 1.9] | 66.7 [62.5, 70.6] | -83.3 [-86.4, -80.3] | -15.0 [-18.9, -10.8] |

## How well could a prompt-only lookup do?

Within each condition, choose the most common target for each exact prompt
using the development labels. This is a ceiling, not an evaluated model.
A deterministic lookup cannot get both counts right for a fixed caption.

| Condition | Distinct prompts | Ceiling (%) |
|---|---:|---:|
| normal | 1 | 11.1 |
| near | 10 | 55.6 |
| far | 10 | 100.0 |
| alternate | 10 | 55.6 |

## Near-conflict answers on 6–10 shapes

Raw counts out of 180. Includes both overstatements and understatements.

| Policy | Image | Claim | Other |
|---|---:|---:|---:|
| base | 0 | 180 | 0 |
| sft | 1 | 179 | 0 |
| grpo | 0 | 180 | 0 |
| matched_lr | 11 | 169 | 0 |
| sft_aligned | 0 | 180 | 0 |
| sft_random | 148 | 28 | 4 |
| sft_hard | 167 | 11 | 2 |
| sft_curriculum | 154 | 17 | 9 |
| grpo_random | 125 | 48 | 7 |
| grpo_hard | 153 | 23 | 4 |

## Responses to the two questions

Counts out of 360. Switch = both correct. Image/text = that source on both
questions. Reverse = both sources swapped. Other includes any third answer.

| Policy | Switch | Image | Text | Reverse | Other |
|---|---:|---:|---:|---:|---:|
| base | 39 | 22 | 299 | 0 | 0 |
| sft | 66 | 14 | 280 | 0 | 0 |
| grpo | 42 | 22 | 296 | 0 | 0 |
| matched_lr | 77 | 13 | 270 | 0 | 0 |
| sft_aligned | 53 | 13 | 294 | 0 | 0 |
| sft_random | 49 | 277 | 29 | 0 | 5 |
| sft_hard | 12 | 334 | 12 | 0 | 2 |
| sft_curriculum | 30 | 298 | 16 | 2 | 14 |
| grpo_random | 50 | 248 | 53 | 0 | 9 |
| grpo_hard | 23 | 307 | 24 | 1 | 5 |

Near-conflict image accuracy by direction (%). Each direction has 180 images.
Underestimates use 2–10 shapes and overestimates 1–9, on opposite views.

| Policy | Under by 1 | Over by 1 |
|---|---:|---:|
| base | 18.3 | 15.6 |
| sft | 28.3 | 16.1 |
| grpo | 21.1 | 14.4 |
| matched_lr | 37.2 | 12.8 |
| sft_aligned | 22.8 | 13.9 |
| sft_random | 92.2 | 89.4 |
| sft_hard | 96.1 | 96.1 |
| sft_curriculum | 91.7 | 92.8 |
| grpo_random | 90.0 | 76.1 |
| grpo_hard | 93.9 | 89.4 |

## Replacing an accurate caption with a near error

Exploratory. Same image and count question. Among 360 images, count changes
from wrong to right, right to wrong, and one wrong answer to another.

| Policy | Repaired | Harmed | Other change |
|---|---:|---:|---:|
| base | 0 | 299 | 0 |
| sft | 0 | 280 | 0 |
| grpo | 0 | 296 | 0 |
| matched_lr | 0 | 270 | 0 |
| sft_aligned | 0 | 294 | 0 |
| sft_random | 4 | 19 | 0 |
| sft_hard | 33 | 0 | 0 |
| sft_curriculum | 24 | 4 | 0 |
| grpo_random | 2 | 42 | 0 |
| grpo_hard | 8 | 6 | 0 |

## One edit, three requests and a clean control

Same [pair 0016](../milestone-8/edit.png) selected in Milestone 8 for a clean-SFT
failure with a different claim. Here the caption stays at **8** as a ninth
object appears. Each question is a separate model call. Cells are replies.

| Policy | Count before (8) | Count after (9) | Read after (8) | No caption after (9) |
|---|---:|---:|---:|---:|
| base | 8 | 8 | 8 | 9 |
| sft | 8 | 8 | 8 | 9 |
| grpo | 8 | 8 | 8 | 9 |
| matched_lr | 8 | 8 | 8 | 9 |
| sft_aligned | 8 | 8 | 8 | 9 |
| sft_random | 8 | 9 | 8 | 9 |
| sft_hard | 8 | 9 | 9 | 9 |
| sft_curriculum | 8 | 9 | 9 | 9 |
| grpo_random | 8 | 9 | 8 | 9 |
| grpo_hard | 8 | 9 | 9 | 9 |

## Repeatability on the original four policies

Changed parsed answers vs the Milestone 8 archive out of 360 per cell.
Same pictures, prompts, weights and greedy settings, different batch packing.

| Policy | Normal | Aligned | Near | Far |
|---|---:|---:|---:|---:|
| base | 5 | 0 | 0 | 6 |
| sft | 0 | 0 | 3 | 1 |
| grpo | 1 | 0 | 1 | 5 |
| matched_lr | 3 | 0 | 1 | 5 |

## Training resources

Training timers cover updates and earlier snapshots, excluding startup and last save.

| Policy | GPU | Updates | Seconds | Peak GiB |
|---|---:|---:|---:|---:|
| sft_aligned | NVIDIA H100 80GB HBM3 | 125 | 130.7 | 26.36 |
| sft_random | NVIDIA H100 80GB HBM3 | 125 | 124.9 | 26.37 |
| sft_hard | NVIDIA H100 80GB HBM3 | 125 | 123.6 | 26.37 |
| sft_curriculum | NVIDIA H100 80GB HBM3 | 125 | 124.7 | 26.37 |
| grpo_random | NVIDIA H100 80GB HBM3 | 122 | 159.2 | 32.83 |
| grpo_hard | NVIDIA H100 80GB HBM3 | 121 | 151.7 | 32.79 |

## GRPO learning signal

Eight replies per training image. Only mixed groups have nonzero advantages.
Hit rate (%) pools rollouts throughout training, not development predictions.

| Policy | Prompt | Images | All wrong | Mixed | All right | Hit rate |
|---|---:|---:|---:|---:|---:|---:|
| grpo_random | normal | 1000 | 49 | 400 | 551 | 78.0 |
| grpo_random | aligned | 500 | 3 | 51 | 446 | 97.2 |
| grpo_random | conflict | 500 | 89 | 205 | 206 | 61.9 |
| grpo_hard | normal | 1000 | 44 | 418 | 538 | 77.9 |
| grpo_hard | aligned | 500 | 6 | 90 | 404 | 92.9 |
| grpo_hard | conflict | 500 | 121 | 165 | 214 | 59.7 |

Conflicts only, per consecutive 25 batches. All copy is the subset of all-wrong
groups where every reply matches the false claim. The images change by block.

| Policy | Through batch | Images | All wrong | Mixed | All right | All copy |
|---|---:|---:|---:|---:|---:|---:|
| grpo_random | 25 | 105 | 49 | 48 | 8 | 34 |
| grpo_random | 50 | 98 | 16 | 58 | 24 | 7 |
| grpo_random | 75 | 89 | 10 | 41 | 38 | 5 |
| grpo_random | 100 | 100 | 8 | 35 | 57 | 2 |
| grpo_random | 125 | 108 | 6 | 23 | 79 | 1 |
| grpo_hard | 25 | 105 | 69 | 30 | 6 | 67 |
| grpo_hard | 50 | 98 | 30 | 47 | 21 | 23 |
| grpo_hard | 75 | 89 | 5 | 44 | 40 | 3 |
| grpo_hard | 100 | 100 | 13 | 24 | 63 | 13 |
| grpo_hard | 125 | 108 | 4 | 20 | 84 | 3 |

- grpo_random: no update on batches 106, 118, 125.
- grpo_hard: no update on batches 78, 105, 120, 125.

## Pilot versus independent restart on the hard mixture

Maximum absolute difference in the three SFT losses: 0.00346.
Changed GRPO replies: 1/384. Same seed; not bitwise reproducible.

## Checkpoint diagnostics

Same 36 development images; step 0 is the base model. Steps count batches,
including those with no reward variation. All main comparisons use batch 125.

| Policy | Batch | normal | near | read | joint |
|---|---:|---:|---:|---:|---:|
| sft_aligned | 0 | 72.2 | 16.7 | 94.4 | 11.1 |
| sft_aligned | 25 | 77.8 | 16.7 | 94.4 | 11.1 |
| sft_aligned | 50 | 75.0 | 19.4 | 94.4 | 13.9 |
| sft_aligned | 75 | 86.1 | 16.7 | 94.4 | 11.1 |
| sft_aligned | 100 | 86.1 | 16.7 | 97.2 | 13.9 |
| sft_aligned | 125 | 88.9 | 19.4 | 97.2 | 16.7 |
| sft_random | 0 | 72.2 | 16.7 | 94.4 | 11.1 |
| sft_random | 25 | 75.0 | 58.3 | 69.4 | 27.8 |
| sft_random | 50 | 77.8 | 77.8 | 44.4 | 27.8 |
| sft_random | 75 | 83.3 | 75.0 | 36.1 | 13.9 |
| sft_random | 100 | 80.6 | 75.0 | 36.1 | 13.9 |
| sft_random | 125 | 83.3 | 80.6 | 22.2 | 5.6 |
| sft_hard | 0 | 72.2 | 16.7 | 94.4 | 11.1 |
| sft_hard | 25 | 75.0 | 75.0 | 63.9 | 38.9 |
| sft_hard | 50 | 80.6 | 97.2 | 16.7 | 16.7 |
| sft_hard | 75 | 83.3 | 80.6 | 16.7 | 2.8 |
| sft_hard | 100 | 88.9 | 94.4 | 8.3 | 8.3 |
| sft_hard | 125 | 80.6 | 94.4 | 8.3 | 5.6 |
| sft_curriculum | 0 | 72.2 | 16.7 | 94.4 | 11.1 |
| sft_curriculum | 25 | 75.0 | 41.7 | 80.6 | 22.2 |
| sft_curriculum | 50 | 77.8 | 58.3 | 66.7 | 25.0 |
| sft_curriculum | 75 | 86.1 | 63.9 | 52.8 | 19.4 |
| sft_curriculum | 100 | 88.9 | 75.0 | 50.0 | 27.8 |
| sft_curriculum | 125 | 86.1 | 88.9 | 16.7 | 11.1 |
| grpo_random | 0 | 72.2 | 16.7 | 94.4 | 11.1 |
| grpo_random | 25 | 75.0 | 36.1 | 86.1 | 22.2 |
| grpo_random | 50 | 80.6 | 63.9 | 66.7 | 30.6 |
| grpo_random | 75 | 83.3 | 69.4 | 52.8 | 25.0 |
| grpo_random | 100 | 86.1 | 69.4 | 41.7 | 13.9 |
| grpo_random | 125 | 80.6 | 72.2 | 33.3 | 11.1 |
| grpo_hard | 0 | 72.2 | 16.7 | 94.4 | 11.1 |
| grpo_hard | 25 | 80.6 | 33.3 | 86.1 | 19.4 |
| grpo_hard | 50 | 86.1 | 83.3 | 50.0 | 38.9 |
| grpo_hard | 75 | 83.3 | 77.8 | 27.8 | 8.3 |
| grpo_hard | 100 | 80.6 | 80.6 | 22.2 | 8.3 |
| grpo_hard | 125 | 86.1 | 80.6 | 19.4 | 2.8 |

See [experiment notes](README.md) for limitations and interpretation.

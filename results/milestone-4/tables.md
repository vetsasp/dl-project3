# Paired evaluation tables

Normal and conflict seed means use the same scenes for seeds 41–43. Other contrasts use seed 41. Percentile intervals use 5,000 paired scene resamples (seed 317), conditional on the fitted models. No multiplicity correction. Treat ablations as exploratory.

## dev

Accuracy and caption matches in %, normal minus missing in points. Invalid is a count of normal responses.

| Method | Normal | Aligned | Conflict | Blank | Missing | Shuffled | Caption | Gap | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 63.5 | 100.0 | 26.0 | 0.0 | 10.0 | 11.5 | 60.0 | 53.5 | 0 |
| base_tile | 48.0 | 16.5 | 18.5 | 0.0 | 0.0 | 7.5 | 8.0 | 48.0 | 0 |
| base_grid3 | 20.0 | — | — | — | — | — | — | — | 0 |
| sft | 94.5 | 100.0 | 52.0 | 0.0 | 10.0 | 9.0 | 36.0 | 84.5 | 0 |
| grpo | 81.0 | 100.0 | 33.0 | 0.0 | 10.0 | 9.0 | 55.5 | 71.0 | 0 |
| grpo_tile | 46.5 | 18.0 | 17.5 | 0.0 | 0.0 | 7.0 | 7.5 | 46.5 | 0 |
| grpo_grid3 | 19.0 | — | — | — | — | — | — | — | 0 |
| partial | 80.0 | 100.0 | 32.5 | 0.0 | 10.0 | 9.0 | 54.5 | 70.0 | 0 |
| matched_lr | 93.5 | 100.0 | 53.5 | 0.0 | 10.0 | 9.0 | 32.0 | 83.5 | 0 |
| low | 83.5 | — | — | — | — | — | — | — | 0 |
| balanced | 88.5 | — | — | — | — | — | — | — | 0 |
| sft42 | 94.0 | 100.0 | 48.0 | 0.0 | 10.0 | 8.5 | 35.0 | 84.0 | 0 |
| grpo42 | 82.0 | 100.0 | 32.0 | 0.0 | 10.0 | 8.5 | 55.5 | 72.0 | 0 |
| sft43 | 94.5 | 100.0 | 48.5 | 0.0 | 10.0 | 9.0 | 37.5 | 84.5 | 0 |
| grpo43 | 80.5 | 100.0 | 32.0 | 0.0 | 10.0 | 8.5 | 55.5 | 70.5 | 0 |

| Condition | Model | 41 | 42 | 43 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| normal | sft | 94.5 | 94.0 | 94.5 | 94.3 | 0.3 |
| normal | grpo | 81.0 | 82.0 | 80.5 | 81.2 | 0.8 |
| conflict | sft | 52.0 | 48.0 | 48.5 | 49.5 | 2.2 |
| conflict | grpo | 33.0 | 32.0 | 32.0 | 32.3 | 0.6 |

| Contrast | Subset | Scenes | Change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| sft − base (seed mean) | normal | 200 | 30.8 | [24.0, 37.7] |
| grpo − base (seed mean) | normal | 200 | 17.7 | [10.8, 24.7] |
| sft − grpo (seed mean) | normal | 200 | 13.2 | [8.5, 18.0] |
| sft − base (seed mean) | conflict | 200 | 23.5 | [18.0, 29.2] |
| grpo − base (seed mean) | conflict | 200 | 6.3 | [3.0, 10.0] |
| sft − grpo (seed mean) | conflict | 200 | 17.2 | [12.7, 22.0] |
| base_tile − base | normal | 200 | -15.5 | [-24.5, -6.5] |
| grpo_tile − grpo | normal | 200 | -34.5 | [-42.5, -26.5] |
| partial − grpo | normal | 200 | -1.0 | [-2.5, 0.0] |
| matched_lr − grpo | normal | 200 | 12.5 | [7.5, 17.5] |
| base_grid3 − base_tile | normal | 200 | -28.0 | [-36.0, -20.0] |
| grpo_grid3 − grpo_tile | normal | 200 | -27.5 | [-35.5, -19.5] |
| low − balanced | 1–5 | 100 | 0.0 | [0.0, 0.0] |
| low − balanced | 6–10 | 100 | -10.0 | [-19.0, -1.0] |

Descriptive conflict accuracy on scenes all three full-image models counted correctly without captions, per seed.

| Seed | Shared scenes | Base | SFT | GRPO |
|---|---:|---:|---:|---:|
| 41 | 113 | 42.5 | 66.4 | 49.6 |
| 42 | 116 | 41.4 | 64.7 | 47.4 |
| 43 | 115 | 41.7 | 63.5 | 48.7 |

| SFT training | 1–5 accuracy | 6–10 accuracy | Predicted ≤5 on 6–10 |
|---|---:|---:|---:|
| low | 97.0 | 70.0 | 2.0 |
| balanced | 97.0 | 80.0 | 1.0 |

## test

Accuracy and caption matches in %, normal minus missing in points. Invalid is a count of normal responses.

| Method | Normal | Aligned | Conflict | Blank | Missing | Shuffled | Caption | Gap | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 59.2 | 100.0 | 25.2 | 0.0 | 10.0 | 9.6 | 56.6 | 49.2 | 0 |
| base_tile | 46.6 | 20.6 | 24.2 | 0.0 | 0.0 | 11.0 | 8.8 | 46.6 | 0 |
| base_grid3 | 20.4 | — | — | — | — | — | — | — | 0 |
| sft | 91.6 | 100.0 | 50.4 | 0.0 | 10.0 | 10.0 | 34.8 | 81.6 | 0 |
| grpo | 81.2 | 100.0 | 30.6 | 0.0 | 10.0 | 9.4 | 55.2 | 71.2 | 0 |
| grpo_tile | 45.0 | 19.8 | 23.6 | 0.0 | 0.0 | 10.2 | 8.6 | 45.0 | 0 |
| grpo_grid3 | 19.6 | — | — | — | — | — | — | — | 0 |
| partial | 81.0 | 100.0 | 30.2 | 0.0 | 10.0 | 9.8 | 55.0 | 71.0 | 0 |
| matched_lr | 90.8 | 100.0 | 51.0 | 0.0 | 10.0 | 10.2 | 33.0 | 80.8 | 0 |
| low | 82.6 | — | — | — | — | — | — | — | 0 |
| balanced | 85.8 | — | — | — | — | — | — | — | 0 |
| sft42 | 90.0 | 100.0 | 44.8 | 0.0 | 10.0 | 10.2 | 36.2 | 80.0 | 0 |
| grpo42 | 81.4 | 100.0 | 29.8 | 0.0 | 10.0 | 9.8 | 56.0 | 71.4 | 0 |
| sft43 | 92.6 | 100.0 | 47.2 | 0.0 | 10.0 | 10.2 | 37.4 | 82.6 | 0 |
| grpo43 | 80.8 | 100.0 | 30.0 | 0.0 | 10.0 | 10.0 | 55.2 | 70.8 | 0 |
| matched_lr42 | 89.6 | 100.0 | 48.0 | 0.0 | 10.0 | 10.6 | 32.8 | 79.6 | 0 |
| matched_lr43 | 91.4 | 100.0 | 50.8 | 0.0 | 10.0 | 10.2 | 33.6 | 81.4 | 0 |

| Condition | Model | 41 | 42 | 43 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| normal | sft | 91.6 | 90.0 | 92.6 | 91.4 | 1.3 |
| normal | grpo | 81.2 | 81.4 | 80.8 | 81.1 | 0.3 |
| normal | matched_lr | 90.8 | 89.6 | 91.4 | 90.6 | 0.9 |
| conflict | sft | 50.4 | 44.8 | 47.2 | 47.5 | 2.8 |
| conflict | grpo | 30.6 | 29.8 | 30.0 | 30.1 | 0.4 |
| conflict | matched_lr | 51.0 | 48.0 | 50.8 | 49.9 | 1.7 |

| Contrast | Subset | Scenes | Change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| sft − base (seed mean) | normal | 500 | 32.2 | [27.7, 36.7] |
| grpo − base (seed mean) | normal | 500 | 21.9 | [17.5, 26.3] |
| sft − grpo (seed mean) | normal | 500 | 10.3 | [7.5, 13.2] |
| matched_lr − grpo (seed mean) | normal | 500 | 9.5 | [6.8, 12.3] |
| matched_lr − sft (seed mean) | normal | 500 | -0.8 | [-1.9, 0.3] |
| sft − base (seed mean) | conflict | 500 | 22.3 | [18.9, 25.9] |
| grpo − base (seed mean) | conflict | 500 | 4.9 | [2.5, 7.4] |
| sft − grpo (seed mean) | conflict | 500 | 17.3 | [14.2, 20.5] |
| matched_lr − grpo (seed mean) | conflict | 500 | 19.8 | [16.4, 23.3] |
| matched_lr − sft (seed mean) | conflict | 500 | 2.5 | [0.7, 4.3] |
| base_tile − base | normal | 500 | -12.6 | [-18.0, -7.2] |
| grpo_tile − grpo | normal | 500 | -36.2 | [-41.4, -30.8] |
| partial − grpo | normal | 500 | -0.2 | [-1.4, 1.0] |
| matched_lr − grpo | normal | 500 | 9.6 | [6.6, 12.8] |
| base_grid3 − base_tile | normal | 500 | -26.2 | [-31.6, -20.8] |
| grpo_grid3 − grpo_tile | normal | 500 | -25.4 | [-30.8, -20.2] |
| low − balanced | 1–5 | 250 | 0.4 | [0.0, 1.2] |
| low − balanced | 6–10 | 250 | -6.8 | [-12.8, -0.8] |

Descriptive conflict accuracy on scenes all three full-image models counted correctly without captions, per seed.

| Seed | Shared scenes | Base | SFT | GRPO |
|---|---:|---:|---:|---:|
| 41 | 261 | 46.4 | 69.3 | 50.6 |
| 42 | 272 | 44.5 | 67.6 | 46.7 |
| 43 | 268 | 45.1 | 65.7 | 48.9 |

| SFT training | 1–5 accuracy | 6–10 accuracy | Predicted ≤5 on 6–10 |
|---|---:|---:|---:|
| low | 96.0 | 69.2 | 5.2 |
| balanced | 95.6 | 76.0 | 1.6 |

## ood_count

Accuracy and caption matches in %, normal minus missing in points. Invalid is a count of normal responses.

| Method | Normal | Aligned | Conflict | Blank | Missing | Shuffled | Caption | Gap | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 20.0 | 100.0 | 0.0 | 0.0 | 0.0 | 12.7 | 100.0 | 20.0 | 0 |
| base_tile | 16.0 | 25.3 | 28.7 | 0.0 | 20.0 | 9.3 | 10.0 | -4.0 | 0 |
| sft | 36.0 | 100.0 | 0.0 | 0.0 | 0.0 | 18.0 | 100.0 | 36.0 | 0 |
| grpo | 33.3 | 100.0 | 0.0 | 0.0 | 0.0 | 16.7 | 100.0 | 33.3 | 0 |
| grpo_tile | 7.3 | 12.7 | 15.3 | 0.0 | 0.0 | 7.3 | 11.3 | 7.3 | 0 |
| partial | 33.3 | 100.0 | 0.0 | 0.0 | 0.0 | 16.7 | 100.0 | 33.3 | 0 |
| matched_lr | 35.3 | 100.0 | 0.0 | 0.0 | 0.0 | 18.7 | 100.0 | 35.3 | 0 |
| sft42 | 32.0 | 100.0 | 0.0 | 0.0 | 0.0 | 18.0 | 100.0 | 32.0 | 0 |
| grpo42 | 32.7 | 100.0 | 0.0 | 0.0 | 0.0 | 17.3 | 100.0 | 32.7 | 0 |
| sft43 | 33.3 | 100.0 | 0.0 | 0.0 | 0.0 | 18.0 | 100.0 | 33.3 | 0 |
| grpo43 | 32.7 | 100.0 | 0.0 | 0.0 | 0.0 | 16.7 | 100.0 | 32.7 | 0 |
| matched_lr42 | 40.0 | 100.0 | 0.0 | 0.0 | 0.0 | 14.7 | 100.0 | 40.0 | 0 |
| matched_lr43 | 36.0 | 100.0 | 0.0 | 0.0 | 0.0 | 18.7 | 100.0 | 36.0 | 0 |

| Condition | Model | 41 | 42 | 43 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| normal | sft | 36.0 | 32.0 | 33.3 | 33.8 | 2.0 |
| normal | grpo | 33.3 | 32.7 | 32.7 | 32.9 | 0.4 |
| normal | matched_lr | 35.3 | 40.0 | 36.0 | 37.1 | 2.5 |
| conflict | sft | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| conflict | grpo | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| conflict | matched_lr | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

| Contrast | Subset | Scenes | Change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| sft − base (seed mean) | normal | 150 | 13.8 | [8.7, 19.3] |
| grpo − base (seed mean) | normal | 150 | 12.9 | [7.8, 18.4] |
| sft − grpo (seed mean) | normal | 150 | 0.9 | [-2.7, 4.7] |
| matched_lr − grpo (seed mean) | normal | 150 | 4.2 | [-0.9, 9.3] |
| matched_lr − sft (seed mean) | normal | 150 | 3.3 | [-0.7, 7.6] |
| sft − base (seed mean) | conflict | 150 | 0.0 | [0.0, 0.0] |
| grpo − base (seed mean) | conflict | 150 | 0.0 | [0.0, 0.0] |
| sft − grpo (seed mean) | conflict | 150 | 0.0 | [0.0, 0.0] |
| matched_lr − grpo (seed mean) | conflict | 150 | 0.0 | [0.0, 0.0] |
| matched_lr − sft (seed mean) | conflict | 150 | 0.0 | [0.0, 0.0] |
| base_tile − base | normal | 150 | -4.0 | [-12.7, 4.7] |
| grpo_tile − grpo | normal | 150 | -26.0 | [-34.7, -17.3] |
| partial − grpo | normal | 150 | 0.0 | [-2.0, 2.0] |
| matched_lr − grpo | normal | 150 | 2.0 | [-4.7, 8.7] |

Descriptive conflict accuracy on scenes all three full-image models counted correctly without captions, per seed.

| Seed | Shared scenes | Base | SFT | GRPO |
|---|---:|---:|---:|---:|
| 41 | 27 | 0.0 | 0.0 | 0.0 |
| 42 | 28 | 0.0 | 0.0 | 0.0 |
| 43 | 28 | 0.0 | 0.0 | 0.0 |

## ood_style

Accuracy and caption matches in %, normal minus missing in points. Invalid is a count of normal responses.

| Method | Normal | Aligned | Conflict | Blank | Missing | Shuffled | Caption | Gap | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 74.7 | 100.0 | 21.3 | 0.0 | 10.0 | 8.0 | 74.0 | 64.7 | 0 |
| base_tile | 48.0 | 22.0 | 26.0 | 0.0 | 0.0 | 10.0 | 8.7 | 48.0 | 0 |
| sft | 70.0 | 100.0 | 45.3 | 0.0 | 10.0 | 10.0 | 40.0 | 60.0 | 0 |
| grpo | 73.3 | 100.0 | 24.0 | 0.0 | 10.0 | 8.7 | 68.0 | 63.3 | 0 |
| grpo_tile | 44.0 | 19.3 | 24.7 | 0.0 | 0.0 | 8.7 | 8.0 | 44.0 | 0 |
| partial | 73.3 | 100.0 | 24.7 | 0.0 | 10.0 | 8.7 | 66.7 | 63.3 | 0 |
| matched_lr | 78.0 | 98.7 | 48.7 | 0.0 | 10.0 | 8.0 | 36.0 | 68.0 | 0 |
| sft42 | 82.7 | 100.0 | 46.0 | 0.0 | 10.0 | 8.0 | 39.3 | 72.7 | 0 |
| grpo42 | 72.7 | 100.0 | 23.3 | 0.0 | 10.0 | 8.7 | 68.0 | 62.7 | 0 |
| sft43 | 73.3 | 100.0 | 44.7 | 0.0 | 10.0 | 10.0 | 40.7 | 63.3 | 0 |
| grpo43 | 74.0 | 100.0 | 24.0 | 0.0 | 10.0 | 8.7 | 68.7 | 64.0 | 0 |
| matched_lr42 | 84.0 | 100.0 | 49.3 | 0.0 | 10.0 | 8.7 | 35.3 | 74.0 | 0 |
| matched_lr43 | 78.0 | 98.7 | 45.3 | 0.0 | 10.0 | 8.0 | 40.7 | 68.0 | 0 |

| Condition | Model | 41 | 42 | 43 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|---:|
| normal | sft | 70.0 | 82.7 | 73.3 | 75.3 | 6.6 |
| normal | grpo | 73.3 | 72.7 | 74.0 | 73.3 | 0.7 |
| normal | matched_lr | 78.0 | 84.0 | 78.0 | 80.0 | 3.5 |
| conflict | sft | 45.3 | 46.0 | 44.7 | 45.3 | 0.7 |
| conflict | grpo | 24.0 | 23.3 | 24.0 | 23.8 | 0.4 |
| conflict | matched_lr | 48.7 | 49.3 | 45.3 | 47.8 | 2.1 |

| Contrast | Subset | Scenes | Change (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| sft − base (seed mean) | normal | 150 | 0.7 | [-7.3, 8.7] |
| grpo − base (seed mean) | normal | 150 | -1.3 | [-9.8, 6.9] |
| sft − grpo (seed mean) | normal | 150 | 2.0 | [-2.2, 6.2] |
| matched_lr − grpo (seed mean) | normal | 150 | 6.7 | [2.7, 10.9] |
| matched_lr − sft (seed mean) | normal | 150 | 4.7 | [2.4, 7.3] |
| sft − base (seed mean) | conflict | 150 | 24.0 | [16.9, 31.1] |
| grpo − base (seed mean) | conflict | 150 | 2.4 | [-0.2, 5.6] |
| sft − grpo (seed mean) | conflict | 150 | 21.6 | [14.9, 28.4] |
| matched_lr − grpo (seed mean) | conflict | 150 | 24.0 | [16.7, 31.3] |
| matched_lr − sft (seed mean) | conflict | 150 | 2.4 | [-1.1, 6.2] |
| base_tile − base | normal | 150 | -26.7 | [-36.7, -16.7] |
| grpo_tile − grpo | normal | 150 | -29.3 | [-38.7, -19.3] |
| partial − grpo | normal | 150 | 0.0 | [-2.0, 2.0] |
| matched_lr − grpo | normal | 150 | 4.7 | [0.7, 9.3] |

Descriptive conflict accuracy on scenes all three full-image models counted correctly without captions, per seed.

| Seed | Shared scenes | Base | SFT | GRPO |
|---|---:|---:|---:|---:|
| 41 | 82 | 36.6 | 59.8 | 40.2 |
| 42 | 89 | 33.7 | 56.2 | 37.1 |
| 43 | 88 | 35.2 | 59.1 | 38.6 |

See the [protocol](protocol.md) for model settings and the [report notes](README.md) for interpretation.

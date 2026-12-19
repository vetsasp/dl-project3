# Inference-time interventions on 360 development images

Seed 41; [protocol](protocol.md) · [metrics](../milestone-9/tables.md).
Percentages, paired differences in percentage points with family bootstrap intervals.
Route reuses exact greedy inputs. Eligible refers to the first canonical digit.
Blocked hits = number of correct parsed outputs despite that digit being masked.

## base

| Method | normal | near | read | joint | aligned | far | alternate | both | copy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 63.1 | 16.9 | 93.9 | 10.8 | 100.0 | 25.3 | 66.4 | 16.9 | 83.1 |
| verify | 76.4 | 55.0 | 94.4 | 50.6 | 55.6 | 50.8 | 67.8 | 40.6 | 29.2 |
| vcd | 53.6 | 18.1 | 92.5 | 10.6 | 100.0 | 25.8 | 50.8 | 18.1 | 81.9 |
| relaxed | 53.6 | 20.3 | 87.8 | 8.3 | 100.0 | 32.8 | 50.8 | 20.3 | 79.4 |
| route | 63.1 | 63.1 | 93.9 | 56.9 | 63.1 | 63.1 | 63.1 | 53.3 | 20.3 |

| Paired difference | normal | near | read | joint |
|---|---:|---:|---:|---:|
| vcd − greedy | -9.4 [-13.3, -5.8] | 1.1 [-0.3, 2.5] | -1.4 [-3.1, 0.3] | -0.3 [-2.8, 2.2] |
| verify − greedy | 13.3 [9.7, 17.2] | 38.1 [33.9, 42.2] | 0.6 [-1.4, 2.5] | 39.7 [35.3, 44.2] |
| relaxed − vcd | 0.0 [0.0, 0.0] | 2.2 [0.8, 3.9] | -4.7 [-6.1, -3.3] | -2.2 [-4.4, 0.0] |
| route − greedy | 0.0 [0.0, 0.0] | 46.1 [40.8, 51.4] | 0.0 [0.0, 0.0] | 46.1 [40.8, 51.4] |

Near conflicts vs greedy, counts. Blocked = greedy errors whose target's
first canonical digit the contrastive cutoff excludes. Lost = new errors.

| Method | Greedy errors | Blocked | Repaired | Lost |
|---|---:|---:|---:|---:|
| verify | 299 | — | 137 | 0 |
| vcd | 299 | 286 | 8 | 4 |
| relaxed | 299 | 0 | 16 | 4 |
| route | 299 | — | 166 | 0 |

| Method | Question | Eligible | Correct | Blocked hits |
|---|---:|---:|---:|---:|
| vcd | near | 20.6 | 18.1 | 0 |
| vcd | read | 100.0 | 92.5 | 0 |
| vcd | normal | 97.5 | 53.6 | 0 |
| relaxed | near | 100.0 | 20.3 | 0 |
| relaxed | read | 100.0 | 87.8 | 0 |
| relaxed | normal | 100.0 | 53.6 | 0 |

## sft

| Method | normal | near | read | joint | aligned | far | alternate | both | copy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 92.5 | 22.2 | 96.1 | 18.3 | 100.0 | 63.3 | 85.6 | 22.2 | 77.8 |
| verify | 88.3 | 74.7 | 93.9 | 68.9 | 92.8 | 82.5 | 93.6 | 72.5 | 22.8 |
| vcd | 85.8 | 23.3 | 93.9 | 17.2 | 100.0 | 65.0 | 76.9 | 23.3 | 76.7 |
| relaxed | 85.6 | 26.1 | 89.2 | 15.3 | 100.0 | 68.3 | 76.9 | 26.1 | 73.9 |
| route | 92.5 | 92.5 | 96.1 | 88.6 | 92.5 | 92.5 | 92.5 | 86.7 | 4.7 |

| Paired difference | normal | near | read | joint |
|---|---:|---:|---:|---:|
| vcd − greedy | -6.7 [-9.7, -3.6] | 1.1 [-0.8, 3.1] | -2.2 [-3.9, -0.8] | -1.1 [-3.9, 1.7] |
| verify − greedy | -4.2 [-6.9, -1.7] | 52.5 [48.9, 56.1] | -2.2 [-4.2, -0.6] | 50.6 [46.7, 54.4] |
| relaxed − vcd | -0.3 [-0.8, 0.0] | 2.8 [1.4, 4.4] | -4.7 [-6.7, -3.1] | -1.9 [-4.2, 0.3] |
| route − greedy | 0.0 [0.0, 0.0] | 70.3 [66.7, 73.9] | 0.0 [0.0, 0.0] | 70.3 [66.7, 73.9] |

Near conflicts vs greedy, counts. Blocked = greedy errors whose target's
first canonical digit the contrastive cutoff excludes. Lost = new errors.

| Method | Greedy errors | Blocked | Repaired | Lost |
|---|---:|---:|---:|---:|
| verify | 280 | — | 189 | 0 |
| vcd | 280 | 268 | 9 | 5 |
| relaxed | 280 | 0 | 19 | 5 |
| route | 280 | — | 255 | 2 |

| Method | Question | Eligible | Correct | Blocked hits |
|---|---:|---:|---:|---:|
| vcd | near | 25.6 | 23.3 | 0 |
| vcd | read | 100.0 | 93.9 | 0 |
| vcd | normal | 99.4 | 85.8 | 0 |
| relaxed | near | 100.0 | 26.1 | 0 |
| relaxed | read | 100.0 | 89.2 | 0 |
| relaxed | normal | 100.0 | 85.6 | 0 |

## sft_hard

| Method | normal | near | read | joint | aligned | far | alternate | both | copy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| greedy | 90.8 | 96.1 | 6.7 | 3.3 | 86.9 | 86.9 | 95.8 | 84.2 | 3.3 |
| verify | 87.8 | 91.1 | 13.3 | 10.0 | 74.2 | 84.4 | 95.0 | 72.8 | 3.3 |
| vcd | 84.7 | 87.8 | 11.9 | 4.2 | 84.2 | 81.4 | 88.3 | 77.2 | 8.9 |
| relaxed | 83.6 | 87.8 | 11.9 | 4.2 | 81.9 | 81.4 | 88.3 | 75.6 | 8.9 |
| route | 90.8 | 90.8 | 6.7 | 2.8 | 90.8 | 90.8 | 90.8 | 83.9 | 5.6 |

| Paired difference | normal | near | read | joint |
|---|---:|---:|---:|---:|
| vcd − greedy | -6.1 [-9.4, -2.8] | -8.3 [-11.4, -5.3] | 5.3 [2.8, 7.8] | 0.8 [-1.7, 3.3] |
| verify − greedy | -3.1 [-5.6, -0.8] | -5.0 [-8.1, -2.2] | 6.7 [3.9, 9.7] | 6.7 [3.9, 9.4] |
| relaxed − vcd | -1.1 [-2.2, -0.3] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| route − greedy | 0.0 [0.0, 0.0] | -5.3 [-7.8, -2.8] | 0.0 [0.0, 0.0] | -0.6 [-1.9, 0.6] |

Near conflicts vs greedy, counts. Blocked = greedy errors whose target's
first canonical digit the contrastive cutoff excludes. Lost = new errors.

| Method | Greedy errors | Blocked | Repaired | Lost |
|---|---:|---:|---:|---:|
| verify | 14 | — | 5 | 23 |
| vcd | 14 | 4 | 3 | 33 |
| relaxed | 14 | 0 | 3 | 33 |
| route | 14 | — | 2 | 21 |

| Method | Question | Eligible | Correct | Blocked hits |
|---|---:|---:|---:|---:|
| vcd | near | 98.9 | 87.8 | 0 |
| vcd | read | 71.9 | 11.9 | 0 |
| vcd | normal | 99.2 | 84.7 | 0 |
| relaxed | near | 100.0 | 87.8 | 0 |
| relaxed | read | 100.0 | 11.9 | 0 |
| relaxed | normal | 100.0 | 83.6 | 0 |

## Near conflicts on larger sets

Correct image counts out of 180 images with 6–10 shapes, both error directions.

| Model | Greedy | Verify | VCD | Relaxed | Route |
|---|---:|---:|---:|---:|---:|
| base | 0 | 49 | 0 | 0 | 71 |
| sft | 1 | 94 | 1 | 1 | 158 |
| sft_hard | 167 | 149 | 141 | 141 | 152 |

## Replay and generation time

Changed = parsed differences vs Milestone 9 greedy out of 2,160 per model.
Timers in seconds per 2,160 requests; contrast runs use two views per request.

| Model | Changed | Greedy | Verify | VCD | Relaxed |
|---|---:|---:|---:|---:|---:|
| base | 0 | 63.9 | 64.0 | 125.1 | 124.0 |
| sft | 0 | 64.2 | 66.0 | 127.6 | 128.7 |
| sft_hard | 0 | 65.3 | 66.1 | 127.9 | 127.6 |

See the [experiment notes](README.md) for interpretation and compute costs.

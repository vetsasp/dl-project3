# Development: matched question exchange

Percentages, seed 41. Both = both edited views correct for the same claim.
Joint = correct on image and caption requests. Swap reverses source word order;
all_four requires joint success on both wordings. Route uses original templates only.

## dev: 180 image pairs, 1 seed(s)

| Policy | normal | near | read | joint | aligned | both |
|---|---:|---:|---:|---:|---:|---:|
| clean | 92.5 | 22.2 | 96.1 | 18.3 | 100.0 | 22.2 |
| verify | 88.3 | 74.7 | 93.9 | 68.9 | 92.8 | 72.5 |
| hard | 90.8 | 96.1 | 6.7 | 3.3 | 86.9 | 84.2 |
| agree | 90.3 | 95.3 | 9.7 | 5.8 | 85.6 | 82.2 |
| select | 91.4 | 95.0 | 80.6 | 75.8 | 89.2 | 85.3 |
| route | 92.5 | 92.5 | 96.1 | 88.6 | 92.5 | 86.7 |

| Policy | swap_image | swap_text | swap_joint | all_four |
|---|---:|---:|---:|---:|
| clean | 27.5 | 78.3 | 5.8 | 1.4 |
| verify | 80.8 | 38.9 | 22.8 | 15.6 |
| hard | 92.2 | 7.5 | 0.8 | 0.6 |
| agree | 91.9 | 8.3 | 1.4 | 1.1 |
| select | 85.0 | 27.2 | 12.8 | 12.8 |
| route | — | — | — | — |

Paired differences (percentage points, 95% family bootstrap intervals):

| Contrast | near | read | joint | swap_joint |
|---|---:|---:|---:|---:|
| select − agree | -0.3 [-1.7, 1.1] | 70.8 [66.4, 75.3] | 70.0 [65.3, 74.7] | 11.4 [8.3, 14.7] |
| select − hard | -1.1 [-2.2, -0.3] | 73.9 [69.4, 78.1] | 72.5 [67.8, 77.2] | 11.9 [8.9, 15.3] |
| select − verify | 20.3 [16.9, 23.6] | -13.3 [-16.7, -10.0] | 6.9 [2.5, 11.4] | -10.0 [-15.3, -4.7] |
| verify − clean | 52.5 [48.9, 56.1] | -2.2 [-4.2, -0.6] | 50.6 [46.7, 54.4] | 16.9 [12.2, 21.9] |
| select − route | 2.5 [-0.8, 5.6] | -15.6 [-18.9, -12.2] | -12.8 [-17.5, -8.1] | — |

| Contrast | normal | aligned | both |
|---|---:|---:|---:|
| select − agree | 1.1 [0.0, 2.5] | 3.6 [1.4, 5.8] | 3.1 [0.3, 5.8] |
| select − hard | 0.6 [-0.8, 1.9] | 2.2 [0.6, 4.2] | 1.1 [-0.8, 3.1] |
| select − verify | 3.1 [-0.0, 6.4] | -3.6 [-7.5, 0.3] | 12.8 [7.8, 17.8] |
| verify − clean | -4.2 [-6.9, -1.7] | -7.2 [-10.3, -4.4] | 50.3 [46.4, 54.2] |
| select − route | -1.1 [-3.3, 1.1] | -3.3 [-6.4, -0.6] | -1.4 [-6.1, 3.1] |

Response modes on the two original questions, in images out of 360.
Image/text = gave the corresponding source to both questions.

| Policy | Both right | Image | Text | Swapped | Other |
|---|---:|---:|---:|---:|---:|
| clean | 66 | 14 | 280 | 0 | 0 |
| verify | 248 | 21 | 82 | 0 | 9 |
| hard | 12 | 334 | 12 | 0 | 2 |
| agree | 21 | 322 | 14 | 1 | 2 |
| select | 273 | 69 | 16 | 0 | 2 |
| route | 319 | 14 | 17 | 0 | 10 |

Changes in counting after replacing an accurate caption with a near error.

| Policy | Repaired | Harmed | Other change |
|---|---:|---:|---:|
| clean | 0 | 280 | 0 |
| verify | 5 | 70 | 0 |
| hard | 33 | 0 | 0 |
| agree | 35 | 0 | 0 |
| select | 24 | 3 | 0 |
| route | 0 | 0 | 0 |

Development edit 0016: the caption says 8 throughout the edit. Parsed answers.

| Policy | Before (8) | After (9) | Read (8) | No caption after (9) |
|---|---:|---:|---:|---:|
| clean | 8 | 8 | 8 | 9 |
| verify | 8 | 8 | 8 | 9 |
| hard | 8 | 9 | 9 | 9 |
| agree | 8 | 9 | 9 | 9 |
| select | 8 | 9 | 8 | 9 |
| route | 8 | 9 | 8 | 9 |

See [development protocol](development.md) for the training controls.

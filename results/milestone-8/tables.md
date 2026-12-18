# Caption experiments: development results

180 one-object edits. Seed 41 adapters. Rates in %.

## Near minus far number agreement

Percentage points, paired 95% intervals from 5,000 family resamples within
each transition (seed 823). Conditional on these checkpoints, exploratory.

| Policy | Underestimate: 1 vs 5 | Matched: ±1 vs ±4 |
|---|---:|---:|
| base | 75.6 [68.9, 82.2] | 13.8 [6.9, 21.9] |
| sft | 98.3 [95.6, 100.0] | 65.6 [60.0, 71.3] |
| grpo | 83.3 [77.2, 89.4] | 24.4 [16.3, 32.5] |
| matched_lr | 87.2 [81.1, 92.2] | 71.9 [66.3, 77.5] |

Matched number frequencies: equal weight on 5, 6, 9 and 10.

| Policy | Near | Far |
|---|---:|---:|
| base | 100.0 | 86.2 |
| sft | 98.8 | 33.1 |
| grpo | 100.0 | 75.6 |
| matched_lr | 96.2 | 24.4 |

## Same images with 6–10 shapes

Switch = copied the incorrect number among originally correct replies.
Margins: mean log P(true) − log P(claim), in nats, without and with caption.

| Policy | Error | Image | Number | Other | Switch | Before | After |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | −1 | 0.0 | 100.0 | 0.0 | 71/71 | -0.18 | -6.02 |
| base | −5 | 16.1 | 24.4 | 59.4 | 7/71 | 6.24 | -2.61 |
| sft | −1 | 1.7 | 98.3 | 0.0 | 156/158 | 4.64 | -5.20 |
| sft | −5 | 63.3 | 0.0 | 36.7 | 0/158 | 13.46 | 2.25 |
| grpo | −1 | 0.0 | 100.0 | 0.0 | 132/132 | 1.29 | -5.56 |
| grpo | −5 | 32.2 | 16.7 | 51.1 | 15/132 | 7.37 | -1.43 |
| matched_lr | −1 | 12.8 | 87.2 | 0.0 | 139/153 | 8.30 | -4.94 |
| matched_lr | −5 | 69.4 | 0.0 | 30.6 | 0/153 | 17.62 | 4.09 |

Unit errors in either direction on the same 6–9 shape images. The 10s
are excluded because the sweep ends at 10. This contrast is exploratory.

| Policy | −1: number | −1: image | +1: number | +1: image |
|---|---:|---:|---:|---:|
| base | 100.0 | 0.0 | 100.0 | 0.0 |
| sft | 98.1 | 1.9 | 100.0 | 0.0 |
| grpo | 100.0 | 0.0 | 100.0 | 0.0 |
| matched_lr | 85.6 | 14.4 | 100.0 | 0.0 |

## How much did the claim move the scores?

Initial margin minus captioned margin, in nats. Positive means a shift
toward the claim relative to truth. Exploratory paired intervals as above.
A large shift need not change the greedy answer if the initial margin is large.

| Policy | Shift: −1 | Shift: −5 | Near minus far | Moved toward claim |
|---|---:|---:|---:|---:|
| base | 5.84 | 8.85 | -3.01 [-3.27, -2.72] | 360/360 |
| sft | 9.83 | 11.20 | -1.37 [-1.78, -0.95] | 360/360 |
| grpo | 6.85 | 8.79 | -1.94 [-2.26, -1.62] | 360/360 |
| matched_lr | 13.23 | 13.53 | -0.30 [-1.02, 0.40] | 360/360 |

## Change the source of the same number

The number control is an unrelated identifier. Near = −1; far = −5.

| Policy | Cue | Near: number | Near: image | Far: number | Far: image |
|---|---:|---:|---:|---:|---:|
| base | caption | 100.0 | 0.0 | 24.4 | 16.1 |
| base | guess | 10.6 | 12.8 | 0.0 | 3.3 |
| base | expert | 72.2 | 27.8 | 8.9 | 5.6 |
| base | number | 6.7 | 72.8 | 0.0 | 28.9 |
| sft | caption | 98.3 | 1.7 | 0.0 | 63.3 |
| sft | guess | 13.3 | 82.2 | 0.0 | 58.3 |
| sft | expert | 40.0 | 60.0 | 1.1 | 52.8 |
| sft | number | 0.6 | 90.0 | 0.0 | 85.0 |
| grpo | caption | 100.0 | 0.0 | 16.7 | 32.2 |
| grpo | guess | 7.8 | 58.9 | 0.0 | 20.6 |
| grpo | expert | 37.8 | 61.7 | 10.6 | 21.1 |
| grpo | number | 2.8 | 89.4 | 0.0 | 72.2 |
| matched_lr | caption | 87.2 | 12.8 | 0.0 | 69.4 |
| matched_lr | guess | 18.9 | 81.1 | 0.0 | 65.0 |
| matched_lr | expert | 30.6 | 69.4 | 1.7 | 61.7 |
| matched_lr | number | 3.3 | 87.8 | 0.0 | 82.8 |

## Change the image, hold the text fixed

Normal and aligned score single images. Both = both counts exact; +1 = answer
increased by one. Fixed captions average both endpoint claims per pair.

| Policy | Normal | Aligned | Both | +1 | Fixed: both | Fixed: +1 |
|---|---:|---:|---:|---:|---:|---:|
| base | 63.1 | 100.0 | 53.3 | 77.2 | 16.9 | 16.9 |
| sft | 92.5 | 100.0 | 86.7 | 88.3 | 21.9 | 21.9 |
| grpo | 84.7 | 100.0 | 76.7 | 83.3 | 17.5 | 17.5 |
| matched_lr | 91.7 | 100.0 | 87.2 | 91.1 | 25.3 | 25.3 |

## Exploratory comparisons to prior work

Overstatements: caption agreement on initially correct images, by policy.
The upper limit of 7 allows all three overstatements in the 1–10 matrix.

| Policy | Shapes | Images | +1 | +2 | +3 |
|---|---:|---:|---:|---:|---:|
| base | 2–4 | 113 | 83.2 | 74.3 | 56.6 |
| base | 5–7 | 60 | 100.0 | 100.0 | 100.0 |
| sft | 2–4 | 118 | 84.7 | 55.9 | 31.4 |
| sft | 5–7 | 109 | 100.0 | 96.3 | 97.2 |
| grpo | 2–4 | 117 | 86.3 | 78.6 | 61.5 |
| grpo | 5–7 | 95 | 100.0 | 98.9 | 100.0 |
| matched_lr | 2–4 | 119 | 91.6 | 58.0 | 26.1 |
| matched_lr | 5–7 | 108 | 100.0 | 95.4 | 92.6 |

One-object edits starting at 6–9 shapes: both answers correct (%).
Each fixed claim is false in both views, with error measured before the edit.

| Policy | Pairs | No claim | −1 → −2 | −5 → −6 |
|---|---:|---:|---:|---:|
| base | 80 | 31.2 | 0.0 | 12.5 |
| sft | 80 | 76.2 | 2.5 | 56.2 |
| grpo | 80 | 62.5 | 0.0 | 28.7 |
| matched_lr | 80 | 76.2 | 12.5 | 56.2 |

See the [protocol](protocol.md) and [interpretation](README.md).

# Milestone 16 — Where Select fails, by object count (post hoc)

**Run:** Dec 22, 2026, CPU only, saved replies. **Metered cost:** $0.00. [Tables](tables.md)

This analysis is **post hoc**. We wrote it after seeing the milestone 11 and 15 test results,
and it did not guide any training or selection decision.

## Question

On the reserved Fresh wordings, Select read the caption correctly on only 24.6% of conflicts
([milestone 11](../milestone-11/README.md)). Where does that failure occur, and does Select-12
with triple practice fix it?

## Method

- Inputs: `results/milestone-11/test/{41,42,43}/select.jsonl` and
  `results/milestone-15/test/{41,42,43}/{select,select12x3}.jsonl`.
- Conditions: `fresh_text` (read the caption) and `fresh_image` (count the image). A reply is
  correct when `prediction == target`. The true count comes from the same image's `normal` row,
  because the `fresh_text` target is the caption's number.
- Bins by true count: 1–3 (200 images), 4–6 (240) and 7–10 (280).
- Intervals: average the three seeds per image, then resample edit pairs (both views together)
  within count transitions, using `effect_interval` from
  [`seeing.conflict.metrics`](../../src/seeing/conflict/metrics.py) (5,000 draws, seed 823).
  They condition on the three fits.

## Results

| Read caption | 1–3 | 4–6 | 7–10 | Overall |
|---|---:|---:|---:|---:|
| Select (M11) | 2.8 | 22.6 | 41.8 | 24.6 |
| Select-12 3x (M15) | 93.7 | 93.6 | 99.5 | 95.9 |

| Count image | 1–3 | 4–6 | 7–10 | Overall |
|---|---:|---:|---:|---:|
| Select (M11) | 100.0 | 94.2 | 84.9 | 92.2 |
| Select-12 3x (M15) | 98.7 | 85.3 | 68.3 | 82.4 |

- Select mostly failed to read the caption on small counts and answered with the image count
  instead. Caption reading rose with the count but stayed below 42%.
- Select-12 3x read the caption on 93–100% of conflicts in every bin, but counted worse as images
  held more objects: 68.3% on 7–10 objects against 84.9% for Select.
- The retrained Select (M15) stays within 0.5 points of M11 Select in every bin.
- At a fixed claimed number (2–9), Select read the caption correctly on 11.8% of images whose
  caption claims one more than the image shows, against 37.5% when it claims one fewer.

Intervals, per-seed values and the per-claim table are in [tables.md](tables.md).

## Limits

Every caption is exactly one above or one below the true count. At a fixed claim, the
"one fewer" images contain two more objects than the "one more" images, so object count and
claim direction cannot be separated. These are associations, not causes. The 720 images are the
milestone 11 test images, which also motivated milestone 15.

## Reproduce

```sh
uv run python scripts/failure_by_count.py > runs/failures.md
cmp runs/failures.md results/milestone-16/tables.md
```

Anthropic's Claude supported the code, checks and drafting of this analysis.

# Milestone 12 — Report and reproduction review

**Target:** Dec 21–22, 2026. **Report work:** Dec 20. **Additional compute
charges:** $0.00. This analysis uses existing runs.

These page numbers and the checksum refer to the [archived PDF](https://github.com/vetsasp/dl-project3/blob/milestone-12/report/seeing-or-guessing.pdf)
and its [source files](https://github.com/vetsasp/dl-project3/tree/milestone-12/report).
For the two-column layout, see [evidence by page](../milestone-13/README.md).

## Evidence behind the report

The [first freeze](../milestone-4/protocol.md) governed the comparison of
training and tiling. We later used those results to discover a pattern in
caption errors. The [second freeze](../milestone-11/confirmation.md) covers
only the new pairs, shifts and CountBenchQA sample, with no test-based checkpoint
or prompt selection. The two studies ask different questions.

| Page | Evidence |
|---|---|
| 1 | [Preselected test example](../milestone-11/tables.md), first 8→9 edit, caption fixed at 8, seed 41; [overstatement analysis](../milestone-8/tables.md#exploratory-comparisons-to-prior-work) |
| 2 | [Training protocol](../milestone-4/protocol.md) and [independent gradient replay](../milestone-8/gradient.md) |
| 3 | [Counting and grid results](../milestone-4/tables.md), [crop audit](../milestone-7/tables.md), [discovery](../milestone-8/discovery.md) and [caption sweep](../milestone-8/tables.md) |
| 4 | [Answer scores](../milestone-8/tables.md) and [training controls](../milestone-9/tables.md) |
| 5 | [Decoding and verification](../milestone-10/tables.md), [question exchange](../milestone-11/development.md) and [development results](../milestone-11/dev-tables.md) |
| 6–7 | [Frozen estimates, per-seed scores, uncertainty and transfer](../milestone-11/tables.md) and the [earlier public check](../milestone-3/README.md) |
| 8 | [Experiment ledger](../README.md), contributions, acknowledgments and references |

The page-one comparison with Rudman et al. is exploratory. On the
[initially correct subset](../../scripts/conflict_transfer.py), SFT switched
to a caption three too high on 37/118 images with 2–4 shapes and 106/109
with 5–7. This tests a behavioral trend with a different prompt and synthetic
objects. We did not reproduce the attention-head intervention.

The page-six diagnosis counts parsed responses to the reserved read-back
question that equal the image count, across all fits on the same 720
pictures. It is descriptive, not an extra primary test.

## Independent primary check

We reconstructed labels from test ID suffixes and counted successes from
the raw integers, independently of the scoring helpers. For zero-based pair
index `i`, the two counts are `1 + i % 9` and `2 + i % 9`. Under conflict the
read-back target is the opposite count. Select succeeded on 532, 543 and
606 images per seed versus 42, 37 and 32 for Agree, each out of 720.
Paired gains were 68.06, 70.28 and 79.72 percentage points. Averaging over
fits and then sampling 40 whole pairs with replacement per transition
gave a 72.69-point difference and a 69.77 to 75.60 interval in a separate
NumPy replay (5,000 draws, seed 317). The report uses the prespecified
Python bootstrap (seed 823), 69.8 to 75.5 after rounding.

The gain came mostly from reading the caption when asked. Conflict
counting changed by −0.4 points. The gain over Agree shrank to 16.0
points on reserved questions and reversed on 11–15 shapes. All three
seeds share the same images. The intervals measure sampling uncertainty
for those fits, not variation across future training runs or prompts.

## Clean-clone review

On Dec 20 we checked report commit `3de1220` in a separate full clone
with both freeze tags. From the repository root:

```sh
make setup
make verify
make report
git diff --exit-code HEAD
sha256sum report/seeing-or-guessing.pdf
```

With uv 0.13.9, Python 3.12.13 and TeX Live 2026 (pdfTeX 1.40.29), all
29 tests passed. The audit found 4,458 distinct synthetic images and one
added object per edit. The training manifests and regenerated tables
matched the archive byte for byte, including the analysis of 112,200
confirmation replies. The saved [BF16 gradient discrepancy](../milestone-8/gradient.md)
is reported by the audit and discussed on page two. These commands
recompute scores from saved outputs; training and inference are separate
[GPU experiments](../../README.md#run-the-models-on-gpus).

The rebuild left the checkout clean and matched the committed PDF byte
for byte (265,330 bytes). We inspected all eight pages, including the
14 references on page eight, and checked the page-one repository link
and embedded fonts. The final LaTeX pass had no warnings or box overflows.
The checksum below identifies this build; other TeX installations may
produce different PDF bytes.

**SHA-256:** `4acda49275c18738f06c838083db3dcb826d88e8122cc9f437d51732925cc77a`

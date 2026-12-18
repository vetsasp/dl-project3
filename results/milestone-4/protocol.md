# Milestone 4 protocol — Dec 20 target

## What we compare

The training pool, question, preprocessing, scoring and six stress conditions follow
[Milestone 3](../milestone-3/README.md). Main results use the original **exact-match**
GRPO, regardless of whether another variant wins on development. The primary endpoints
are normal and conflict accuracy on the same 500 test scenes. Conflict accuracy
means an exact match to the image count. Agreement with the incompatible caption is
a separate measure. For all three blind controls subtract blind accuracy from normal
accuracy, in percentage points. The main grid is 2×2 with 252 px crops. We assess:

1. **Training vs scaffolding.** Compare the base model, base + tiles, SFT, GRPO,
   and GRPO + tiles under all six conditions. We repeat full-image SFT and GRPO
   for initialization/data-order seeds 41, 42, 43. Data seed 317 is fixed. Compare
   the two three-seed means and give each seed separately. The base is deterministic;
   tiled results, reward shaping and count-range controls use seed 41 only.
2. **Reward.** Give half credit for an absolute error of one (`partial`), full
   credit for correct counts, zero otherwise. Keep sampling, group normalization,
   training IDs, seed, rank and learning rate fixed. Score exact matches for both.
   A group with all identical rewards still contributes no gradient. A binary group
   with only two distinct levels may have almost unchanged normalized advantages.
3. **Learning rate.** Repeat exact-reward GRPO at SFT's 5×10⁻⁵ instead of 5×10⁻⁶
   (`matched_lr`). This checks whether the main comparison depends on the rate.
   The development panel used seed 41. After observing the large development effect,
   we added seeds 42 and 43 before freezing and included them in all three held-out
   splits. Treat this as a development-motivated follow-up. We retain the original
   recipe for both the primary GRPO and the GRPO + tiles comparisons.
4. **Count support.** Train SFT on every example of counts 1–5 (`low`, 200 per
   count) versus the first 100 examples per count for 1–10 (`balanced`). Both use
   1,000 distinct training images, one pass, 62 full batches and one batch of eight.
   Report normal accuracy on 1–5 and 6–10 separately. The upper range is unseen
   in the restricted fine-tuning data, not necessarily in pretraining.
5. **Grid size.** Compare 2×2 and 3×3 under the normal question for base and
   exact GRPO, resizing each crop bicubically to 252 px. The two grids require four
   and nine calls per scene, respectively; this controls resolution, not compute.

The two distribution shifts are evaluated separately: **ood_count** has 150
scenes with 11–15 objects, **ood_style** has 150 scenes with 1–10 diamonds in
novel colors. Both include all five primary methods, training seed repeats and
the two GRPO variants. The count-range and grid-size controls run on dev and
in-domain test only. Each split uses independently generated balanced counts
and balanced, incompatible caption counts from its own support.

## Analysis rules

We compare each method on paired IDs. Bootstrap intervals use 5,000 scene resamples
with replacement (seed 317), keeping the same scene's predictions across models
and seeds together. Average the three paired differences per scene **before**
resampling; do not treat them as independent examples. Report the sample SD
across the three training seeds separately. Intervals are conditional on the fitted
models, not population estimates over training seeds. The ablations are exploratory,
without multiple-comparison corrections. Invalid answers count as wrong. Include
raw answers, distributions, timing and code revision in the archive.

Preprocessing caches contain only processor input tensors, keyed by task, ordered IDs,
grid and crop size, scoped to a single split. Labels and IDs never enter the prompt.
We check for changes against uncached Milestone 3 development outputs before the
freeze. Cached timing includes preprocessing on the first call only; use Milestone
3 for within-run latency comparisons. Every forward pass uses the same base model
revision, with at most one adapter active. Adapters are unloaded, not merged.

## Reproduction

Use a separate checkout at `milestone-4-freeze` for this historical comparison.
The held-out runner checks the entire `src/` and `configs/` trees against that
tag, including new files added by later studies. Follow the [root setup](../../README.md),
then run these paid GPU commands **sequentially**:

```sh
make sft                         # main seed 41, can reuse Milestone 2
make grpo                        # main seed 41, can reuse Milestone 3
make controls                    # ten additional runs, IDs printed under runs/
uv run python scripts/adapters.py runs/sft-... runs/grpo-... runs/partial-... runs/matched_lr-... runs/low-... runs/balanced-... runs/sft42-... runs/grpo42-... runs/sft43-... runs/grpo43-... runs/matched_lr42-... runs/matched_lr43-...
make panel                       # dev only, uses runs/adapters.json
make heldout                     # requires evaluation code and configs at the freeze
```

Replace `...` with the suffixes printed for those runs. If interrupted, rerun only
unfinished training by name with the launcher's `--only` option, for example
`--only sft43,grpo43`. For an interrupted held-out run, select the outstanding split
with `--split ood_style` and the manifest `runs/adapters.json`. `scripts/adapters.py`
checks the training IDs, label order, update counts, reward computation and group
variation before writing the manifest. The study runner validates the saved adapter
configuration on the `dl-project3-adapters` volume. Artifacts under `runs/` are
scratch outputs; only logs and metrics are copied to Git.

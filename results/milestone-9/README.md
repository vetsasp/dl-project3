# Milestone 9 — Training on misleading captions

**Training target and run date:** Dec 19, 2026. **Input design:** Dec 18, CPU only.
[Development protocol](protocol.md) ·
[Exposure tables](exposure.md) · [Mixtures](../../src/seeing/interventions/mixtures.py)
· [Number assignment](../../src/seeing/interventions/claims.py)

Does training on plausible errors improve image accuracy under near conflicts
more than training on the same images with a wider mix of false claims?

## What varies

Use the original 2,000 training scenes, one visit per image. The image order
matches the original training shuffle for each seed. The desired answer is
always the true count. Never tell the model whether a caption is true.

- **Clean:** no captions.
- **Aligned:** half the scenes have correct captions. Controls for exposure to
  the prompt format, though it changes claim reliability and frequencies.
- **Random vs hard:** the same 1,000 clean, 500 aligned and 500 conflicting
  scene IDs. Only the number in a false caption can change. The hard condition
  has 500 adjacent errors. The random condition has 105. This tests enrichment
  for nearby errors, not a strict separation between nearby and distant errors.
- **Curriculum vs random:** preserve every `(target, claim)` frequency. Within
  each true count, assign larger errors earlier in the shuffled training order.
  No scene changes position or switches between clean, aligned and conflicting.
  Which image gets which number changes. This is a curriculum intervention,
  not the same image–caption examples replayed in a different order.

## Why match the claimed numbers?

Always decreasing counts by one would teach a directional shortcut. Simple
pairwise swaps such as 1↔2, 3↔4 would make each false number map to a unique
answer. Instead, each interior count gets 25 errors in each direction. Endpoints
1 and 10 have only one valid neighbor. This overrepresents claims of 2 and 9.
For the random arm, we permute that same multiset in blocks with two examples
per target, rejecting assignments with any true caption. Thus *all three*
conflict arms have the same caption histogram and aligned-caption frequency.
The conditional information about true count can still differ, so performance
on unseen discrepancies, uncaptioned images and fixed-text edits matters.

## Input checks

```sh
uv run pytest -q tests/test_mixtures.py
uv run python scripts/inspect_mixtures.py
```

The [exposure audit](exposure.md) reports example counts, not model outcomes.
Before interpreting an improvement, check the model can still read a caption
when asked explicitly for the **text**, and compare no-caption accuracy and
both-correct rates on edited pairs. Use development data only for decisions.

## Detecting indiscriminate caption avoidance

The [source probes](../../src/seeing/interventions/probes.py) use opposite views
of each adjacent pair to supply the false number in both directions. For the
same picture of seven shapes and caption claiming eight, ask first how many are
in the picture and separately how many the caption reports. Both answers must
be correct (7 and 8) to pass the joint test. Always copying or always ignoring
the caption fails. The label histograms match across both questions. This tests
explicit source selection, not the ability to estimate the reliability of a
source without instruction. These questions are evaluation-only.

### How much can a shortcut explain?

As a diagnostic, give a hypothetical text-only lookup the best fixed answer
for each prompt **within each condition**, even using the development labels.
For near conflicts, claims of 1 and 10 uniquely identify the neighbor. Each
interior claim is equally often one high and one low. The best lookup gets
200/360 (55.6%) on the image question, even if it knows every claim is false.
Its joint accuracy cannot be higher. On the ±5 control the mapping is
invertible, so even 100% there could be achieved without looking. With the
same prompt on both views of an edit, a fixed answer can never count both
correctly. These bounds assume a deterministic response to the prompt alone.

## Pilot and checks

The first pilot stopped before an update: a padded and an unpadded forward
pass differed by 0.561 in log probability on a supervised token (limit 0.5).
We grouped clean and captioned prompts by length for both objectives, keeping
the loss normalization and optimizer step at the full batch level. This removes
prompt padding as a source of differences without diagnosing the original cause.

The replacement pilots ran three batches each. In the first batch, the largest
absolute difference between our SFT mean loss and the model's built-in loss
across length groups was 1.79×10⁻⁷. The largest GRPO log probability difference
between a cached branch per image and full-prefix scoring was 1.38×10⁻⁵.
Of the 48 GRPO image groups, 20 had both a success and a failure. An independent
toy derivative check gave zero maximum error for the batch weighting. This
does not resolve the [BF16 gradient sensitivity](../milestone-8/gradient.md).

On restarting from scratch with the same seed, the first three batches had
identical IDs, targets and captions. One of 384 GRPO replies changed and the
maximum absolute difference between corresponding SFT losses was 0.00346.
Treat these as stochastic training runs. The audit verifies the saved outputs
and their scoring; it does not guarantee an identical optimizer trajectory.

## Where GRPO gets a learning signal

With eight binary rewards per prompt, **an image where all eight answers copy
the false claim gives zero advantage to every answer**. The group is just as
uninformative for the update as one with eight successes. In the first 25
batches, all eight replies matched the false claim on 67/105 hard conflicts,
versus 34/105 random conflicts on the same images. Only 30 versus 48 of those
105 groups contained both correct and incorrect answers.

Across the epoch, hard training produced *fewer* informative conflict groups
(165/500 versus 205/500), despite producing more informative groups overall
(673/2,000 versus 656/2,000). Hard GRPO updated on 121 of 125 batches and
random GRPO on 122. Both skipped the last batch, so batch 125 means the
end of the data pass. These are on-policy observations across changing
weights and batches. They cannot isolate why the resulting policies differ.

The [six runs](training) used 814.7 seconds of training time on a single
H100, excluding startup and the final save. Each adapter has 1,843,200
trainable parameters. GRPO consumed 16,000 sampled replies per run; SFT
used 2,000 target sequences. Matching images and learning rate leaves a
difference in training compute and number of optimizer updates.

## Reproduction

After `make setup`, use `make verify-interventions` to replay the input
assignments, group rewards, update decisions, trial identities, parsing and
result tables from the archive. `uv run scripts/plot_interventions.py`
regenerates the figures. Neither command requires GPUs or model weights.

For paid replication, start with a populated weight cache and the seed-41
adapters in the [original manifest](../milestone-4/protocol.md#reproduction).
Use the current checkout and your own run IDs. Run sequentially, replacing
`...` with the printed suffix for each job:

```sh
make intervention-smoke
uv run python scripts/audit_training.py runs/intervention-smoke-... --smoke
make intervention-train
uv run python scripts/audit_training.py runs/intervention-training-... --out runs/interventions.json
make intervention-dev MANIFEST=runs/adapters.json INTERVENTIONS=runs/interventions.json
uv run python scripts/audit_interventions.py runs/assessment-... --manifest runs/interventions.json --reference runs/adapters.json
```

`ONLY=sft_hard,grpo_hard` selects a subset for retrying interrupted training.
Combine all six run directories before creating the manifest. The archived
assessment uses `MANIFEST=results/milestone-4/adapters.json` and
`INTERVENTIONS=results/milestone-9/adapters.json`. The launcher checks the
saved training configuration before attaching each adapter.

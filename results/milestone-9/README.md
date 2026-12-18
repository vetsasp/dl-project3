# Milestone 9 — Designing the training intervention

**Training target:** Dec 19, 2026. **Input design:** Dec 18. CPU only, $0.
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

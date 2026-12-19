# Development protocol — December 19

**Question.** Does emphasizing adjacent errors rather than random incompatible
claims improve visual counting when a plausible false caption is present?
Can the model still report what the caption says when asked? The original
counting and caption studies motivated this development comparison. No new
test evaluation is part of this protocol.

## Training

Use the [audited mixtures](exposure.md), same image order, same initial
checkpoint, rank-8 language attention LoRA, seed 41, batch 16 and constant
5×10⁻⁵ learning rate. Train SFT on aligned, random, hard and curriculum
mixtures. Train GRPO on both random and hard mixtures so the comparison
within GRPO changes the same factor. Reuse the original clean SFT and GRPO-H
adapters. Include base and original low-rate GRPO for context. Neither is
a matched training control.

Run three pilot batches for each objective on the hard mixture. Start the
main runs independently, one pass of 125 batches. Save adapters after batches
25, 50, 75, 100 and 125. Evaluate batch 125 regardless of earlier outcomes.
Use the same AdamW, gradient clipping, exact reward, eight samples per scene
and stop-token conventions as in the counting study. No KL term or replay.
SFT averages over supervised tokens. GRPO groups equal prompt lengths to avoid
padding in shared prompt caches; each group's contribution is divided by
**16**, even with smaller subsets or uninformative groups. Apply at most one
optimizer step per logical batch. Sampling order within batches can differ
across mixtures. Log all outputs and skipped updates.

The [precision check](../milestone-8/gradient.md) found non-negligible BF16
variation. Retain the original precision for comparability. Check first-batch
token log probabilities against unpadded SFT / uncached GRPO scoring and verify
the split-batch derivative against the single-batch ratio derivative. This
checks the weighting algebra, not equivalence of reduced-precision kernels.

**Pilot amendment, before any updates:** padded vs unpadded SFT token log
probabilities differed by up to 0.561 in the initial batch, above the 0.5
cutoff. Remove mixed-length prompt padding from SFT as well as GRPO. Accumulate
SFT token sums across buckets divided by the global number of supervised tokens.
Check each first-batch bucket's mean NLL against the model's built-in shifted
label loss within 0.0001. The failed run did not reach an optimizer step.

## Outcomes and controls

Use both views of each of the 180 development pairs. The **primary contrast**
is hard minus random SFT image accuracy in the presence of the other view's
count (±1). The primary guardrails are uncaptioned image accuracy and joint
source accuracy: correct on both image and caption questions for the same
conflicting input. Also score caption reading separately, aligned captions,
distant errors (±5, shifting by five modulo ten), and an evaluation-only
paraphrase of the near claim. Report how often both views are correct under
a fixed endpoint caption. Keep the same pairs for all variants.

Estimate paired differences and 95% intervals using 5,000 bootstrap draws of
whole families within each adjacent transition, seed 823. Secondary contrasts:
curriculum minus random, hard minus clean, aligned minus clean and matched-rate
GRPO hard minus random. All intervals are descriptive for these checkpoints,
without multiplicity adjustment. Evaluate intermediate checkpoints on the
first two pairs per transition (36 images) for clean, near and read-back
questions. These curves are development diagnostics, not model selection.

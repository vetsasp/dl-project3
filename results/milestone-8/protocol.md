# Plausible misinformation: development protocol

Dec 18, 2026. The discrepancy hypothesis arose from inspecting the original test
predictions. This experiment is for development. Reserve the new `test` families
for a separately frozen comparison of interventions.

## Inputs and contrasts

- Generate 20 independent families for each adjacent count transition 1→2 through
  9→10 (180 pairs, 360 images). Add one shape without moving the others. There
  are 20 images each at 1 and 10, and 40 per interior count. Smoke uses one pair
  per transition. The reserved split uses 40. Distinct random streams per family.
- Use the pinned backbone and original seed-41 SFT, GRPO and higher-rate GRPO
  adapters. Decode the same question with no caption and with each claim 1–10.
  Keep greedy decoding, repetition penalty and integer scoring from the original
  study. Malformed responses are errors. The new matrix uses the shared model
  backend directly, rather than separate task definitions for each claim.
- **Primary:** among 6–10 shapes compare agreement with an underestimate of
  one versus five on the same images. Report image accuracy and switches from
  correct no-caption answers too. This fixes direction but changes the numbers.
- **Matched marginal control:** equally weight true counts 5, 6, 9, 10 and
  compare near claims 6, 5, 10, 9 against far claims 9, 10, 5, 6 respectively.
  The same four numbers appear equally often in both conditions; error is ±1
  versus ±4. Signs balance overall but can change within images. Inspect the
  full matrix for asymmetry. Distance is a proxy for plausibility.
- On the same two underestimates vary the cue: caption, guess, expert or
  irrelevant identifier. These change wording as well as source. Compare
  exact number matches and image accuracy; an ID is not an assertion.
- For each adjacent pair hold text fixed at either endpoint's count. Average
  over both choices. Report both counts correct, and whether the predicted
  count rises by exactly one. Compare against the uncaptioned pair. A model
  can track a change while being wrong about both totals.
- Separately score the true and alternative **complete** integer strings including
  end-of-turn by teacher forcing. Compute log P(truth) − log P(alternative)
  before and after a claim. Use raw logits without the generation penalty.
  No candidate restriction during generation. These are relative scores, not
  calibrated confidence. Resample whole families for paired uncertainty.

## Checks and budget

Run smoke first. On the original GRPO adapter, compare the actual cached
single-update gradient with independent full-prefix cross-entropy weighted by
Python-computed advantages on the *same* sampled tokens. Require nonzero signal,
cosine ≥0.99 and relative L2 error ≤0.10 for bfloat16. No optimizer step.
Check all outputs, GPU memory, throughput and billing before scaling. Target
additional spend: $2 including smoke. One GPU at a time.

**Diagnostic amendment after the first gradient check (before development):**
the bfloat16 comparison failed (cosine 0.98641, relative error 0.16441). Retain
and report that failure. Replay the identical tokens in float32 on the same
weights and compare both reduced-precision paths against the full-prefix FP32
gradient. Require FP32 relative error below 0.01 and cosine above 0.999 before
using the frozen adapters for evaluation. No new GRPO training based on this
test alone. Cache only identical processor input batches between checkpoints.

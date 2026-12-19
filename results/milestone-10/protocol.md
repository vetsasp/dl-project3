# Milestone 10 — Inference-time source selection

**Target:** Dec 20, 2026. **Design and CPU checks:** Dec 19.
**Question:** Can inference-time changes recover the image count under a
plausible false claim while preserving the ability to read that claim?
Development only, using the same 180 [pairs and questions](../milestone-9/protocol.md).
Keep fresh test families sealed.

## Comparisons

Compare the base model, clean SFT and hard-conflict SFT, seed 41. These
represent zero-shot, visual training and explicit conflict training. Use
the last checkpoint throughout. Each method receives identical images.

- **Greedy:** ordinary generation. Check replay against the training study.
- **Verify:** add a [constant instruction](../../src/seeing/scaffolds/prompts.py)
  to check which source the question requests. No explicit error flag, answer
  hint, or prompt selection based on the task label.
- **Visual contrastive decoding (VCD):** increase the relative score of tokens
  that the model favors more with the clean image than a degraded image.
  Compare against greedy with unchanged text.
- **Relaxed cutoff:** same distortion and contrast strength, widening the
  eligibility threshold from 0.1 to 0.0001 of the clean maximum probability.
  This ablates one restriction that could prevent recovery of a low-scoring
  correct number.
- **Route:** a transparent, template-specific control. Match the literal final
  question. For image questions, strip preceding text. For caption questions,
  keep the entire input. Reuse the exact ordinary response for that image and
  transformed prompt. This needs neither a correctness label nor another
  forward pass. It exploits known question structure and discards potentially
  useful aligned captions. It measures what a simple application rule can do,
  not what the underlying model has learned.

## Visual contrast

Following [Leng et al.](https://arxiv.org/abs/2311.16922), combine clean
next-token logits `z` and distorted logits `d` as `z + α(z − d)`, with
α = 1. Keep tokens for which `z ≥ max(z) + log(β)`. Reapply the original
1.05 repetition penalty once after contrast and masking. Generate greedily
with an eight-token limit rather than sampling. Both branches consume the
same generated prefix. No restriction to integer tokens during decoding.

Use step 500 (zero-based) of the authors' [noise schedule](https://github.com/DAMO-NLP-SG/VCD/blob/master/vcd_utils/vcd_add_noise.py)
on normalized image patches. Signal power is approximately 0.745. Repeat the
same Gaussian field across Qwen's duplicated time slices of a still image and
across both views, wordings and models for a given pair (seed 1823). This
adaptation and [paired logit processor](../../src/seeing/scaffolds/contrast.py)
use the published [decoding rule](https://github.com/DAMO-NLP-SG/VCD/blob/master/vcd_utils/vcd_sample.py);
the model's generation library handles the batched prefixes, caches and stops.

Record the initial clean-logit gaps for all ten digits, independent of the
answer. After decoding, check whether the first digit of the canonical target
is eligible. This is a necessary condition for that token sequence, not an
accuracy ceiling for all strings that could parse as the target. In particular,
10 requires two digit tokens. A surviving first digit does not ensure that
the correct string wins.

## Checks and analysis

The [optional CPU check](../../scripts/check_decoder.py) uses a tiny randomly
initialized Qwen2.5-VL and tests every step against two independent uncached
passes, explicit softmax masking and a scalar repetition correction. With
Python 3.12, PyTorch 2.10.0 and Transformers 5.2.0, `python scripts/check_decoder.py`
matched all four settings, including zero contrast and a restrictive cutoff.
This tests mechanics; it is separate from the pinned GPU environment.

Use all nine smoke pairs first. Add a paired null decoder (α = β = 0)
and compare raw answers against greedy. Inspect any difference over 2% per
checkpoint before scaling. Check timing, peak memory, malformed outputs, and
clean-branch gaps across cutoffs. Use one GPU at a time. Generation timers
include making noisy pixels, decoding and synchronization, excluding prompt
encoding, checkpoint loading and image rendering. Fixed method order means
warm-up costs may not be equal.

Primary comparisons: VCD and verification versus ordinary decoding on clean SFT,
for image accuracy under ±1 conflict and joint source success. Also report
normal, aligned, far, reworded, read-back, fixed-caption pair success and
copying. Compare the relaxed cutoff to VCD, report routing separately and
check whether the direction transfers to base and conflict-trained weights.
Use 5,000 paired family bootstrap draws within adjacent count transitions
(seed 823). Intervals describe one checkpoint each; no correction for multiple
comparisons. No checkpoint or inference choice uses new held-out data.

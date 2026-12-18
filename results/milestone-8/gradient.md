# Does the cached GRPO backward pass agree with a full-prefix calculation?

**The original bfloat16 comparison missed its tolerance.** The two calculations
agree closely when replayed in FP32. This check is about gradients at a single
checkpoint and batch, not how an entire training run would change with precision.

We loaded the trained seed-41 GRPO adapter, enabled gradients on all 1,843,200
LoRA parameters and drew eight replies each for four **smoke** images (7–10
shapes). There were 19/32 correct replies and all four groups had both successes
and failures. We did not update or save any weights.

The [production path](../../src/seeing/training.py) branches the differentiable
prompt cache. Its ratio `exp(logp - stopgrad(logp))` has value one but carries a
gradient through its first term. In the one-update setting its gradient should
equal that of a token-averaged negative log likelihood weighted by the advantage.
The [reference](../../src/seeing/conflict/gradients.py) uses full independent
prefixes, cross-entropy, Python sample standard deviations and an independent
stop-token mask. Both include the first stop token and average over completions.

| Gradient | Reference | Cosine similarity | Relative L2 error |
|---|---|---:|---:|
| Cached BF16 | Full BF16 | 0.98636 | 16.47% |
| Cached FP32 | Full FP32 | 1.00000 | 0.00079% |
| Cached BF16 | Full FP32 | 0.98512 | 17.41% |
| Full BF16 | Full FP32 | 0.98423 | 17.81% |

Relative L2 error divides the norm of the difference by the reference norm.
The [smoke summary](smoke/summary.json) includes raw replies, rewards and
unrounded diagnostics. The first attempt at `3150d58` stopped at cosine 0.98641,
relative error 16.44%, and did not write a local prediction archive. We retained
the original thresholds (0.99 and 10%) and added the FP32 comparison at `20005a7`.
That run repeated the BF16 failure, then replayed the **same tokens** after
casting the loaded weights to FP32. To fit memory, the full FP32 reference
accumulated four equal groups separately. The maximum first-branch log-probability
difference fell from 0.0634 to 0.0000117.

The FP32 comparison supports the mathematical equivalence on this batch.
Both BF16 paths differ from the FP32 reference by comparable amounts. Casting
does not undo weight quantization, and batch layout and kernel choice can affect
rounding. This does not certify all batches, the sampling distribution, or
optimizer trajectories. The audit reports the failed BF16 criterion explicitly.

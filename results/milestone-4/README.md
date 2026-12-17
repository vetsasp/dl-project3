# Milestone 4 — Controlled experiments, seeds and generalization

**Target:** Dec 20, 2026. **Run date:** Dec 17. See the [protocol and reproduction
commands](protocol.md) and [project ledger](../README.md). Our primary question is
whether full-image training or crop-based scaffolding helps a small VLM count from
visual evidence when the question carries no information about the correct number.

## Training checks

The [adapter manifest](adapters.json) links the main training runs from
[Milestone 2](../milestone-2/sft) and [Milestone 3](../milestone-3/grpo) to
[eight new runs](training). All use the same Qwen2.5-VL-3B revision on an H100
80 GB, one GPU container at a time. Training loops for the eight additions used
807.2 s total. Start-up, checkpoint loading and saving are extra. The longer times
in earlier milestones include different container conditions; use these as observed
times rather than controlled hardware benchmarks.

| New run | Training seed | Images | Updates | Seconds | Peak GiB | Correct samples / 16,000 | Mixed groups / 2,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Half credit ±1 | 41 | 2,000 | 125 | 125.9 | 43.48 | 10,245 | 1,365 |
| GRPO at SFT rate | 41 | 2,000 | 122 | 123.6 | 43.49 | 12,962 | 689 |
| SFT 1–5 | 41 | 1,000 | 63 | 51.0 | 28.55 | — | — |
| SFT 1–10 matched size | 41 | 1,000 | 63 | 51.8 | 30.13 | — | — |
| SFT | 42 | 2,000 | 125 | 103.8 | 30.13 | — | — |
| GRPO | 42 | 2,000 | 125 | 123.6 | 43.49 | 10,314 | 1,278 |
| SFT | 43 | 2,000 | 125 | 103.2 | 30.13 | — | — |
| GRPO | 43 | 2,000 | 125 | 124.2 | 43.49 | 10,196 | 1,275 |

Half credit created reward variation in 80 groups where exact scoring would have
given constant rewards **on those same rollouts** (1,365 vs 1,285). This did not
translate into more exact training hits than the separate seed-41 exact run
(10,245 vs 10,248). At the higher learning rate the share of mixed groups fell
from 266/400 in the first 25 batches to 53/400 in the last 25, while correct
samples rose from 2,137/3,200 to 2,851/3,200. Batches 92, 96 and 105 provided
no update. These diagnostics use different examples over time; held-out accuracy
is the measure of generalization.

We verified each training ID, label, schedule and sampled reward from the saved
logs. First-batch cached versus teacher-forced token log probabilities differed by
at most 0.078 across the new GRPO runs. No seed was discarded.

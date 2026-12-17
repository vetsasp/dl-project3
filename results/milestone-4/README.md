# Milestone 4 — Controlled experiments, seeds and generalization

**Target:** Dec 20, 2026. **Run date:** Dec 17. See the [protocol and reproduction
commands](protocol.md) and [project ledger](../README.md). Our primary question is
whether full-image training or crop-based scaffolding helps a small VLM count from
visual evidence when the question carries no information about the correct number.

## Held-out results

**Training improved in-domain counting; summing crops hurt.** The apparent SFT
advantage over GRPO was sensitive to the learning rate. In the primary comparison,
SFT led GRPO by 10.3 percentage points (paired 95% interval 7.5 to 13.2). When
we raised GRPO's rate tenfold to match SFT, that lead shrank to 0.8 points
(−0.3 to 1.9). The data do not establish that either objective is inherently better.

| Method | Test normal | Test conflict | Followed false caption | Style normal | 11–15 normal |
|---|---:|---:|---:|---:|---:|
| Base | 59.2% | 25.2% | 56.6% | 74.7% | 20.0% |
| Base + 2×2 | 46.6% | 24.2% | 8.8% | 48.0% | 16.0% |
| SFT | 91.4% | 47.5% | 36.1% | 75.3% | 33.8% |
| GRPO, 5×10⁻⁶ | 81.1% | 30.1% | 55.5% | 73.3% | 32.9% |
| GRPO + 2×2 | 45.0% | 23.6% | 8.6% | 44.0% | 7.3% |
| GRPO, 5×10⁻⁵ (follow-up) | 90.6% | 49.9% | 33.1% | 80.0% | 37.1% |

Full-image trained rows average seeds 41–43. Tiles use seed 41 only, so comparisons
with tiles in the [full tables](tables.md) use matching seed-41 models. Conflict
accuracy is the fraction matching the image. For tiles, caption agreement is measured
after adding the outputs; low agreement does not imply resistance to misinformation.
With an accurate global caption, base + tiles scored only 20.6%, vs 100% for base.

![Held-out accuracy across counts, style and count shifts, and conflicting caption responses](generalization.png)

### How much did the image matter?

| Test normal minus control (pp) | Blank | Missing | Shuffled |
|---|---:|---:|---:|
| Base | 59.2 | 49.2 | 49.6 |
| SFT | 91.4 | 81.4 | 81.3 |
| GRPO | 81.1 | 71.1 | 71.4 |
| GRPO at SFT rate | 90.6 | 80.6 | 80.3 |

All four full-image methods scored 0% with blank inputs and 10% with missing
images. The near-chance shuffled scores and large gaps show that the image matters
for accuracy. They do not distinguish counting from visual shortcuts such as
foreground area. At seed 41, on the 261 test scenes that base, SFT and original
GRPO all counted correctly without captions, they retained 46.4%, 69.3% and
50.6% accuracy under conflict. This is a descriptive subset, not an independent test.

### Controlled investigations

- **Reward:** half credit for an off-by-one response gave 81.0% vs 81.2% for
  exact GRPO at seed 41 (−0.2 points, interval −1.4 to 1.0).
- **Learning rate:** increasing GRPO's rate improved normal accuracy by 9.5
  points (6.8 to 12.3) and conflict accuracy by 19.8 (16.4 to 23.3) across three
  seeds. It edged SFT on conflict by 2.5 points (0.7 to 4.3). This follow-up was
  motivated by dev results; intervals are conditional on three seeds and unadjusted
  for the multiple comparisons. We did not retune SFT or run a full rate sweep.
- **Training support:** holding the number of training scenes at 1,000, restricting
  SFT to counts 1–5 reduced accuracy on 6–10 from 76.0% to 69.2% (−6.8 points,
  interval −12.8 to −0.8). It still predicted a number above five in 94.8% of
  those scenes. Pretraining may already encode those counts.
- **Tile grid:** moving from 2×2 to 3×3 at fixed 252 px per crop dropped base
  accuracy from 46.6% to 20.4% and GRPO from 45.0% to 19.6%. Base 2×2 got
  188/190 intact scenes right but only 45/310 where a bounding box crossed a
  boundary; 264 of the latter were overcounts. All 407 empty crops got zero.
  Crossing scenes contained more objects on average (6.53 vs 3.82), but the
  mean within-count accuracy difference was still −84.5 points. This corroborates
  the [development failure examples](../milestone-3/boundaries.png).

### Generalization failure

On novel shapes and colors, the base already scored 74.7%; SFT's mean was only
0.7 points higher (−7.3 to 8.7) and ranged from 70.0% to 82.7% across seeds.
The style split changes shapes and colors jointly, so it cannot isolate either one.

On counts 11–15, **every full-image model matched the contradictory caption
on every scene** (11 configurations × 150 shared scenes, 0% image accuracy).
Even without captions, answers were concentrated at particular numbers. SFT got
0/90 correct at 11, 57/90 at 12, 5/90 at 13, 0/90 at 14 and 90/90 at 15
across three seeds. These are 30 distinct images per count. SFT predicted 15 on
249 of 450 trials, so its perfect score at 15 is misleading in isolation. These
failures limit any claim of general counting or consistent preference for vision.

## Development decision before the freeze

The [development panel](dev) reproduced all 6,000 main Milestone 3 synthetic
predictions byte for byte. Across three seeds SFT averaged 94.3% normal and 49.5%
conflict accuracy; GRPO averaged 81.2% and 32.3%. At seed 41, partial credit
changed normal accuracy from 81% to 80%. Raising GRPO's learning rate to SFT's
changed it to **93.5%**, with conflict accuracy rising from 33% to **53.5%**.
We therefore added two replicas at this rate before the held-out evaluation.
The main comparison retains the original GRPO rate; we report both.

For the range control, both 1,000-image SFT runs scored 97% on counts 1–5;
on counts 6–10 the restricted model scored 70% vs 80% for balanced training.
Moving from 2×2 to 3×3 reduced normal accuracy from 48% to 20% for the base
and 46.5% to 19% for GRPO, at the same 252 px per crop.

## Training checks

The [adapter manifest](adapters.json) links the main training runs from
[Milestone 2](../milestone-2/sft) and [Milestone 3](../milestone-3/grpo) to
[ten new runs](training). All use the same Qwen2.5-VL-3B revision on an H100
80 GB, one GPU container at a time. Training loops for the ten additions used
1,077.6 s total. Start-up, checkpoint loading and saving are extra. The longer times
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
| GRPO at SFT rate | 42 | 2,000 | 123 | 135.5 | 43.46 | 12,952 | 687 |
| GRPO at SFT rate | 43 | 2,000 | 122 | 134.9 | 43.48 | 12,893 | 700 |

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

## Run ledger and verification

| Run | Commit | Modal app | Metered USD |
|---|---|---|---:|
| Eight controls and repeats | `5f3e821` | `ap-fwCpUeludZfC0xLeqOpLIo` | $1.0419 |
| Dev panel | `a459153` | `ap-3VLHX8gvoKJdTrCY7V47YN` | $0.4398 |
| Matched-rate seeds 42–43 | `04306fc` | `ap-pYKLKSaUfXFPQIFwLZr26L` | $0.3505 |
| All held-out splits | `e049487` | `ap-ecVzIb5xWAJzbQhHyhYxHb` | $1.8007 |

We pushed tag `milestone-4-freeze` at `e049487` before the first held-out model
evaluation. All three summaries record the same freeze and runtime revision.
[Test](test), [count shift](ood_count) and [style shift](ood_style) contain
41,000, 11,700 and 11,700 predictions, respectively, across methods and conditions.
The three split evaluations took about 1,450 s summed over task timers. Peak
allocated GPU memory reached 32.35 GiB. A warm container can retain the previous
split's peak. See each `summary.json` for histogram, timing and configuration details.

From the repo root, `make audit-panel` verifies logs, pairing, parsing, blind
controls and scores. `make -s report-panel` rebuilds [the tables](tables.md);
`uv run scripts/plot_panel.py` regenerates the figure and `uv run python scripts/diagnose.py`
prints the boundary diagnostics. See [protocol.md](protocol.md)
for training and paid evaluation. The [Milestone 3 public check](../milestone-3/README.md)
tested the original seed-41 GRPO and SFT models, not the higher-rate follow-up.
